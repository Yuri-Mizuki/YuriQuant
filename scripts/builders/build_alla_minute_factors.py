"""全A 5分钟高频因子族统一构建器（im_stat 94 + im_micro 22 + fd_minute 28 = 144 个）。

与在线 ``scripts/builders/registry.py`` 的 ``_compute_im_stat`` / ``_compute_im_micro`` /
``_compute_fd_minute`` 共用唯一真源，彻底打通 5 分钟因子的日频增量与月度离线面板对齐。

支持模式：
- ``--incremental``（默认/月度重建用）：按族一次性流式读取 ``新增交易日 + 预热日`` 的
  ``MinutePanelStore``，将尾段拼接到既有 ``panels/`` 原始面板（若既有面板为历史 zscore
  落盘，则仅对新增行做截面 zscore 保持尺度一致）；
- 全量模式（不带 ``--incremental``）：从 ``MinutePanelStore`` 起始日全历史重建。

用法::

    python -m scripts.builders.build_alla_minute_factors --incremental
    python -m scripts.builders.build_alla_minute_factors --incremental --families fd_minute
    python -m scripts.builders.build_alla_minute_factors --incremental --only fd_jump fd_ent30
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from data.intraday import MinutePanelStore  # noqa: E402
from factor.factor_dict_factors import compute_minute_fd_panels  # noqa: E402
from factor.intraday_features import compute_im_stat_panels  # noqa: E402
from research.factor_pool import (  # noqa: E402
    FD_MINUTE_KEYS,
    IM_MICRO_KEYS,
    IM_STAT_KEYS,
    resolve_panel_path,
)
from scripts.builders import common  # noqa: E402
from scripts.builders.build_alla_alpha_panels import load_alla_panels  # noqa: E402
from scripts.builders.build_alla_fd_daily_factors import (  # noqa: E402
    load_balance,
    load_close_raw,
)
from scripts.builders.build_alla_intraday_factors import build_panels_from_store  # noqa: E402
from scripts.builders.registry import load_long_tables  # noqa: E402
from scripts.common.cli_common import setup_logging  # noqa: E402

log = setup_logging("build_alla_minute")
DATASET = "all_a_2018_2026"
WARMUP = 20160701

FAMILY_KEYS: dict[str, frozenset[str]] = {
    "im_stat": IM_STAT_KEYS,
    "im_micro": IM_MICRO_KEYS,
    "fd_minute": FD_MINUTE_KEYS,
}
ALL_MINUTE_KEYS: frozenset[str] = IM_STAT_KEYS | IM_MICRO_KEYS | FD_MINUTE_KEYS


def _load_status() -> pd.DataFrame | None:
    return load_long_tables(["stock_status"]).get("stock_status")


def _merge_incremental(
    old: pd.DataFrame,
    new_pnl: pd.DataFrame,
    cutoff: pd.Timestamp,
    cols: pd.Index,
) -> tuple[pd.DataFrame, int]:
    """保留 ``<= cutoff`` 的历史行，并用 ``> cutoff`` 的新算结果覆盖/追加（不二次 zscore）。"""
    add = new_pnl.loc[new_pnl.index > cutoff]
    if add.empty:
        return old.reindex(columns=cols).astype(np.float32), 0
    keep_old = old.loc[old.index <= cutoff].reindex(columns=cols)
    merged = pd.concat([keep_old, add.reindex(columns=cols)]).sort_index()
    merged = merged[~merged.index.duplicated(keep="last")].astype(np.float32)
    return merged, len(add)


def build_family_minute_panels(
    family: str,
    names: list[str],
    *,
    ds_dir: Path,
    px: dict[str, pd.DataFrame],
    industry: pd.DataFrame | None,
    close_adj: pd.DataFrame,
    target_idx: pd.DatetimeIndex,
    balance: pd.DataFrame | None = None,
    status: pd.DataFrame | None = None,
    incremental: bool = True,
    refresh_days: int = 0,
) -> dict[str, pd.DataFrame]:
    cols = close_adj.columns
    old_map: dict[str, tuple[pd.DataFrame, pd.Timestamp]] = {}
    need_incr: list[str] = []
    need_full: list[str] = []
    out: dict[str, pd.DataFrame] = {}

    refresh_cut = (
        pd.Timestamp(target_idx[-int(refresh_days) - 1])
        if refresh_days > 0 and len(target_idx) > int(refresh_days)
        else None
    )

    if incremental:
        skipped_missing: list[str] = []
        for name in names:
            old_p = resolve_panel_path(ds_dir, name, preproc="raw")
            if old_p is not None and old_p.exists():
                old = pd.read_parquet(old_p)
                old.index = pd.DatetimeIndex(old.index).normalize()
                old.columns = old.columns.astype(str)
                old_last = pd.Timestamp(old.index.max())
                cutoff = min(old_last, refresh_cut) if refresh_cut is not None else old_last
                if len(target_idx[target_idx > cutoff]) == 0:
                    continue
                old_map[name] = (old, cutoff)
                need_incr.append(name)
            else:
                skipped_missing.append(name)
        if skipped_missing:
            log.info("[%s] 增量模式跳过 %d 个未入库因子（全量建库请去掉 --incremental）：%s",
                     family, len(skipped_missing), skipped_missing[:5])
    else:
        need_full = list(names)

    if not need_incr and not need_full:
        log.info("[%s] 全部 %d 个因子已覆盖至 %s，跳过", family, len(names), target_idx[-1].date())
        return {}

    def _compute(todo: list[str], tail_days: int | None) -> dict[str, pd.DataFrame]:
        if family == "im_stat":
            return compute_im_stat_panels(
                todo, target_idx, cols, status=status, tail_days=tail_days,
            )
        if family == "im_micro":
            return build_panels_from_store(
                target_idx, cols, px["open"].loc[target_idx], close_adj.loc[target_idx],
                tail_days=tail_days,
            )
        if family == "fd_minute":
            if tail_days is not None:
                n_win = min(len(target_idx), int(tail_days) + 70)
                sub_idx = target_idx[-n_win:]
            else:
                sub_idx = target_idx
            px_sub = {k: v.loc[sub_idx] for k, v in px.items()}
            ind_sub = industry.loc[sub_idx] if industry is not None else None
            cr_sub = load_close_raw(sub_idx, cols)
            return compute_minute_fd_panels(
                todo, px_sub, cr_sub, balance, ind_sub, tail_days=tail_days,
            )
        raise ValueError(f"未知分钟因子族: {family}")

    if need_incr:
        min_last = min(v[1] for v in old_map.values())
        n_tail = int((target_idx > min_last).sum())
        t0 = time.time()
        log.info("[%s] 增量计算 %d 个因子（tail=%d 日，%s → %s）...",
                 family, len(need_incr), n_tail, min_last.date(), target_idx[-1].date())
        fresh = _compute(need_incr, tail_days=n_tail)
        n_updated = 0
        for name in need_incr:
            old, old_last = old_map[name]
            merged, n_add = _merge_incremental(old, fresh[name], old_last, cols)
            if n_add > 0:
                out[name] = merged
                n_updated += 1
        log.info("[%s] 增量完成：%d/%d 更新至 %s（%.1fs）",
                 family, n_updated, len(need_incr), target_idx[-1].date(), time.time() - t0)

    if need_full:
        t0 = time.time()
        log.info("[%s] 全量计算 %d 个因子（%s → %s）...",
                 family, len(need_full), target_idx[0].date(), target_idx[-1].date())
        fresh = _compute(need_full, tail_days=None)
        for name in need_full:
            out[name] = fresh[name].reindex(columns=cols).astype(np.float32)
        log.info("[%s] 全量完成：%d 个（%.1fs）", family, len(need_full), time.time() - t0)

    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="全A 5分钟高频因子族统一构建器（144 个）")
    ap.add_argument("--incremental", action="store_true",
                    help="仅流式计算新交易日尾段并拼接既有历史面板")
    ap.add_argument("--families", default="im_stat,im_micro,fd_minute",
                    help="逗号分隔的目标族（默认 im_stat,im_micro,fd_minute）")
    ap.add_argument("--refresh-days", type=int, default=0,
                    help="增量模式下强制回算并覆盖最近 N 个交易日（修复历史脏尾段用）")
    ap.add_argument("--no-ic", action="store_true",
                    help="仅原子写盘 panels/*.parquet，跳过全历史 4 周期 IC/registry 重算（快修尾段用）")
    ap.add_argument("--only", nargs="+", default=None, help="只构建指定因子名")
    args = ap.parse_args()

    from config import Config

    store = MinutePanelStore.open(5, "all_a")
    store_days = store.all_days()
    if not store_days:
        raise SystemExit("min5_all_a 稠密面板为空")
    store_last = pd.Timestamp(str(store_days[-1]))

    ds_dir = Path(str(Config.get()["factor_library"]["root"])) / DATASET
    px, industry, close_adj = load_alla_panels(WARMUP)
    target_idx = close_adj.index[close_adj.index <= store_last]
    log.info("目标区间：%s → %s（%d 日，min5_all_a 末日 %d）",
             target_idx[0].date(), target_idx[-1].date(), len(target_idx), store_days[-1])

    req_fams = [f.strip() for f in args.families.split(",") if f.strip()]
    bad_f = [f for f in req_fams if f not in FAMILY_KEYS]
    if bad_f:
        raise SystemExit(f"未知族 {bad_f}，可选 {sorted(FAMILY_KEYS)}")

    only_set = set(args.only) if args.only else None
    if only_set:
        bad_n = sorted(only_set - ALL_MINUTE_KEYS)
        if bad_n:
            raise SystemExit(f"未知 5 分钟因子：{bad_n}")

    balance = load_balance() if "fd_minute" in req_fams else None
    status = _load_status() if "im_stat" in req_fams else None

    total_written = 0
    for fam in req_fams:
        names = sorted(FAMILY_KEYS[fam])
        if only_set is not None:
            names = [n for n in names if n in only_set]
        if not names:
            continue
        panels = build_family_minute_panels(
            fam, names, ds_dir=ds_dir, px=px, industry=industry,
            close_adj=close_adj, target_idx=target_idx,
            balance=balance, status=status, incremental=args.incremental,
            refresh_days=args.refresh_days,
        )
        if not panels:
            continue
        if args.no_ic:
            from data.atomic_io import write_parquet_atomic
            for n, df in panels.items():
                write_parquet_atomic(df.replace([np.inf, -np.inf], np.nan).astype(np.float32),
                                     ds_dir / "panels" / f"{n}.parquet")
        else:
            common.write_family_panels(
                ds_dir,
                panels,
                family=fam,
                set_name=fam,
                labels={n: n for n in panels},
                close_adj=close_adj,
                clip=None,
                only=(next(iter(panels)) if only_set and len(panels) == 1 else None),
            )
        total_written += len(panels)

    log.info("全A 5分钟因子构建完成：共更新 %d 个面板（止 %s）",
             total_written, target_idx[-1].date())


if __name__ == "__main__":
    main()
