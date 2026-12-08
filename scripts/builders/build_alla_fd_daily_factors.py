"""全A纯日线《因子字典》因子族（fd_daily，18 个）→ 并入 all_a_2018_2026 数据集。

与在线 ``scripts/builders/registry.py::_compute_fd_daily`` 共用唯一真源
:func:`factor.factor_dict_factors.compute_daily_fd_panels`，彻底消除
``build_fd_factors.py`` 静态停在 2025-12-31 与在线无路径的断层。

支持两种模式：
- ``--incremental``（月度重建默认）：仅截取 ``新交易日数 + 160 预热日`` 计算全部
  18 个因子的增量尾段并拼接既有历史面板（与全历史计算逐位等价，耗时 ~1 分钟）；
- 默认（全量）：从 2016-07-01 预热算全历史并落盘 ``panels/{name}.parquet``。

用法::

    python -m scripts.builders.build_alla_fd_daily_factors --incremental
    python -m scripts.builders.build_alla_fd_daily_factors --only fd_csad21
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

from factor.factor_dict_factors import compute_daily_fd_panels  # noqa: E402
from factor.preprocessing import standardize_zscore  # noqa: E402
from research.factor_pool import FD_DAILY_KEYS, resolve_panel_path  # noqa: E402
from scripts.builders import common  # noqa: E402
from scripts.builders.build_alla_alpha_panels import load_alla_panels  # noqa: E402
from scripts.common.cli_common import setup_logging  # noqa: E402

log = setup_logging("build_alla_fd_daily")
DATASET = "all_a_2018_2026"
WARMUP = 20160701
#: 覆盖最大时序窗口（fd_csad21=120d / fd_mmd21=81d）+ 安全缓冲
INCR_WARMUP_DAYS = 160


def load_balance() -> pd.DataFrame:
    from config import Config
    from data.fundamental import select_consolidated_cumulative

    p = Path(str(Config.cache()["root"])) / "balance_sheet.parquet"
    if not p.exists():
        return pd.DataFrame()
    return select_consolidated_cumulative(pd.read_parquet(p))


def load_close_raw(index: pd.DatetimeIndex, columns: pd.Index) -> pd.DataFrame:
    from config import Config

    p = Path(str(Config.cache()["root"])) / "daily_all_a.parquet"
    daily = pd.read_parquet(p, columns=["close"])
    daily.index = daily.index.set_levels(daily.index.levels[0].normalize(), level=0)
    d = daily[daily.index.get_level_values(0).isin(index)].reset_index()
    d["date"] = d["date"].dt.normalize()
    raw = d.pivot(index="date", columns="code", values="close").sort_index()
    return raw.reindex(index=index, columns=columns).astype(np.float32)


def is_already_zscored(df: pd.DataFrame) -> bool:
    """探测历史原始面板是否已按截面 zscore 落盘（早期 register_panels 口径）。"""
    if df.empty:
        return False
    s = df.iloc[-1].dropna()
    if len(s) < 50:
        return False
    return abs(float(s.mean())) < 1e-2 and abs(float(s.std()) - 1.0) < 0.05


def build_panels(
    names: list[str],
    *,
    ds_dir: Path,
    incremental: bool = False,
) -> tuple[dict[str, pd.DataFrame], pd.DataFrame]:
    px, industry, close_adj = load_alla_panels(WARMUP)
    cal_idx, cols = close_adj.index, close_adj.columns
    balance = load_balance()

    old_map: dict[str, tuple[pd.DataFrame, pd.Timestamp]] = {}
    need_full: list[str] = []
    need_incr: list[str] = []
    out: dict[str, pd.DataFrame] = {}

    if incremental:
        for name in names:
            old_p = resolve_panel_path(ds_dir, name, preproc="raw")
            if old_p is not None and old_p.exists():
                old = pd.read_parquet(old_p)
                old.index = pd.DatetimeIndex(old.index).normalize()
                old.columns = old.columns.astype(str)
                old_last = pd.Timestamp(old.index.max())
                if len(cal_idx[cal_idx > old_last]) == 0:
                    log.info("[%s] 已覆盖至 %s，沿用历史", name, old_last.date())
                    out[name] = old.reindex(columns=cols).astype(np.float32)
                else:
                    old_map[name] = (old, old_last)
                    need_incr.append(name)
            else:
                need_full.append(name)
    else:
        need_full = list(names)

    if need_incr:
        min_last = min(v[1] for v in old_map.values())
        n_new = int((cal_idx > min_last).sum())
        n_win = min(len(cal_idx), n_new + INCR_WARMUP_DAYS)
        sub_idx = cal_idx[-n_win:]
        log.info(
            "增量续算 %d 个纯日线 FD 因子（窗口 %d 日：%s ~ %s，新增 %d 日）",
            len(need_incr), len(sub_idx), sub_idx[0].date(), sub_idx[-1].date(), n_new,
        )
        px_sub = {k: v.loc[sub_idx] for k, v in px.items()}
        ind_sub = industry.loc[sub_idx] if industry is not None else None
        cr_sub = load_close_raw(sub_idx, cols)
        t0 = time.time()
        max_tail = max(int((sub_idx > old_map[n][1]).sum()) for n in need_incr)
        new_panels = compute_daily_fd_panels(
            need_incr, px_sub, cr_sub, balance, ind_sub, tail_days=max_tail,
        )
        for i, name in enumerate(need_incr, 1):
            old, old_last = old_map[name]
            add = new_panels[name].loc[new_panels[name].index > old_last]
            if is_already_zscored(old):
                add = standardize_zscore(add)
            merged = pd.concat(
                [old.reindex(columns=cols), add.reindex(columns=cols)]
            ).sort_index()
            merged = merged[~merged.index.duplicated(keep="last")].astype(np.float32)
            out[name] = merged
            log.info("[%2d/%d] %s 增量 +%d 日 → %s",
                     i, len(need_incr), name, len(add), merged.index.max().date())
        log.info("纯日线 FD 批量增量完成（%d 因子，%.1fs）", len(need_incr), time.time() - t0)

    if need_full:
        t0 = time.time()
        cr_full = load_close_raw(cal_idx, cols)
        out.update(compute_daily_fd_panels(need_full, px, cr_full, balance, industry))
        log.info("纯日线 FD 批量全量完成（%d 因子，%.1fs）", len(need_full), time.time() - t0)

    return out, close_adj


def main() -> None:
    ap = argparse.ArgumentParser(description="全A纯日线 fd_* 18 因子面板构建")
    ap.add_argument("--incremental", action="store_true",
                    help="仅截取新交易日+160预热日增量续算并拼接历史面板")
    ap.add_argument("--only", nargs="+", default=None, help="只构建指定因子名")
    args = ap.parse_args()

    from config import Config

    names = sorted(FD_DAILY_KEYS) if not args.only else list(args.only)
    bad = [n for n in names if n not in FD_DAILY_KEYS]
    if bad:
        raise SystemExit(f"未知纯日线 fd 因子：{bad}（可选 {sorted(FD_DAILY_KEYS)}）")

    ds_dir = Path(str(Config.get()["factor_library"]["root"])) / DATASET
    panels, close_adj = build_panels(names, ds_dir=ds_dir, incremental=args.incremental)

    common.write_family_panels(
        ds_dir,
        panels,
        family="fd_daily",
        set_name="fd_daily",
        labels={n: n for n in names},
        close_adj=close_adj,
        clip=None,
        only=(names[0] if args.only and len(names) == 1 else None),
    )
    log.info("纯日线 FD 因子族构建完成（%d 个）", len(panels))


if __name__ == "__main__":
    main()
