"""全量重建日频 IC 缓存（``ic_h{1,5,10,20}``，支持原始面板与训练同源 ``fundind`` 面板）。

背景（2026-12-03）
------------------
1. ``build_alla_alpha_panels`` 此前直接覆写 ``ic_h{h}.parquet``，导致非 alpha 族
   （基本面/股东/另类/P5 等 338 列）在重建 alpha 后被冲掉（已修为 upsert）；
2. 特征筛选 ``rolling_grid_alla --stage select`` 过去一直读原始面板的 ``ic_h*``，
   而训练用的是 ``panels_neu_fundind`` —— 「筛用原始、训用中性化」存在口径错位。

本脚本按 ``registry.csv`` 全量因子并发重算四周期 IC：
- ``--source raw``     ：读 ``panels/`` → 写 ``ic_h{h}.parquet``（修补全量 1136 列）
- ``--source fundind`` ：读 ``panels_neu_fundind`` 覆盖层 + ``panels_neu`` 基准层
                         → 写 ``ic_h{h}_fundind.parquet``（与 ``--preproc ortho_fundind`` 逐位同源）
- ``--source all``     ：依次跑 ``raw`` 与 ``fundind``

用法::

    python -m scripts.builders.build_alla_ic_cache --source all --workers 6
    python -m scripts.builders.build_alla_ic_cache --source fundind --workers 6
"""
from __future__ import annotations

import argparse
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from data.atomic_io import write_parquet_atomic  # noqa: E402
from research.alla_common import BASE_DIR, ds_root  # noqa: E402
from research.factor_pool import resolve_panel_path  # noqa: E402
from scripts.builders.common import IC_CODE_STRIDE, load_close_adj  # noqa: E402
from scripts.common.cli_common import setup_logging  # noqa: E402
from stats.ic import MIN_IC_SAMPLES, calc_ic_series  # noqa: E402

log = setup_logging("build_alla_ic_cache")
HORIZONS = (1, 5, 10, 20)

# 子进程共享状态（优先读预展宽 close_adj.parquet，避免多进程重复 unstack 10M 行日线 OOM）
_G_FWD: dict[int, pd.DataFrame] = {}
_G_IC_CODES: list[str] = []
_G_INDEX: pd.DatetimeIndex | None = None


def _load_close_fast() -> pd.DataFrame:
    fp = BASE_DIR / "close_adj.parquet"
    if fp.exists():
        return pd.read_parquet(fp)
    return load_close_adj()


def _init_worker(horizons: tuple[int, ...], stride: int) -> None:
    global _G_FWD, _G_IC_CODES, _G_INDEX
    close_adj = _load_close_fast()
    _G_INDEX = close_adj.index
    _G_IC_CODES = list(close_adj.columns[::stride])
    _G_FWD = {
        h: close_adj.pct_change(h, fill_method=None).shift(-h)[_G_IC_CODES]
        for h in horizons
    }


def _calc_one_chunk(items: list[tuple[str, str]]) -> dict[int, dict[str, np.ndarray]]:
    import pyarrow.parquet as pq

    out: dict[int, dict[str, np.ndarray]] = {h: {} for h in _G_FWD}
    ic_set = set(_G_IC_CODES)
    for name, path_str in items:
        schema_cols = set(pq.read_schema(path_str).names)
        codes = [c for c in _G_IC_CODES if c in schema_cols]
        if not codes:
            continue
        psub = pd.read_parquet(path_str, columns=codes)
        for h, fwd in _G_FWD.items():
            s = calc_ic_series(psub, fwd[codes] if len(codes) < len(ic_set) else fwd,
                               min_samples=MIN_IC_SAMPLES).reindex(_G_INDEX)
            out[h][name] = s.to_numpy(dtype=np.float32)
    return out


def _resolve_paths(ds: Path, names: list[str], source: str) -> list[tuple[str, str]]:
    if source not in ("raw", "fundind"):
        raise ValueError(f"未知 source: {source!r}（可选 raw / fundind）")
    out = []
    for n in names:
        fp = resolve_panel_path(ds, n, preproc=source)
        if fp is not None:
            out.append((n, str(fp)))
    return out


def build_source(ds: Path, source: str, horizons: tuple[int, ...] = HORIZONS,
                 workers: int = 8, stride: int = IC_CODE_STRIDE,
                 missing_only: bool = False) -> dict[int, Path]:
    t0 = time.time()
    reg = pd.read_csv(ds / "registry.csv", usecols=["name"])
    names = sorted(reg["name"].dropna().astype(str).unique())
    close_adj = _load_close_fast()
    idx = close_adj.index
    latest_dt = pd.Timestamp(idx.max())
    del close_adj

    sfx = "" if source == "raw" else f"_{source}"
    existing: dict[int, pd.DataFrame] = {}
    if missing_only:
        common_have: set[str] | None = None
        stale_dates = False
        for h in horizons:
            ep = ds / f"ic_h{h}{sfx}.parquet"
            if ep.exists():
                df_e = pd.read_parquet(ep)
                df_e.index = pd.DatetimeIndex(df_e.index)
                existing[h] = df_e
                if df_e.empty or pd.Timestamp(df_e.index.max()) < latest_dt:
                    stale_dates = True
                cols_e = set(df_e.columns)
                common_have = cols_e if common_have is None else (common_have & cols_e)
            else:
                common_have = set()
        if stale_dates:
            log.warning("[%s] 已有 IC 缓存末日落后于 close_adj(%s)，自动关闭 --missing-only 执行全量刷新",
                        source, latest_dt.date())
            missing_only = False
            existing.clear()
        elif common_have:
            names = [n for n in names if n not in common_have]
    items = _resolve_paths(ds, names, source)
    log.info("[%s] 待算 %d 因子 × %d 周期（workers=%d, stride=%d, missing_only=%s）",
             source, len(items), len(horizons), workers, stride, missing_only)

    # 切成适量批次，兼顾负载均衡与 IPC 开销
    chunk_size = max(12, len(items) // max(1, workers * 4)) if items else 1
    chunks = [items[i:i + chunk_size] for i in range(0, len(items), chunk_size)]

    acc: dict[int, dict[str, np.ndarray]] = {h: {} for h in horizons}
    if not items:
        log.info("[%s] 无缺失因子，跳过重算", source)
    elif workers <= 1:
        _init_worker(horizons, stride)
        for k, ch in enumerate(chunks, 1):
            part = _calc_one_chunk(ch)
            for h in horizons:
                acc[h].update(part[h])
            if k % 4 == 0 or k == len(chunks):
                log.info("[%s] 进度 %d/%d 批（%.0fs）", source, k, len(chunks), time.time() - t0)
    else:
        with ProcessPoolExecutor(
            max_workers=workers, initializer=_init_worker,
            initargs=(horizons, stride),
        ) as ex:
            for k, part in enumerate(ex.map(_calc_one_chunk, chunks), 1):
                for h in horizons:
                    acc[h].update(part[h])
                if k % 4 == 0 or k == len(chunks):
                    log.info("[%s] 进度 %d/%d 批（%.0fs）", source, k, len(chunks), time.time() - t0)

    written: dict[int, Path] = {}
    for h in horizons:
        cols_sorted = sorted(acc[h])
        new_df = pd.DataFrame({c: acc[h][c] for c in cols_sorted}, index=idx, dtype=np.float32)
        if missing_only and h in existing:
            old = existing[h]
            old.index = pd.DatetimeIndex(old.index)
            keep = [c for c in old.columns if c not in new_df.columns]
            u_idx = old.index.union(new_df.index).sort_values()
            df = pd.concat([old[keep].reindex(u_idx), new_df.reindex(u_idx)], axis=1)
            df = df[sorted(df.columns)].astype(np.float32)
        else:
            df = new_df
        df.index.name = "date"
        out_path = ds / f"ic_h{h}{sfx}.parquet"
        write_parquet_atomic(df, out_path)
        written[h] = out_path
        log.info("[%s] 落盘 %s：%d 因子 × %d 日（%.0fs）",
                 source, out_path.name, df.shape[1], len(df), time.time() - t0)
    return written


def main() -> int:
    ap = argparse.ArgumentParser(description="全量重建全A日频 IC 缓存（支持 raw 与 fundind 同源）")
    ap.add_argument("--source", default="all", choices=["raw", "fundind", "all"])
    ap.add_argument("--horizons", default="1,5,10,20")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--missing-only", action="store_true",
                    help="仅补算既有 ic_h* 中缺失的因子列，保留已有列")
    ap.add_argument("--dataset", default=None, help="数据集名（默认 ds_root()）")
    args = ap.parse_args()

    ds = ds_root() if not args.dataset else ds_root().parent / args.dataset
    horizons = tuple(int(x) for x in args.horizons.split(",") if x.strip())
    sources = ("raw", "fundind") if args.source == "all" else (args.source,)
    for src in sources:
        build_source(ds, src, horizons=horizons, workers=args.workers,
                     missing_only=args.missing_only)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
