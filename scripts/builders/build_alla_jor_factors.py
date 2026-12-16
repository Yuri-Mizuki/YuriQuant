"""业绩公告跳空因子族（jor）——招商《成长投资全解析》6.3 节口径。

来源：招商证券 任瞳/刘凯/董晓宇，2026-08-20，《成长投资全解析——基本面量化
系列研究之六》6.3 节「盈余公告后次日开盘跳空超额 JOR」。

产出 2 个面板（事件族，规模/通道与现有 evt 并列）：
  - jor_last : 过去 50 个交易日内**最近一次**业绩报告（预告/快报/正式财报）
                对应公告次日开盘跳空超额（个股隔夜开盘收益 − 全A隔夜市场收益）
  - jor_max  : 过去 50 个交易日内全部业绩报告事件的 JOR 最大值

口径细节（与报告对齐 + 本项目落地差异）：
- 「开盘跳空超额」= 公告后首个交易日隔夜收益（复权开盘 / 前收 − 1）减去当日
  全A等权隔夜收益均值。报告用中证全指隔夜；本地缓存无 000985 日线，改用全A
  等权截面均值作市场代理（同日、无前视，隔夜市场 beta≈1）。
- 公告后首个交易日 = **严格晚于 ann_date** 的第一个交易日（A股定期报告/预告多在
  盘后披露，取次日防前视；ann_date 落在非交易日时即其后首个交易日）。
- 三类事件源：业绩预告 profit_notice、业绩快报 profit_express、正式财报 income
  （合并累计口径去重后取首次 ann_date）。同一 (code, ann_date) 只记一次。
- 事件值只能从"反应日"开始观测：面板在反应日及之后 W=50 个交易日内有效
  （jor_last 用 ffill(limit=W-1)，jor_max 用 rolling(W).max()）。
- 停牌导致隔夜收益缺失的事件不产生取值（NaN），不向后顺延。

用法:
    python -m scripts.builders.build_alla_jor_factors            # 全量
    python -m scripts.builders.build_alla_jor_factors --resume
    python -m scripts.builders.build_alla_jor_factors --only jor_last
"""
from __future__ import annotations

import argparse
import gc
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config import Config  # noqa: E402
from data.financials import to_datetime_col  # noqa: E402
from data.fundamental import select_consolidated_cumulative  # noqa: E402
from data.in_market import in_market_mask  # noqa: E402
from data.panels import KEEP_FROM  # noqa: E402
from scripts.builders import common  # noqa: E402
from scripts.common.cli_common import setup_logging  # noqa: E402

log = setup_logging("build_alla_jor")
DATASET = "all_a_2018_2026"

#: 事件有效期（交易日）：报告「过去 50 日」
WINDOW = 50
#: 隔夜跳空截断（小数收益，±50% 只防数据错）
CLIP_GAP = (-0.5, 0.5)


def _load_overnight(cache_root: Path):
    """全A隔夜收益面板 + 复权收盘（同 load_close_adj 口径，但一次读盘拿 open）。"""
    daily = pd.read_parquet(cache_root / "daily_all_a.parquet",
                            columns=["open", "close"])
    daily.index = daily.index.set_levels(
        daily.index.levels[0].normalize(), level=0)
    k0 = pd.Timestamp(KEEP_FROM)
    # 多留一年做前收 lookback（2015 起）
    daily = daily[daily.index.get_level_values(0) >= k0 - pd.Timedelta(days=365)]

    bf = pd.read_parquet(cache_root / "backward_factor.parquet")
    bf.index = bf.index.normalize()
    bf = bf.loc[bf.index >= k0 - pd.Timedelta(days=365)]

    close_raw = daily["close"].unstack()
    open_raw = daily["open"].unstack()
    cols = close_raw.columns.intersection(bf.columns)
    idx = close_raw.index.intersection(bf.index)
    close_raw = close_raw.reindex(index=idx, columns=cols).astype(np.float32)
    open_raw = open_raw.reindex(index=idx, columns=cols).astype(np.float32)
    bf = bf.reindex(index=idx, columns=cols).astype(np.float32)

    close_adj = (close_raw * bf)
    open_adj = (open_raw * bf)
    overnight = (open_adj / close_adj.shift(1) - 1.0)
    overnight = overnight.replace([np.inf, -np.inf], np.nan)

    # 市场代理：当日全A等权隔夜收益均值（当日截面，无前视）
    cnt = overnight.notna().sum(axis=1)
    mkt = overnight.mean(axis=1)
    mkt = mkt.where(cnt >= 500)
    gap = overnight.sub(mkt, axis=0).astype(np.float32)
    return close_adj, gap


def _gather_events(cache_root: Path, income: pd.DataFrame) -> pd.DataFrame:
    """三类业绩公告事件的 (code, ann_date) 去重表。"""
    parts: list[pd.DataFrame] = []

    # ① 业绩预告
    n = pd.read_parquet(cache_root / "profit_notice.parquet",
                        columns=["code", "ann_date", "report_period"])
    n["ann_date"] = to_datetime_col(n["ann_date"])
    n = n.dropna(subset=["code", "ann_date"])
    n = n.drop_duplicates(subset=["code", "ann_date"])
    parts.append(n[["code", "ann_date"]].assign(src="notice"))

    # ② 业绩快报
    e = pd.read_parquet(cache_root / "profit_express.parquet",
                        columns=["code", "ann_date", "report_period"])
    e["ann_date"] = to_datetime_col(e["ann_date"])
    e = e.dropna(subset=["code", "ann_date"])
    e = e.drop_duplicates(subset=["code", "ann_date"])
    parts.append(e[["code", "ann_date"]].assign(src="express"))

    # ③ 正式财报（合并累计；同一报告期取首次披露 ann_date，避免更正公告重复计事件）
    inc = select_consolidated_cumulative(income)
    f = inc[["code", "ann_date", "report_period"]].copy()
    f["ann_date"] = to_datetime_col(f["ann_date"])
    f = f.dropna(subset=["code", "ann_date", "report_period"])
    f = f.sort_values(["code", "report_period", "ann_date"])
    f = f.drop_duplicates(subset=["code", "report_period"], keep="first")
    f = f.drop_duplicates(subset=["code", "ann_date"])
    parts.append(f[["code", "ann_date"]].assign(src="formal"))

    ev = pd.concat(parts, ignore_index=True)
    ev["ann_date"] = pd.to_datetime(ev["ann_date"]).dt.normalize()
    ev = ev.drop_duplicates(subset=["code", "ann_date"], keep="first")
    return ev


def build_panels(cache_root: Path, income: pd.DataFrame, close_adj: pd.DataFrame,
                 gap: pd.DataFrame):
    cal = close_adj.index
    codes = close_adj.columns

    ev = _gather_events(cache_root, income)
    ev = ev[ev["code"].isin(codes)]
    lo = cal[0] - pd.Timedelta(days=1)
    hi = cal[-1]
    ev = ev[(ev["ann_date"] >= lo) & (ev["ann_date"] < hi)].reset_index(drop=True)
    log.info("事件数 %d（预告/快报/正式合计去重后）", len(ev))

    ann = pd.DatetimeIndex(ev["ann_date"]).values.astype("datetime64[ns]")
    cal_ns = cal.values.astype("datetime64[ns]")
    pos = np.searchsorted(cal_ns, ann, side="right")
    ok = pos < len(cal)
    ev = ev.loc[ok].reset_index(drop=True)
    pos = pos[ok]

    # 反应日（=cal[pos]）隔夜跳空超额；停牌缺失 → NaN
    gap_np = gap.to_numpy(dtype=np.float32)
    code_pos = codes.get_indexer(ev["code"].to_numpy())
    ok2 = code_pos >= 0
    pos = pos[ok2]
    code_pos = code_pos[ok2]
    vals = gap_np[pos, code_pos]
    valid = np.isfinite(vals)
    pos, code_pos, vals = pos[valid], code_pos[valid], vals[valid]
    log.info("有效事件 %d（有行情/非停牌 %d）", len(vals), int(valid.sum()))

    E = np.full((len(cal), len(codes)), np.nan, dtype=np.float32)
    E[pos, code_pos] = vals
    E = pd.DataFrame(E, index=cal, columns=codes)

    jor_last = E.ffill(limit=WINDOW - 1)
    jor_max = E.rolling(WINDOW, min_periods=1).max()

    # 只在 [KEEP_FROM, ...] 落盘；在市掩码兜住退市边界
    k0 = pd.Timestamp(KEEP_FROM)
    m = in_market_mask(cal, codes)
    out = {}
    for nm, p in (("jor_last", jor_last), ("jor_max", jor_max)):
        q = p.loc[cal >= k0].astype(np.float32)
        if m is not None:
            q = q.where(m.reindex(index=q.index, columns=q.columns))
        out[nm] = q.replace([np.inf, -np.inf], np.nan)

    ev_vals = pd.Series(vals)
    log.info("JOR 事件值分布: mean=%+.4f std=%.4f p1=%+.4f p99=%+.4f",
             ev_vals.mean(), ev_vals.std(), ev_vals.quantile(0.01),
             ev_vals.quantile(0.99))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--only", nargs="+", default=None)
    args = ap.parse_args()

    cache_root = Path(str(Config.cache()["root"]))
    lib_root = Path(str(Config.get()["factor_library"]["root"]))
    ds_dir = lib_root / DATASET

    t0 = time.time()
    close_adj, gap = _load_overnight(cache_root)
    income = pd.read_parquet(cache_root / "income.parquet",
                             columns=["code", "ann_date", "report_period",
                                      "statement_type"])
    gc.collect()
    panels = build_panels(cache_root, income, close_adj, gap)
    del income
    gc.collect()

    labels = {
        "jor_last": "业绩公告次日开盘跳空超额-最近一次(过去50交易日)",
        "jor_max": "业绩公告次日开盘跳空超额-50日最大值",
    }
    common.write_family_panels(
        ds_dir, panels,
        family="jor", set_name="jor", labels=labels,
        close_adj=close_adj, clip=CLIP_GAP,
        resume=args.resume,
        only=(args.only[0] if args.only else None),
    )
    log.info("JOR 因子族完成 %.0fs", time.time() - t0)


if __name__ == "__main__":
    main()
