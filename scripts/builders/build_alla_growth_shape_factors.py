"""成长路径/动能形状因子族（gpath）——招商《成长投资全解析》第三、四章口径。

来源：招商证券 任瞳/刘凯/董晓宇，2026-08-20，《成长投资全解析——基本面量化
系列研究之六》第 14-23 页。

只取主表可算的「形状」类因子（净利润 / 营业收入 两种主口径，总资产口径报告
自身 IC 偏低 1.1%~2.0% 且斜率不显著，不做），共 12 个面板：

成长路径（第三章）:
  ① gp_disp_np / gp_disp_rev   近 5 期单季位移路程比 = (末-初) / Σ|相邻两期差|
  ② gp_up_np   / gp_up_rev     近 20 期 TTM 上涨次数占比 = 涨 / (涨+跌)
  ③ gp_r2_np   / gp_r2_rev     近 5 期单季线性回归拟合程度 = sign(末-初) × R²
成长动能（第四章）:
  ④ gk_accel_np / gk_accel_rev  TTM 同比增速环比变化 g_t - g_{t-1}
  ⑤ gk_pct_np  / gk_pct_rev    单季同比增速过去 8 期时序分位点
  ⑥ gk_slope_np / gk_slope_rev 单季同比增速过去 8 期对 1..8 回归斜率

口径细节（与报告对齐 + 本项目落地差异）：
- 「单季」由利润表年初至今累计值拆出（data.fundamental.add_single_quarter）；
  「TTM」= 本期累计 + 上年年报 - 上年同期（add_ttm_yoy）。
- 窗口连续性：窗口内各报告期季度序号必须严格连续（跨度 = w-1），防缺季把
  窗口拼稀；窗口内任一值缺失即 NaN。
- 单季同比增速与 TTM 同比增速：**基期 <= 0 一律置 NaN**（亏损基期同比无经济
  含义，研报 9.2 节低基数效应的直接落地）。
- 加速度用 TTM 同比增速（报告表 6 结论：TTM 优于单季）；分位点/斜率用单季
  同比增速、窗口 8 期（报告表 7/8 口径）。
- 上涨次数占比用 TTM 口径（报告表 4 结论：TTM 优于单季）。
- 拟合程度 R² 用单季口径、窗口 5 期（报告表 5 口径）。

用法:
    python -m scripts.builders.build_alla_growth_shape_factors
    python -m scripts.builders.build_alla_growth_shape_factors --resume
    python -m scripts.builders.build_alla_growth_shape_factors --only gp_r2_np
"""
from __future__ import annotations

import argparse
import gc
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config import Config  # noqa: E402
from data.financials import to_datetime_col  # noqa: E402
from data.fundamental import (  # noqa: E402
    add_single_quarter,
    add_ttm_yoy,
    select_consolidated_cumulative,
)
from scripts.builders import common  # noqa: E402
from scripts.builders.build_alla_constructed_factors import pit  # noqa: E402
from scripts.common.cli_common import setup_logging  # noqa: E402

log = setup_logging("build_alla_growth_shape")
DATASET = "all_a_2018_2026"

DISP_W = 5     # 位移路程比 / 回归拟合程度：近 5 期
UP_W = 20      # 上涨次数占比：近 20 期 TTM
MOM_W = 8      # 时序分位点 / 回归斜率 / 加速度链：8 期单季同比

NAMES = [
    "gp_disp_np", "gp_disp_rev",
    "gp_up_np", "gp_up_rev",
    "gp_r2_np", "gp_r2_rev",
    "gk_accel_np", "gk_accel_rev",
    "gk_pct_np", "gk_pct_rev",
    "gk_slope_np", "gk_slope_rev",
]
LABELS = {
    "gp_disp_np": "近5期单季净利润位移路程比(正向)",
    "gp_disp_rev": "近5期单季营收位移路程比(正向)",
    "gp_up_np": "近20期净利润TTM上涨次数占比(正向)",
    "gp_up_rev": "近20期营收TTM上涨次数占比(正向)",
    "gp_r2_np": "近5期单季净利润回归拟合程度sign×R2(正向)",
    "gp_r2_rev": "近5期单季营收回归拟合程度sign×R2(正向)",
    "gk_accel_np": "净利润TTM同比增速环比加速度(正向)",
    "gk_accel_rev": "营收TTM同比增速环比加速度(正向)",
    "gk_pct_np": "单季净利润同比增速8期时序分位点(正向)",
    "gk_pct_rev": "单季营收同比增速8期时序分位点(正向)",
    "gk_slope_np": "单季净利润同比增速8期时序回归斜率(正向)",
    "gk_slope_rev": "单季营收同比增速8期时序回归斜率(正向)",
}


# ---------------------------------------------------------------------------
# 窗口函数：输入 (m, w) 窗口矩阵，返回 (m,) 因子值
# ---------------------------------------------------------------------------
def _f_disp(W: np.ndarray) -> np.ndarray:
    disp = W[:, -1] - W[:, 0]
    path = np.abs(np.diff(W, axis=1)).sum(axis=1)
    return np.where(path > 0, disp / path, np.nan)


def _f_up(W: np.ndarray) -> np.ndarray:
    diff = np.diff(W, axis=1)
    up = (diff > 0).sum(axis=1)
    dn = (diff < 0).sum(axis=1)
    tot = up + dn
    return np.where(tot > 0, up / tot, np.nan)


def _f_r2(W: np.ndarray) -> np.ndarray:
    w = W.shape[1]
    x = np.arange(w, dtype=np.float64)
    xc = x - x.mean()
    yc = W - W.mean(axis=1, keepdims=True)
    slope = yc @ xc / float(xc @ xc)
    ss_res = ((yc - slope[:, None] * xc[None, :]) ** 2).sum(axis=1)
    ss_tot = (yc ** 2).sum(axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        r2 = np.where(ss_tot > 0, 1.0 - ss_res / ss_tot, 1.0)
    return np.sign(W[:, -1] - W[:, 0]) * r2


def _f_pct(W: np.ndarray) -> np.ndarray:
    w = W.shape[1]
    last = W[:, -1:]
    lt = (W < last).sum(axis=1)
    eq = (W == last).sum(axis=1)
    return (lt + 0.5 * (eq - 1)) / (w - 1)


def _f_slope(W: np.ndarray) -> np.ndarray:
    w = W.shape[1]
    x = np.arange(w, dtype=np.float64)
    xc = x - x.mean()
    yc = W - W.mean(axis=1, keepdims=True)
    return yc @ xc / float(xc @ xc)


def _windowed(d: pd.DataFrame, col: str, w: int, fn) -> np.ndarray:
    """按 code 滑窗：要求窗口内季度序号连续（跨度 w-1）且无 NaN。"""
    res = np.full(len(d), np.nan)
    y = d[col].to_numpy(dtype=np.float64)
    q = d["_qord"].to_numpy(dtype=np.int64)
    for _, pos in d.groupby("code", sort=False).indices.items():
        pos = np.asarray(pos)
        if len(pos) < w:
            continue
        yv = y[pos]
        qv = q[pos]
        W = sliding_window_view(yv, w)
        ok = (qv[w - 1:] - qv[:len(qv) - w + 1] == (w - 1)) & np.isfinite(W).all(axis=1)
        if not ok.any():
            continue
        res[pos[w - 1:][ok]] = fn(W[ok])
    return res


def build_panels(income: pd.DataFrame, cal_idx, codes) -> dict[str, pd.DataFrame]:
    inc = select_consolidated_cumulative(income)
    inc = add_single_quarter(inc, "NET_PRO_INCL_MIN_INT_INC", "NP_SQ")
    inc = add_single_quarter(inc, "OPERA_REV", "REV_SQ")
    inc = add_ttm_yoy(inc, "NET_PRO_INCL_MIN_INT_INC", "NP_TTM", None)
    inc = add_ttm_yoy(inc, "OPERA_REV", "REV_TTM", None)

    d = inc[["code", "ann_date", "report_period", "statement_type",
             "NP_SQ", "REV_SQ", "NP_TTM", "REV_TTM"]].copy()
    d["ann_date"] = to_datetime_col(d["ann_date"])
    d["report_period"] = to_datetime_col(d["report_period"])
    d = d.dropna(subset=["code", "report_period", "ann_date"])
    st = (d["statement_type"].astype(str).str.strip()
          .str.replace(r"\.0$", "", regex=True))
    d = d.assign(_st_rank=st.map({"1": 3, "5": 2, "6": 1}).fillna(0).astype(int))
    d = d.sort_values(["code", "report_period", "_st_rank", "ann_date"])
    d = d.drop_duplicates(subset=["code", "report_period"], keep="last")
    d = d.drop(columns=["_st_rank", "statement_type"]).reset_index(drop=True)
    d["_qord"] = (d["report_period"].dt.year * 4
                  + (d["report_period"].dt.quarter - 1)).astype(np.int64)

    # ---- 单季同比增速（基期<=0 置 NaN） ----
    for col, yoy_col in (("NP_SQ", "NP_SQ_YOY"), ("REV_SQ", "REV_SQ_YOY")):
        g = d.groupby("code", sort=False)
        base = g[col].shift(4)
        span = d["_qord"] - g["_qord"].shift(4)
        cur = d[col]
        ok = (span == 4) & (base > 0) & cur.notna() & base.notna()
        with np.errstate(invalid="ignore", divide="ignore"):
            d[yoy_col] = np.where(ok, cur / base - 1.0, np.nan)

    # ---- 路径：位移路程比 / 回归 R²（单季，5 期） ----
    panels: dict[str, np.ndarray] = {}
    for tag, col in (("np", "NP_SQ"), ("rev", "REV_SQ")):
        panels[f"gp_disp_{tag}"] = _windowed(d, col, DISP_W, _f_disp)
        panels[f"gp_r2_{tag}"] = _windowed(d, col, DISP_W, _f_r2)

    # ---- 路径：上涨次数占比（TTM，20 期） ----
    for tag, col in (("np", "NP_TTM"), ("rev", "REV_TTM")):
        panels[f"gp_up_{tag}"] = _windowed(d, col, UP_W, _f_up)

    # ---- 动能：TTM 同比增速环比加速度 ----
    for tag, col in (("np", "NP_TTM"), ("rev", "REV_TTM")):
        g = d.groupby("code", sort=False)
        base = g[col].shift(4)
        span4 = d["_qord"] - g["_qord"].shift(4)
        cur = d[col]
        ok = (span4 == 4) & (base > 0) & cur.notna() & base.notna()
        with np.errstate(invalid="ignore", divide="ignore"):
            yoy = pd.Series(np.where(ok, cur / base - 1.0, np.nan), index=d.index)
        prev = yoy.groupby(d["code"], sort=False).shift(1)
        span1 = d["_qord"] - g["_qord"].shift(1)
        panels[f"gk_accel_{tag}"] = np.where(
            (span1 == 1) & yoy.notna() & prev.notna(), yoy - prev, np.nan)

    # ---- 动能：单季同比增速 8 期时序分位点 / 回归斜率 ----
    for tag, col in (("np", "NP_SQ_YOY"), ("rev", "REV_SQ_YOY")):
        panels[f"gk_pct_{tag}"] = _windowed(d, col, MOM_W, _f_pct)
        panels[f"gk_slope_{tag}"] = _windowed(d, col, MOM_W, _f_slope)

    # ---- PIT 展开 ----
    out: dict[str, pd.DataFrame] = {}
    for name in NAMES:
        long = d[["code", "ann_date", "report_period"]].copy()
        long[name] = panels[name]
        out[name] = pit(long, cal_idx, codes, name).astype(np.float32)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--only", nargs="+", default=None, help="只构建指定因子")
    args = ap.parse_args()

    from data.panels import load_close_adj

    lib_root = Path(str(Config.get()["factor_library"]["root"]))
    ds_dir = lib_root / DATASET

    close_adj, _ = load_close_adj(with_raw=True)
    income = pd.read_parquet(
        Path(str(Config.cache()["root"])) / "income.parquet",
        columns=["code", "ann_date", "report_period", "statement_type",
                 "NET_PRO_INCL_MIN_INT_INC", "OPERA_REV"])
    gc.collect()

    t0 = time.time()
    panels = build_panels(income, close_adj.index, close_adj.columns)
    del income
    gc.collect()
    log.info("面板计算完成 %.0fs（%d 个）", time.time() - t0, len(panels))

    common.write_family_panels(
        ds_dir, panels,
        family="gpath", set_name="gpath", labels=LABELS,
        close_adj=close_adj, clip=common.CLIP["PCT"],
        resume=args.resume,
        only=(args.only[0] if args.only and len(args.only) == 1 else None),
    )
    log.info("成长形状因子族完成 %.0fs", time.time() - t0)


if __name__ == "__main__":
    main()
