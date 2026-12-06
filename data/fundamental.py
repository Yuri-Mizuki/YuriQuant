"""财报长表的 TTM / 单季拆解与全A基本面因子面板（2026-09-11 收敛）。

2026-11-29 自 scripts/common 晋升库层：原 ``scripts.common.fundamental_common``
与 ``scripts.builders.build_alla_fundamental_factors`` 的共享件在这里合流，
入口脚本只保留 CLI 编排（库层不得反向 import ``scripts``）。

此前 ``add_ttm_yoy`` / ``add_single_quarter`` 在 HS300 builder
（``scripts/factors/build_fundamental_factors.py``）与全A builder
（``scripts/builders/build_alla_fundamental_factors.py``）各持一份拷贝，
同名同职、实现漂移风险高。等价性探针（合成 2 码 × 8 季报长表，含缺失值）
证实两版**逐位一致**（max|Δ|=0）后收敛到本模块，真源取 factors 版
（含缺字段告警与完整 docstring）。

口径：
- 利润表/现金流为**年初至今累计值**：TTM = 本期 + 上年年报 - 上年同期；
- 单季 = 当年内本期累计 - 上季累计；Q1 单季 = 累计本身（上年 Q4 不扣减）；
- 同一 (code, report_period) 多报表类型保留 ann_date 最新一行。
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from config.log import setup_logging

log = setup_logging("fundamental_common")


def select_consolidated_cumulative(df: pd.DataFrame) -> pd.DataFrame:
    """从含多报表类型的财报长表中筛选**合并累计**主序列（防口径混杂与 st=4 前视）。

    AmazingData 财报表 ``statement_type`` 含义：
    ``1`` = 合并本期累计、``5`` = 合并更正前、``6`` = 母公司累计、
    ``2/7`` = 单季、``3/4/8/9`` = 次年同期披露的上年调整数（带 1 年后公告日）。
    若不过滤直接按 ``(code, report_period)`` 取最新 ``ann_date``：
    ① 会在 TTM/单季减法里混入母公司与单季行；② ``st=4`` 会把上年原始值覆盖为
    次年重述值（隐性前视）。

    规则：
    - 无 ``statement_type`` 列时原样返回（兼容 mock / 合成测试表）；
    - 对存在任意 ``st in {'1','5'}`` 的公司只保留合并累计 ``{'1','5'}``；
      极少数从不披露合并报表的公司回退到 ``st == '6'``（绝不跨口径相减）。
    """
    if "statement_type" not in df.columns or df.empty:
        return df
    st = (df["statement_type"].astype(str).str.strip()
          .str.replace(r"\.0$", "", regex=True))
    is_cons = st.isin({"1", "5"})
    has_cons_codes = set(df.loc[is_cons, "code"].unique())
    keep = is_cons | (~df["code"].isin(has_cons_codes) & (st == "6"))
    if not keep.any():
        return df
    return df.loc[keep].copy()


def _dedup_period_rows(d: pd.DataFrame) -> pd.DataFrame:
    """同一 (code, report_period) 去重：优先合并正式(1) > 更正前(5) > 母公司(6)，再按 ann_date 最新。"""
    if "statement_type" in d.columns:
        st = (d["statement_type"].astype(str).str.strip()
              .str.replace(r"\.0$", "", regex=True))
        d = d.assign(_st_rank=st.map({"1": 3, "5": 2, "6": 1}).fillna(0).astype(int))
        d = d.sort_values(["code", "report_period", "_st_rank", "ann_date"])
        d = d.drop_duplicates(subset=["code", "report_period"], keep="last")
        return d.drop(columns=["_st_rank"])
    d = d.sort_values(["code", "report_period", "ann_date"])
    return d.drop_duplicates(subset=["code", "report_period"], keep="last")


def add_ttm_yoy(df: pd.DataFrame, field: str, ttm_col: str, yoy_col: str | None) -> pd.DataFrame:
    """给财报长表加 TTM 列（和可选同比列）。

    A 股利润表/现金流为年初至今累计值：
        TTM(x) = x(本期) + x(上年年报) - x(上年同期)
        YoY(x) = x(本期) / x(上年同期) - 1
    report_period 为季度末 Timestamp（3/6/9/12 月）。
    字段不存在时（如 mock 财务表只有单字段）原样返回并告警。
    """
    if field not in df.columns:
        log.warning("字段 %s 不在财报表中，跳过 TTM（可用: %s...）",
                    field, list(df.columns)[:6])
        return df
    src = select_consolidated_cumulative(df)
    cols = ["code", "ann_date", "report_period", field] + (
        ["statement_type"] if "statement_type" in src.columns else [])
    d = src[cols].copy()
    d = d.dropna(subset=["report_period", field])
    d["year"] = d["report_period"].dt.year
    d["quarter"] = d["report_period"].dt.quarter
    d["_key"] = d["code"].astype(str) + "_" + d["year"].astype(str) + "_" + d["quarter"].astype(str)
    d["_prev_annual_key"] = d["code"].astype(str) + "_" + (d["year"] - 1).astype(str) + "_4"
    d["_prev_yoy_key"] = d["code"].astype(str) + "_" + (d["year"] - 1).astype(str) + "_" + d["quarter"].astype(str)

    # 同一 (code, period) 优先合并正式(1)，再取 ann_date 最新（已排除 st=4 次年重述）
    d = _dedup_period_rows(d)
    val_map = dict(zip(d["_key"], d[field]))

    def _lookup(key):
        v = val_map.get(key)
        return np.nan if v is None else float(v)

    d["_prev_annual"] = d["_prev_annual_key"].map(lambda k: _lookup(k))
    d["_prev_yoy"] = d["_prev_yoy_key"].map(lambda k: _lookup(k))
    d[ttm_col] = d[field] + d["_prev_annual"] - d["_prev_yoy"]
    if yoy_col:
        d[yoy_col] = d[field] / d["_prev_yoy"].replace(0.0, np.nan) - 1.0
    out = df.copy()
    merge_keys = ["code", "ann_date", "report_period"] + (
        ["statement_type"] if "statement_type" in out.columns and "statement_type" in d.columns else [])
    keep = merge_keys + [ttm_col] + ([yoy_col] if yoy_col else [])
    extra = d[keep]
    # 同一 (code, ann_date) 可能对应多个报告期/报表类型，必须按完整键 merge
    return out.merge(extra, on=merge_keys, how="left")


def add_single_quarter(df: pd.DataFrame, field: str, sq_col: str) -> pd.DataFrame:
    """利润表累计值 → 单季值（Q1=累计；Q2=半年报-一季报；Q3=三季报-半年报；Q4=年报-三季报）。

    report_period 为季度末 Timestamp（3/6/9/12 月）。单季值 = 本期累计 - 上季度累计
    （Q1 无上季累计，单季=累计本身）。字段缺失时原样返回。
    """
    if field not in df.columns:
        log.warning("字段 %s 不在财报表中，跳过单季拆解", field)
        return df
    src = select_consolidated_cumulative(df)
    cols = ["code", "ann_date", "report_period", field] + (
        ["statement_type"] if "statement_type" in src.columns else [])
    d = src[cols].copy()
    d = d.dropna(subset=["report_period", field])
    d["year"] = d["report_period"].dt.year
    d["quarter"] = d["report_period"].dt.quarter
    d = _dedup_period_rows(d)
    d["_key"] = d["code"].astype(str) + "_" + d["year"].astype(str) + "_" + d["quarter"].astype(str)
    # 上季度 key（Q1 的上季为上年 Q4）—— 在去重后的 d 上重算，避免索引错位
    prev_q = (d["quarter"] - 2) % 4 + 1          # 1->4, 2->1, 3->2, 4->3
    prev_y = d["year"] - (d["quarter"] == 1).astype(int)
    d["_prev_key"] = d["code"].astype(str) + "_" + prev_y.astype(str) + "_" + prev_q.astype(str)
    val_map = dict(zip(d["_key"], d[field]))
    d["_prev_cum"] = d["_prev_key"].map(lambda k: val_map.get(k, np.nan))
    # 单季 = 本期累计 - 上季度累计；Q1 的上季度是上年 Q4，减去后得到"本年 Q1 单季"
    # 但 Q1 累计本就是单季，故上季累计为 0。用 _prev_cum 判断：Q1 时上年 Q4 累计不应扣减
    # （否则 Q1=年报累计-上年Q4累计 是错误口径）。修正：仅当年内扣减。
    d["sq"] = d[field]
    same_year = (d["year"] == prev_y)
    # 当年 Q2+ 才扣上季累计；Q1 单季 = 累计本身（_prev_cum 是上年 Q4，不扣）
    d["sq"] = d["sq"].where(~same_year | (d["quarter"] == 1), d[field] - d["_prev_cum"])
    out = df.copy()
    merge_keys = ["code", "ann_date", "report_period"] + (
        ["statement_type"] if "statement_type" in out.columns and "statement_type" in d.columns else [])
    keep = merge_keys + ["sq"]
    out = out.merge(d[keep].rename(columns={"sq": sq_col}),
                    on=merge_keys, how="left")
    return out


# ---------------------------------------------------------------------------
# 全A 基本面因子面板（B族）：2026-11-29 自
# ``scripts/builders/build_alla_fundamental_factors.py`` 下沉（入口只留 CLI）
# ---------------------------------------------------------------------------
DATASET = "all_a_2018_2026"

# ---- 财务长表字段（all_a 全表已回补，一次性拉取脚本已删 2026-11-20）----
_INCOME_FIELDS = {
    "OPERA_REV": "营业收入",
    "LESS_OPERA_COST": "营业成本",
    "NET_PRO_INCL_MIN_INT_INC": "净利润(含少数)",
}
_BALANCE_FIELDS = {
    "TOTAL_ASSETS": "总资产",
    "TOT_SHARE_EQUITY_EXCL_MIN_INT": "股东权益(不含少数)",
    "TOT_SHARE": "期末总股本(股)",
}
_CFO_FIELD = "NET_CASH_FLOWS_OPERA_ACT"
_FREE_CF_FIELD = "FREE_CASH_FLOW"
_NET_CF_FIELD = "NET_INCR_CASH_AND_CASH_EQU"

#: 无量纲比率因子的统一裁剪界（压 ep_ttm / pcf / peg 这类比值的长尾）
CLIP_RATIO = 1e4
#: 水平量因子的裁剪界：单位是**万元**，不是比率。
#: 2026-11-05 查明：全族一刀切 `clip(-1e4, 1e4)` 把流通市值整列钉在上限 10000，
#: 面板退化成常数 ⇒ 中性化残差恒 0 ⇒ zscore 把 float32 尾数放大成 sd=1 的假面板
#: （见 reports/structural_fake_panels/）。实测修复后中位 4.9e5 万元（≈48.8 亿）、
#: 最大 3.1e8 万元（≈3.1 万亿）。
#: 水平量只需守物理边界：市值不可能为负；上界 1e9 万元（=1e13 元）> 全 A 合计。
CLIP_LEVEL = (0.0, 1e9)
LEVEL_FACTORS = frozenset({"float_mktcap"})


# ---------------------------------------------------------------------------
# TTM / 同比 / 单季（长表维度，逻辑与 build_fundamental_factors 一致）
# ---------------------------------------------------------------------------
def sq_growth_long(df, sq_col, yoy_col, qoq_col):
    src = select_consolidated_cumulative(df)
    cols = ["code", "ann_date", "report_period", sq_col] + (
        ["statement_type"] if "statement_type" in src.columns else [])
    d = src[cols].copy()
    d = d.dropna(subset=["report_period", sq_col])
    d["year"] = d["report_period"].dt.year
    d["quarter"] = d["report_period"].dt.quarter
    d["_key"] = (d["code"].astype(str) + "_" + d["year"].astype(str)
                 + "_" + d["quarter"].astype(str))
    d["_yoy_key"] = (d["code"].astype(str) + "_" + (d["year"] - 1).astype(str)
                     + "_" + d["quarter"].astype(str))
    prev_q = (d["quarter"] - 2) % 4 + 1
    prev_y = d["year"] - (d["quarter"] == 1).astype(int)
    d["_qoq_key"] = (d["code"].astype(str) + "_" + prev_y.astype(str)
                     + "_" + prev_q.astype(str))
    d = _dedup_period_rows(d)
    val_map = dict(zip(d["_key"], d[sq_col]))
    base_yoy = d["_yoy_key"].map(lambda k: val_map.get(k, np.nan))
    base_qoq = d["_qoq_key"].map(lambda k: val_map.get(k, np.nan))
    d[yoy_col] = d[sq_col] / base_yoy.replace(0.0, np.nan) - 1.0
    d[qoq_col] = d[sq_col] / base_qoq.replace(0.0, np.nan) - 1.0
    merge_keys = ["code", "ann_date", "report_period"] + (
        ["statement_type"] if "statement_type" in df.columns and "statement_type" in d.columns else [])
    return df.merge(d[merge_keys + [yoy_col, qoq_col]],
                    on=merge_keys, how="left")


def load_panels(consolidated_only: bool = True):
    """加载全A复权价/未复权价 + 财务四表 + 股本结构。返回 tuple。

    ``consolidated_only=True``（默认）：在加载入口过滤为合并累计主序列
    （``st in {'1','5'}``，纯母公司回退 ``'6'``），防止多报表类型回补后
    ``build_alla_{fundamental,constructed,p5,style,pledge}_factors`` 混入
    单季(2/7)、母公司(6)或次年重述(4)行。
    """
    from config import Config
    from data.panels import load_close_adj

    cache_root = Path(str(Config.cache()["root"]))
    close_adj, close_raw = load_close_adj(with_raw=True)
    income = pd.read_parquet(cache_root / "income.parquet")
    balance = pd.read_parquet(cache_root / "balance_sheet.parquet")
    cashflow = pd.read_parquet(cache_root / "cash_flow.parquet")
    if consolidated_only:
        income = select_consolidated_cumulative(income)
        balance = select_consolidated_cumulative(balance)
        cashflow = select_consolidated_cumulative(cashflow)
    equity = pd.read_parquet(cache_root / "equity_structure.parquet")
    dividend = pd.read_parquet(cache_root / "dividend.parquet")
    return close_adj, close_raw, income, balance, cashflow, equity, dividend


def _equity_float_pit(equity, cal_idx, codes) -> pd.DataFrame:
    """流通股本按 change_date 前向填充到交易日（零碎片 numpy searchsorted）。"""
    if equity is None or equity.empty or "float_share" not in equity.columns or len(cal_idx) == 0:
        return pd.DataFrame(np.nan, index=cal_idx, columns=codes)
    d = equity[["code", "change_date", "float_share"]].copy()
    d["code"] = d["code"].astype(str)
    code_set = set(codes.astype(str))
    d = d[d["code"].isin(code_set)]
    d["change_date"] = pd.to_datetime(d["change_date"], errors="coerce")
    d["float_share"] = pd.to_numeric(d["float_share"], errors="coerce")
    d = d.dropna(subset=["change_date", "float_share"])
    if d.empty:
        return pd.DataFrame(np.nan, index=cal_idx, columns=codes)

    d = d.sort_values(["code", "change_date"]).drop_duplicates(
        subset=["code", "change_date"], keep="last"
    )
    codes_arr = d["code"].to_numpy()
    dt_ns = d["change_date"].to_numpy(dtype="datetime64[ns]").view("int64")
    vals = d["float_share"].to_numpy(dtype=np.float64)
    cal_ns = pd.DatetimeIndex(cal_idx).to_numpy(dtype="datetime64[ns]").view("int64")

    col_map = {str(c): i for i, c in enumerate(codes)}
    mat = np.full((len(cal_idx), len(codes)), np.nan, dtype=np.float64)
    n_rows = len(codes_arr)
    change = np.empty(n_rows, dtype=bool)
    change[0] = True
    if n_rows > 1:
        change[1:] = codes_arr[1:] != codes_arr[:-1]
    starts = np.flatnonzero(change)
    ends = np.append(starts[1:], n_rows)
    for lo, hi in zip(starts, ends):
        j = col_map.get(codes_arr[lo])
        if j is None:
            continue
        pos = np.searchsorted(dt_ns[lo:hi], cal_ns, side="right") - 1
        valid = pos >= 0
        if valid.any():
            mat[valid, j] = vals[lo:hi][pos[valid]]

    out = pd.DataFrame(mat, index=cal_idx, columns=codes)
    from data.in_market import in_market_mask

    m = in_market_mask(cal_idx, out.columns)
    return out if m is None else out.where(m)


def build_fundamental_panels(close_raw, cal_idx, codes, income, balance, cashflow,
                             equity, dividend) -> dict[str, pd.DataFrame]:
    """返回 {因子名: date×code 原始面板}（B族财务报表基本面）。"""
    from data.financials import build_pit_panel

    def _pit(report_df, field):
        if field not in report_df.columns:
            return pd.DataFrame(np.nan, index=cal_idx, columns=codes)
        return build_pit_panel(report_df, cal_idx, field).reindex(
            index=cal_idx, columns=codes)

    # ---- 长表先过滤到合并累计口径，再加 TTM / 同比 / 单季列 ----
    inc = select_consolidated_cumulative(income)
    inc = add_ttm_yoy(inc, "OPERA_REV", "OPERA_REV_TTM", "REV_YOY")
    inc = add_ttm_yoy(inc, "LESS_OPERA_COST", "LESS_OPERA_COST_TTM", None)
    inc = add_ttm_yoy(inc, "NET_PRO_INCL_MIN_INT_INC", "NET_PRO_TTM", "NP_YOY")
    inc["GROSS_PROFIT_TTM"] = (inc["OPERA_REV_TTM"] - inc["LESS_OPERA_COST_TTM"])
    inc = add_ttm_yoy(inc, "NET_PRO_AFTER_DED_NR_GL", "NP_DED_TTM", "NP_DED_TTM_YOY")
    inc = add_ttm_yoy(inc, "LESS_FIN_EXP", "LESS_FIN_EXP_TTM", None)
    inc = add_single_quarter(inc, "NET_PRO_INCL_MIN_INT_INC", "NP_SQ")
    inc = add_single_quarter(inc, "OPERA_REV", "REV_SQ")
    inc = add_single_quarter(inc, "OPERA_PROFIT", "OPPROF_SQ")
    inc = add_ttm_yoy(inc, "EBIT", "EBIT_TTM", None)

    bal = select_consolidated_cumulative(balance)
    cf = select_consolidated_cumulative(cashflow)
    cf = add_ttm_yoy(cf, _CFO_FIELD, "CFO_TTM", "CFO_YOY")
    cf = add_ttm_yoy(cf, _FREE_CF_FIELD, "FREE_CF_TTM", None)
    cf = add_ttm_yoy(cf, _NET_CF_FIELD, "NET_CF_TTM", None)

    # 单季同比/环比（在长表内按 key 对齐）
    inc = sq_growth_long(inc, "NP_SQ", "NP_SQ_YOY", "NP_SQ_QOQ")
    inc = sq_growth_long(inc, "REV_SQ", "REV_SQ_YOY", "REV_SQ_QOQ")
    inc = sq_growth_long(inc, "OPPROF_SQ", "OPPROF_SQ_YOY", "OPPROF_SQ_QOQ")

    # ---- PIT 展开基础字段 ----
    pit = {}
    for f in ("OPERA_REV_TTM", "NET_PRO_TTM", "GROSS_PROFIT_TTM", "REV_YOY", "NP_YOY",
              "LESS_OPERA_COST_TTM", "NP_SQ_YOY", "NP_SQ_QOQ", "REV_SQ_YOY", "REV_SQ_QOQ",
              "OPPROF_SQ_YOY", "OPPROF_SQ_QOQ", "NP_DED_TTM_YOY", "EBIT_TTM",
              "LESS_FIN_EXP_TTM"):
        if f in inc.columns:
            pit[f] = _pit(inc, f)
    for f in ("TOTAL_ASSETS", "TOT_SHARE_EQUITY_EXCL_MIN_INT", "TOT_SHARE",
              "INV", "ACC_RECEIVABLE", "NOTES_RECEIVABLE", "ST_BORROWING",
              "LT_LOAN", "BONDS_PAYABLE", "NONCUR_LIAB_DUE_WITHIN_1Y"):
        if f in bal.columns:
            pit[f] = _pit(bal, f)
    for f in ("CFO_TTM", "CFO_YOY", "FREE_CF_TTM", "NET_CF_TTM", _CFO_FIELD):
        if f in cf.columns:
            pit[f] = _pit(cf, f)

    # 税率（ROIC 用）
    tax_panel = None
    if "INCOME_TAX" in inc.columns and "TOTAL_PROFIT" in inc.columns:
        tax_panel = (_pit(inc, "INCOME_TAX") / _pit(inc, "TOTAL_PROFIT").replace(0.0, np.nan)
                     ).clip(0.0, 0.6).fillna(0.25)

    close = close_raw.astype(float)
    cap = pit["TOT_SHARE"].astype(float) * close      # 市值（元）
    ln_cap = np.log(cap.clip(lower=1.0))

    equil = pit["TOT_SHARE_EQUITY_EXCL_MIN_INT"]
    assets = pit["TOTAL_ASSETS"]
    rev_ttm = pit["OPERA_REV_TTM"]
    np_ttm = pit["NET_PRO_TTM"]
    debt = (pit["ST_BORROWING"].fillna(0.0) + pit["LT_LOAN"].fillna(0.0)
            + pit["BONDS_PAYABLE"].fillna(0.0) + pit["NONCUR_LIAB_DUE_WITHIN_1Y"].fillna(0.0))
    invest_cap = equil + debt
    recv = pit["ACC_RECEIVABLE"].fillna(0.0) + pit["NOTES_RECEIVABLE"].fillna(0.0)

    float_share = _equity_float_pit(equity, cal_idx, codes)
    float_mktcap = float_share.astype(float) * close
    float_ratio = float_share / pit["TOT_SHARE"].replace(0.0, np.nan)

    def _safe(x, denom):
        return (x / denom.replace(0.0, np.nan))

    panels: dict[str, pd.DataFrame] = {
        "ln_mktcap": ln_cap,
        "float_mktcap": float_mktcap,
        "float_ratio": float_ratio,
        "ep_ttm": _safe(np_ttm, cap),
        "bp": _safe(equil, cap),
        "sp_ttm": _safe(rev_ttm, cap),
        "pcf_ttm": _safe(cap, pit["CFO_TTM"]),
        "pcf": _safe(cap, pit[_CFO_FIELD]),
        "fcf_yield": _safe(pit["FREE_CF_TTM"], cap),
        "netcf_yield": _safe(pit["NET_CF_TTM"], cap),
        "peg": _safe(_safe(cap, np_ttm), pit["NP_YOY"] * 100.0),
        "roe_ttm": _safe(np_ttm, equil),
        "roa_ttm": _safe(np_ttm, assets),
        "gross_margin": _safe(pit["GROSS_PROFIT_TTM"], rev_ttm),
        "net_margin": _safe(np_ttm, rev_ttm),
        "accruals": _safe(np_ttm - pit["CFO_TTM"], assets),
        "leverage": _safe(assets, equil),
        "asset_turnover_ttm": _safe(rev_ttm, assets),
        "inv_turnover_ttm": _safe(pit["LESS_OPERA_COST_TTM"], pit["INV"]),
        "recv_turnover_ttm": _safe(rev_ttm, recv),
        "fin_exp_ratio_ttm": (_safe(pit["LESS_FIN_EXP_TTM"], rev_ttm)
                              if "LESS_FIN_EXP_TTM" in pit else None),
        "rev_growth_yoy": pit["REV_YOY"],
        "np_growth_yoy": pit["NP_YOY"],
        "np_growth_sq_yoy": pit["NP_SQ_YOY"],
        "np_growth_sq_qoq": pit["NP_SQ_QOQ"],
        "rev_growth_sq_yoy": pit["REV_SQ_YOY"],
        "rev_growth_sq_qoq": pit["REV_SQ_QOQ"],
        "oppro_growth_sq_yoy": pit["OPPROF_SQ_YOY"],
        "oppro_growth_sq_qoq": pit["OPPROF_SQ_QOQ"],
        "np_ded_growth_ttm_yoy": pit["NP_DED_TTM_YOY"],
        "cfo_growth_ttm_yoy": pit["CFO_YOY"],
    }
    if tax_panel is not None and pit.get("EBIT_TTM") is not None:
        panels["roic_ttm"] = _safe(pit["EBIT_TTM"] * (1 - tax_panel), invest_cap)

    # ---- 分红类（dividend 表，PIT 按实施公告日；distinct from A族股东结构）----
    div_p = _dividend_factors(dividend, cal_idx, codes, close, cap, np_ttm)
    panels.update(div_p)

    # 移除空面板 + 统一对齐 + 在市截断（PIT ffill 不越退市/上市边界）
    from data.in_market import in_market_mask

    m = in_market_mask(cal_idx, codes)
    out = {}
    for n, p in panels.items():
        if p is None:
            continue
        q = p.reindex(index=cal_idx, columns=codes)
        out[n] = q if m is None else q.where(m)
    return out


def _dividend_factors(dividend, cal_idx, codes, close, cap, np_ttm):
    """分红类因子：div_yield / div_yield_ttm / div_payout_ratio（PIT 无未来函数）。"""
    out = {"div_yield": pd.DataFrame(np.nan, index=cal_idx, columns=codes),
           "div_yield_ttm": pd.DataFrame(np.nan, index=cal_idx, columns=codes),
           "div_payout_ratio": pd.DataFrame(np.nan, index=cal_idx, columns=codes)}
    if dividend is None or dividend.empty:
        return out
    dd = dividend.copy()
    for c in ("ann_date", "payout_date", "report_period"):
        if c in dd.columns:
            dd[c] = pd.to_datetime(dd[c], errors="coerce")
    if "cash_per_share_pre_tax" in dd.columns:
        dd["cash_per_share_pre_tax"] = pd.to_numeric(dd["cash_per_share_pre_tax"], errors="coerce")
    dd = dd.dropna(subset=["cash_per_share_pre_tax", "ann_date", "code"])

    # 1) div_yield：最近一期已实施每股派息（按 ann_date PIT）/ 收盘价
    from data.financials import build_pit_panel
    cps = build_pit_panel(dd, cal_idx, "cash_per_share_pre_tax").reindex(
        index=cal_idx, columns=codes)
    out["div_yield"] = cps / close.replace(0.0, np.nan)

    # 2) div_yield_ttm：派息日落在过去365天的累计分红 / 市值（向量化区间累加，零碎片）
    if "base_share" in dd.columns:
        base_share = pd.to_numeric(dd["base_share"], errors="coerce").fillna(1.0)
    else:
        base_share = pd.Series(1.0, index=dd.index)
    cal_ns = pd.DatetimeIndex(cal_idx).to_numpy(dtype="datetime64[ns]").view("int64")
    col_map = {str(c): i for i, c in enumerate(codes)}
    cap_cols = set(cap.columns.astype(str))
    day365_ns = np.int64(365 * 86400 * 1_000_000_000)

    paid = dd.dropna(subset=["payout_date"])
    if not paid.empty and len(cal_idx):
        mat_ttm = np.zeros((len(cal_idx), len(codes)), dtype=np.float64)
        p_codes = paid["code"].astype(str).to_numpy()
        p_dates = paid["payout_date"].to_numpy(dtype="datetime64[ns]").view("int64")
        p_amt = (
            paid["cash_per_share_pre_tax"].to_numpy(dtype=np.float64)
            * base_share.reindex(paid.index).fillna(1.0).to_numpy(dtype=np.float64)
        )
        lo_arr = np.searchsorted(cal_ns, p_dates, side="left")
        hi_arr = np.searchsorted(cal_ns, p_dates + day365_ns, side="right")
        for c_str, lo, hi, a in zip(p_codes, lo_arr, hi_arr, p_amt):
            if hi <= lo or c_str not in cap_cols:
                continue
            j = col_map.get(c_str)
            if j is not None:
                mat_ttm[lo:hi, j] += a
        mat_ttm[mat_ttm == 0.0] = np.nan
        out["div_yield_ttm"] = pd.DataFrame(mat_ttm, index=cal_idx, columns=codes)
    out["div_yield_ttm"] = (out["div_yield_ttm"] / cap.replace(0.0, np.nan))

    # 3) div_payout_ratio：每股分红×基准股本 / 对应报告期净利（PIT ann_date，searchsorted 定位）
    if "report_period" in dd.columns and len(cal_idx):
        sub_dd = dd.dropna(subset=["report_period"])
        if not sub_dd.empty:
            np_col_map = {str(c): i for i, c in enumerate(np_ttm.columns)}
            np_mat = np_ttm.to_numpy(dtype=np.float64)
            np_idx_ns = pd.DatetimeIndex(np_ttm.index).to_numpy(dtype="datetime64[ns]").view("int64")
            s_codes = sub_dd["code"].astype(str).to_numpy()
            s_anns = sub_dd["ann_date"].to_numpy(dtype="datetime64[ns]")
            s_ann_ns = s_anns.view("int64")
            s_cps = sub_dd["cash_per_share_pre_tax"].to_numpy(dtype=np.float64)
            s_bs = base_share.reindex(sub_dd.index).fillna(1.0).to_numpy(dtype=np.float64)
            pos_arr = np.searchsorted(np_idx_ns, s_ann_ns, side="right") - 1
            rows = []
            for c_str, ann, pos, cps_v, bsv in zip(s_codes, s_anns, pos_arr, s_cps, s_bs):
                if pos < 0 or c_str not in col_map:
                    continue
                nj = np_col_map.get(c_str)
                if nj is None:
                    continue
                np_val = np_mat[pos, nj]
                if np_val and np_val == np_val:
                    rows.append((ann, c_str, float(cps_v) * float(bsv) / float(np_val)))
            if rows:
                pl = pd.DataFrame(rows, columns=["ann_date", "code", "ratio"])
                out["div_payout_ratio"] = build_pit_panel(pl, cal_idx, "ratio").reindex(
                    index=cal_idx, columns=codes)
    return out
