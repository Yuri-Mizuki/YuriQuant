"""全A「原始科目增量」基本面因子面板（东吴端到端基本面报告迁移，2026-11-28）。

背景：东吴《深度学习系列之六：端到端基本面因子》（2026-11-27）证明，财务科目
面板在「公告时点字段级覆盖业绩预告/快报」后能学到公式之外的增量（其剥离人工
基准后的残差 RankIC 2.67%、每年为正；与人工基准 50/50 合成后 RankIC 6.36%）。
本项目 f50 的财务特征全部由**正式财报**衍生（公式化比率），业绩预告/快报只以
独立同比事件特征（evt/sue 族）入模——快报披露的营收/净利**数值**从未刷进科目
面板。本 builder 在全A尺度构建两族特征（对报告的低成本迁移，不引入神经网络）：

  fe_ 族（快报/预告字段级覆盖，实验①）——**FY 水平口径**：
    数据体检（2026-11-28 探针）发现 income/cash_flow 缓存自 2018 年起合并
    累计行大面积缺失（年报期 st=1 每公告年仅 ~300 行 / ~5000 家），任何依赖
    「上年年报基数」的 TTM 重构都会塌到 ~30% 覆盖。故本族**不重构 TTM**，改用
    年报水平值口径：把 profit_express（归母净利/营业总收入/每股净资产，合并
    口径，**元**）、profit_notice（归母净利区间中值，**万元**→元）与利润表
    st=1/5 的年报行，按 (code, ann_date) 合并成「最新可见 FY 值」长表，
    build_pit_panel 前向填充——预告（1 月）→ 快报（2-3 月）→ 正式年报（4 月）
    依次覆盖，即报告的字段级覆盖语义在年报口径上的落地。
    fe_ep_fresh / fe_sp_fresh：覆盖后 FY 值 ÷ 市值（前瞻 EP / SP）；
    fe_roe_fresh：覆盖后 FY 归母净利 ÷ 最新可见权益（st=1/5 快照 PIT）；
    fe_np_margin_fresh：快报行内 净利/营收（同一披露行内取比，不跨口径）；
    fe_np_growth_fresh / fe_rev_growth_fresh：
        预告 p_change 中值、快报 yoy 字段（均为**百分比**，已对账 94% 落真
        同比 ±2pp 内）与正式年报同比的合并覆盖列；
    fe_refresh_np / fe_refresh_rev：
        新披露 FY 值相对此前可见 FY 值的偏离（修正/意外幅度）；
    fe_notice_width：预告净利区间宽度（不确定性）；
    fe_fresh_age：距最近一次快报/预告公告的天数（时效衰减，120 日封顶）。
  cf_ 族（现金流量表明细，实验②）——**行内比率口径**：
    报告置零实验显示截面尺度组模型对现金流量表科目的依赖仅次于利润组，而
    本项目现金流白名单只有经营净额一项。跨表比率（收现/营收等）同样死于
    income 缺行，故改取**同一 statement 行内**的比率（合并/母公司、累计/单季
    自洽，不滤 statement_type）：cf_recv_pay / cf_op_in_out / cf_emp_recv /
    cf_tax_recv / cf_capex_opin / cf_inv_opin / cf_fin_opin / cf_net_op_in /
    cf_net_inv_in / cf_net_fin_in。

口径（数据体检结论，2026-11-28 探针）：
- income/cash_flow/balance_sheet 的 statement_type 语义（跨年份稳定）：
  1/5 = 合并·年初至今累计（与快报逐位对账中位 1.000）、2 = 合并单季、
  6 = 母公司累计、7 = 母公司单季；2018-2020 缓存里 st=1 只覆盖 ~20% 公司、
  年报期每公告年仅 ~300 行 —— 存量 B 族 builder 未滤 st，其 TTM/比率混有
  母公司与单季行，本族有意避开该口径；
- profit_notice 的 net_profit_max/min 单位为**万元**（×1e4 后与正式财报归母
  比值中位 1.035、0.7–1.4 倍占比 96%）；快报 yoy 字段为**百分比**；
- 市值 = TOT_SHARE × 未复权收盘（TOT_SHARE 在母公司行与合并行一致，99% 落
  ±2%，故股本取任意行最大）；权益只取 st=1/5（合并口径必需）；
- PIT：``build_pit_panel``（ann_date 前向填充；同 (code, ann_date) 保留字段
  最大值）；
- 已知小泄漏：正式年报同比的基数取构建时点最新版本（可能含后续重述），报告
  自证调整后财报几乎无影响，接受并在此披露；
- 长表只保留 report_period ≥ 2014-06-30（面板 2016-07 起 + 一年回看余量）。

用法::

    python -m scripts.builders.build_alla_fundfresh_factors            # 单机
    python -m scripts.builders.build_alla_fundfresh_factors --resume   # 断点续跑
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

from scripts.common.cli_common import setup_logging  # noqa: E402

log = setup_logging("build_alla_fundfresh")

DATASET = "all_a_2018_2026"
#: 合并报表本期 / 调整后合并（与 profit_express 逐位对账的口径）
CONSOLIDATED_ST = frozenset({"1", "5"})
#: 长表最早报告期
MIN_REPORT_PERIOD = pd.Timestamp("2014-06-30")
#: 刷新时效衰减封顶（自然日）
FRESH_AGE_CAP_DAYS = 120.0

# 各特征 clip（构造后、入库前手工裁剪；write_family_panels 传 clip=None）
CLIP_RATIO = 1e4       # 比率族（与 B 族 CLIP_RATIO 同界）
CLIP_GROWTH = 5.0      # 同比族（±500% 之外视为数据噪声）
CLIP_REFRESH = 5.0     # 覆盖修正幅度
CLIP_WIDTH = 10.0      # 预告区间宽度（|max-min|/|max|）


def _consolidated(df: pd.DataFrame) -> pd.DataFrame:
    """只留合并报表行（st ∈ {1,5}）；statement_type 可能是字符串或整数。"""
    st = df["statement_type"].astype(str)
    return df[st.isin(CONSOLIDATED_ST)].copy()


def _prep_long(df: pd.DataFrame, fields: list[str]) -> pd.DataFrame:
    """公告长表规范化：日期解析 + 报告期过滤 + 关键列数值化。"""
    from data.financials import to_datetime_col

    out = df[["code", "ann_date", "report_period", *fields]].copy()
    out["ann_date"] = to_datetime_col(out["ann_date"])
    out["report_period"] = pd.to_datetime(out["report_period"], errors="coerce")
    out = out.dropna(subset=["code", "ann_date", "report_period"])
    out = out[out["report_period"] >= MIN_REPORT_PERIOD]
    for f in fields:
        out[f] = pd.to_numeric(out[f], errors="coerce")
    return out


def _pit(df: pd.DataFrame, cal_idx: pd.DatetimeIndex, codes: pd.Index,
         field: str) -> pd.DataFrame:
    """字段 PIT 展开（build_pit_panel 内建：同 (code, ann_date) 保留字段最大值）。"""
    from data.financials import build_pit_panel

    return build_pit_panel(df, cal_idx, field).reindex(index=cal_idx,
                                                       columns=codes)


def _safe_div(x, y):
    return x / y.replace(0.0, np.nan)


def _load_events(cache_root: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """读业绩快报/预告缓存；缺文件时返回空表（特征自然退化为 NaN）。"""
    exp_p = cache_root / "profit_express.parquet"
    noti_p = cache_root / "profit_notice.parquet"
    exp = (pd.read_parquet(exp_p) if exp_p.exists()
           else pd.DataFrame(columns=["code", "ann_date", "report_period"]))
    noti = (pd.read_parquet(noti_p) if noti_p.exists()
            else pd.DataFrame(columns=["code", "ann_date", "report_period"]))
    return exp, noti


# ---------------------------------------------------------------------------
# fe_ 族：FY 水平口径（快报/预告/正式年报三类源按 ann_date 覆盖）
# ---------------------------------------------------------------------------
def build_fundfresh_panels(close_raw, cal_idx, codes, income, balance,
                           express, notice) -> dict[str, pd.DataFrame]:
    """fe_ 族：FY 水平口径的字段级覆盖。返回 {因子名: date×code 面板}。"""
    NP = "NET_PRO_EXCL_MIN_INT_INC"     # 归母净利（快报/预告/正式同口径）
    REV = "TOT_OPERA_REV"               # 营业总收入（快报/正式同口径）

    # ---- 利润表：只取合并口径年报行（FY 值无需基数）----
    inc = _prep_long(_consolidated(income), [NP, REV])
    inc = inc[inc["report_period"].dt.month == 12].dropna(subset=[NP, REV])
    inc_fy = inc[["code", "ann_date", "report_period", NP, REV]].copy()
    inc_fy["_src"] = 2
    # 正式年报同比：本年 FY 值 / 上年 FY 值 − 1（基数用构建时点最新版，见 docstring；
    # key 用报告期年份，公告年与报告年常差一年）
    rp_year = pd.to_datetime(inc["report_period"]).dt.year
    np_map_rp = dict(zip(inc["code"].astype(str) + "_" + rp_year.astype(str),
                         inc[NP]))
    rev_map_rp = dict(zip(inc["code"].astype(str) + "_" + rp_year.astype(str),
                          inc[REV]))
    rp_year_fy = inc_fy["report_period"].dt.year
    inc_fy["NP_FY_GROWTH"] = inc_fy[NP] / pd.Series(
        [np_map_rp.get(k, np.nan) for k in
        (inc_fy["code"].astype(str) + "_"
         + (rp_year_fy - 1).astype(str))],
        index=inc_fy.index) - 1.0
    inc_fy["REV_FY_GROWTH"] = inc_fy[REV] / pd.Series(
        [rev_map_rp.get(k, np.nan) for k in
        (inc_fy["code"].astype(str) + "_"
         + (rp_year_fy - 1).astype(str))],
        index=inc_fy.index) - 1.0

    # ---- 快报行：FY 行做水平覆盖；全部行做行内净利率与披露同比 ----
    exp_fields = [f for f in (NP, REV, "NET_ASSET_PS", "yoy_gr_net_profit_parent",
                              "yoy_gr_gross_rev") if f in express.columns]
    exp = _prep_long(express, exp_fields)
    exp_fy = exp[exp["report_period"].dt.month == 12].dropna(subset=[NP]).copy()
    exp_fy["_src"] = 1
    exp_all = exp.dropna(subset=[NP, REV]).copy()
    exp_all["NP_MARGIN_EXP"] = _safe_div(exp_all[NP], exp_all[REV])

    # ---- 预告行：归母净利区间中值（万元→元）+ 同比中值 + 区间宽度 ----
    notice_full = pd.DataFrame()
    if {"net_profit_max", "net_profit_min"} <= set(notice.columns):
        nn = _prep_long(notice, ["net_profit_max", "net_profit_min",
                                 "p_change_max", "p_change_min"])
        nn["NP_NOTICE"] = ((nn["net_profit_max"].fillna(nn["net_profit_min"])
                            + nn["net_profit_min"].fillna(nn["net_profit_max"]))
                           / 2.0) * 1e4
        nn["NP_NOTICE_GROWTH"] = ((nn["p_change_max"].fillna(nn["p_change_min"])
                                   + nn["p_change_min"].fillna(nn["p_change_max"]))
                                  / 2.0) / 100.0
        nn["NP_NOTICE_WIDTH"] = (
            (nn["net_profit_max"] - nn["net_profit_min"]).abs()
            / nn[["net_profit_max", "net_profit_min"]].abs().max(axis=1)
            .replace(0.0, np.nan))
        notice_full = nn.dropna(subset=["NP_NOTICE"])
    notice_fy = pd.DataFrame(columns=["code", "ann_date", NP])
    if len(notice_full):
        nf = notice_full[notice_full["report_period"].dt.month == 12]
        notice_fy = nf[["code", "ann_date"]].assign(**{NP: nf["NP_NOTICE"]})
        notice_fy["_src"] = 0

    # ---- FY 水平长表：预告(0) < 快报(1) < 正式(2)，同日保留最权威 ----
    np_fy = pd.concat([
        notice_fy[["code", "ann_date", "_src", NP]] if len(notice_fy) else
        pd.DataFrame(columns=["code", "ann_date", "_src", NP]),
        exp_fy[["code", "ann_date", "_src", NP]] if len(exp_fy) else
        pd.DataFrame(columns=["code", "ann_date", "_src", NP]),
        inc_fy[["code", "ann_date", "_src", NP]],
    ], ignore_index=True)
    np_fy = (np_fy.sort_values(["code", "ann_date", "_src"])
             .drop_duplicates(subset=["code", "ann_date"], keep="last"))
    rev_fy = pd.concat([
        exp_fy[["code", "ann_date", "_src", REV]] if len(exp_fy) else
        pd.DataFrame(columns=["code", "ann_date", "_src", REV]),
        inc_fy[["code", "ann_date", "_src", REV]],
    ], ignore_index=True)
    rev_fy = (rev_fy.sort_values(["code", "ann_date", "_src"])
              .drop_duplicates(subset=["code", "ann_date"], keep="last"))

    np_fresh = _pit(np_fy, cal_idx, codes, NP)
    rev_fresh = _pit(rev_fy, cal_idx, codes, REV)

    # ---- 覆盖修正幅度：新披露 FY 值 vs 此前可见值（同 code 按 ann 排序 shift）----
    def _refresh(long_df, col):
        d = long_df.sort_values(["code", "ann_date"]).copy()
        prev = d.groupby("code")[col].shift(1)
        d["_refresh"] = _safe_div(d[col] - prev, prev.abs())
        return _pit(d.dropna(subset=["_refresh"]), cal_idx, codes, "_refresh")

    refresh_np = _refresh(np_fy, NP)
    refresh_rev = _refresh(rev_fy, REV)

    # ---- 同比覆盖列：预告 p_change / 快报 yoy 字段 / 正式年报同比 ----
    g_parts = []
    if len(notice_full):
        g_parts.append(notice_full[["code", "ann_date", "NP_NOTICE_GROWTH"]]
                       .rename(columns={"NP_NOTICE_GROWTH": "_g"}).assign(_src=0))
    if "yoy_gr_net_profit_parent" in exp.columns:
        ge = exp.dropna(subset=["yoy_gr_net_profit_parent"])
        g_parts.append(ge[["code", "ann_date", "yoy_gr_net_profit_parent"]]
                       .assign(_g=lambda d: d["yoy_gr_net_profit_parent"] / 100.0,
                               _src=1))
    g_parts.append(inc_fy[["code", "ann_date", "NP_FY_GROWTH"]]
                   .rename(columns={"NP_FY_GROWTH": "_g"}).assign(_src=2))
    g_np = pd.concat(g_parts, ignore_index=True)
    g_np = (g_np.sort_values(["code", "ann_date", "_src"])
            .drop_duplicates(subset=["code", "ann_date"], keep="last"))
    growth_np = _pit(g_np.dropna(subset=["_g"]), cal_idx, codes, "_g")

    r_parts = []
    if "yoy_gr_gross_rev" in exp.columns:
        ge = exp.dropna(subset=["yoy_gr_gross_rev"])
        r_parts.append(ge[["code", "ann_date", "yoy_gr_gross_rev"]]
                       .assign(_g=lambda d: d["yoy_gr_gross_rev"] / 100.0, _src=1))
    r_parts.append(inc_fy[["code", "ann_date", "REV_FY_GROWTH"]]
                   .rename(columns={"REV_FY_GROWTH": "_g"}).assign(_src=2))
    g_rev = pd.concat(r_parts, ignore_index=True)
    g_rev = (g_rev.sort_values(["code", "ann_date", "_src"])
             .drop_duplicates(subset=["code", "ann_date"], keep="last"))
    growth_rev = _pit(g_rev.dropna(subset=["_g"]), cal_idx, codes, "_g")

    # ---- 分母：市值（股本任意行最大，母公司行股本与合并一致）+ 权益（st=1/5）----
    def _bal_panel(frame, field):
        b = _prep_long(frame, [field])
        b = b.sort_values(["code", "report_period", "ann_date"])
        b = b.groupby(["code", "report_period", "ann_date"], as_index=False).max(
            numeric_only=True)
        return _pit(b, cal_idx, codes, field)

    tot_share = _bal_panel(balance, "TOT_SHARE")
    equity = _bal_panel(_consolidated(balance), "TOT_SHARE_EQUITY_EXCL_MIN_INT")
    cap = tot_share.astype(float) * close_raw.astype(float)

    margin = _pit(exp_all[["code", "ann_date", "NP_MARGIN_EXP"]],
                  cal_idx, codes, "NP_MARGIN_EXP") if len(exp_all) else \
        pd.DataFrame(np.nan, index=cal_idx, columns=codes)

    width = pd.DataFrame(np.nan, index=cal_idx, columns=codes)
    if len(notice_full):
        width = _pit(notice_full.dropna(subset=["NP_NOTICE_WIDTH"]),
                     cal_idx, codes, "NP_NOTICE_WIDTH")
    age = _fresh_age_panel(express, notice, cal_idx, codes)

    panels = {
        "fe_ep_fresh": _safe_div(np_fresh, cap),
        "fe_sp_fresh": _safe_div(rev_fresh, cap),
        "fe_roe_fresh": _safe_div(np_fresh, equity),
        "fe_np_margin_fresh": margin,
        "fe_np_growth_fresh": growth_np,
        "fe_rev_growth_fresh": growth_rev,
        "fe_refresh_np": refresh_np,
        "fe_refresh_rev": refresh_rev,
        "fe_notice_width": width,
        "fe_fresh_age": age,
    }
    return panels


def _fresh_age_panel(express, notice, cal_idx, codes) -> pd.DataFrame:
    """(t − 该 code 最近一次快报/预告公告日).days / 120，clip 0–1；从未刷新 = NaN。"""
    from data.financials import to_datetime_col

    ev = []
    for df in (express, notice):
        if len(df) and "ann_date" in df.columns:
            e = pd.DataFrame({"code": df["code"],
                              "ann": to_datetime_col(df["ann_date"])})
            e = e.dropna()
            ev.append(e)
    out = pd.DataFrame(np.nan, index=cal_idx, columns=codes)
    if not ev:
        return out
    ev = pd.concat(ev).dropna(subset=["code", "ann"])
    ev = ev[ev["code"].isin(codes)]
    for code, g in ev.groupby("code"):
        anns = pd.DatetimeIndex(g["ann"].dropna().unique()).sort_values()
        last = pd.Series(anns, index=anns).reindex(cal_idx, method="ffill")
        days = ((cal_idx - last) / pd.Timedelta(days=1)).astype(float)
        out[code] = (days / FRESH_AGE_CAP_DAYS).clip(0.0, 1.0).values
    from data.in_market import in_market_mask

    m = in_market_mask(cal_idx, codes)
    return out if m is None else out.where(m)


# ---------------------------------------------------------------------------
# cf_ 族：现金流量表行内比率（同一 statement 行内取比，不滤 statement_type）
# ---------------------------------------------------------------------------
#: 行内比率定义（分子, 分母, 名称, 中文标签）——分子分母必须来自同一披露行
_CF_RATIOS = [
    ("CASH_RECP_SG_AND_RS", "CASH_PAY_GOODS_SERVICES", "cf_recv_pay", "销售收现/购商品付现"),
    ("TOT_CASH_INFLOW_OPER_ACT", "TOT_CASH_OUTFLOW_OPERA_ACT", "cf_op_in_out", "经营流入/流出"),
    ("CASH_PAY_EMPLOYEE", "CASH_RECP_SG_AND_RS", "cf_emp_recv", "职工付现/销售收现"),
    ("PAY_ALL_TAX", "CASH_RECP_SG_AND_RS", "cf_tax_recv", "税费/销售收现"),
    ("CASH_PAID_PUR_CONST_FIOLTA", "TOT_CASH_INFLOW_OPER_ACT", "cf_capex_opin", "购建长期资产/经营流入"),
    ("TOT_CASH_INFLOW_INV_ACT", "TOT_CASH_INFLOW_OPER_ACT", "cf_inv_opin", "投资流入/经营流入"),
    ("TOT_CASH_INFLOW_FIN_ACT", "TOT_CASH_INFLOW_OPER_ACT", "cf_fin_opin", "筹资流入/经营流入"),
    ("NET_CASH_FLOWS_OPERA_ACT", "TOT_CASH_INFLOW_OPER_ACT", "cf_net_op_in", "经营净额/经营流入"),
    ("NET_CASH_FLOWS_INV_ACT", "TOT_CASH_INFLOW_OPER_ACT", "cf_net_inv_in", "投资净额/经营流入"),
    ("NET_CASH_FLOWS_FIN_ACT", "TOT_CASH_INFLOW_OPER_ACT", "cf_net_fin_in", "筹资净额/经营流入"),
]


def build_cashflow_panels(cal_idx, codes, cashflow) -> dict[str, pd.DataFrame]:
    """cf_ 族：现金流量表行内比率（不滤 statement_type，行内自洽）。"""
    need = {f for num, den, _, _ in _CF_RATIOS for f in (num, den)}
    cf = _prep_long(cashflow, sorted(need & set(cashflow.columns)))
    panels = {}
    for num, den, name, _label in _CF_RATIOS:
        if num not in cf.columns or den not in cf.columns:
            log.warning("cash_flow 缺列 %s/%s，跳过 %s", num, den, name)
            continue
        d = cf.dropna(subset=[num, den]).copy()
        if d.empty:
            log.warning("行内比率 %s 无有效行，跳过", name)
            continue
        d["_r"] = _safe_div(d[num], d[den].abs().replace(0.0, np.nan))
        # 分母为负无意义（流出小计恒正；净额可为负但作分母的三处已改用流入小计）
        d = d.dropna(subset=["_r"])
        if d.empty:
            continue
        panels[name] = _pit(d[["code", "ann_date", "_r"]], cal_idx, codes, "_r")
    return panels


# ---------------------------------------------------------------------------
_LABELS = {
    "fe_ep_fresh": "前瞻EP(FY覆盖口径)", "fe_sp_fresh": "前瞻SP(FY覆盖口径)",
    "fe_roe_fresh": "ROE(FY覆盖口径)", "fe_np_margin_fresh": "快报行内净利率",
    "fe_np_growth_fresh": "归母净利同比(覆盖口径)",
    "fe_rev_growth_fresh": "营收同比(覆盖口径)",
    "fe_refresh_np": "FY净利覆盖修正幅度", "fe_refresh_rev": "FY营收覆盖修正幅度",
    "fe_notice_width": "预告净利区间宽度", "fe_fresh_age": "快报/预告时效衰减",
    "cf_recv_pay": "销售收现/购商品付现", "cf_op_in_out": "经营流入/流出",
    "cf_emp_recv": "职工付现/销售收现", "cf_tax_recv": "税费/销售收现",
    "cf_capex_opin": "购建长期资产/经营流入", "cf_inv_opin": "投资流入/经营流入",
    "cf_fin_opin": "筹资流入/经营流入", "cf_net_op_in": "经营净额/经营流入",
    "cf_net_inv_in": "投资净额/经营流入", "cf_net_fin_in": "筹资净额/经营流入",
}
_FE_CLIP = {
    "fe_ep_fresh": CLIP_RATIO, "fe_sp_fresh": CLIP_RATIO,
    "fe_roe_fresh": CLIP_RATIO, "fe_np_margin_fresh": CLIP_RATIO,
    "fe_np_growth_fresh": CLIP_GROWTH, "fe_rev_growth_fresh": CLIP_GROWTH,
    "fe_refresh_np": CLIP_REFRESH, "fe_refresh_rev": CLIP_REFRESH,
    "fe_notice_width": CLIP_WIDTH,
}
_CF_CLIP = {name: CLIP_RATIO for _, _, name, _ in _CF_RATIOS}


def _clip_panels(panels: dict[str, pd.DataFrame],
                 bounds: dict[str, float]) -> dict[str, pd.DataFrame]:
    out = {}
    for n, p in panels.items():
        p = p.replace([np.inf, -np.inf], np.nan).astype(np.float32)
        b = bounds.get(n, CLIP_RATIO)
        out[n] = p.clip(0.0, b) if n == "fe_fresh_age" else p.clip(-b, b)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--skip-fresh", action="store_true", help="只跑 cf_ 族")
    ap.add_argument("--skip-cashflow", action="store_true", help="只跑 fe_ 族")
    args = ap.parse_args()

    from config import Config
    from scripts.builders import common

    cache_root = Path(str(Config.cache()["root"]))
    lib_root = Path(str(Config.get()["factor_library"]["root"]))
    ds_dir = lib_root / DATASET

    close_adj, close_raw = common.load_close_adj(with_raw=True)
    codes = close_adj.columns
    cal_idx = close_adj.index

    income = pd.read_parquet(cache_root / "income.parquet")
    balance = pd.read_parquet(cache_root / "balance_sheet.parquet")
    cashflow = pd.read_parquet(cache_root / "cash_flow.parquet")
    express, notice = _load_events(cache_root)

    t0 = time.time()
    if not args.skip_fresh:
        panels = build_fundfresh_panels(close_raw, cal_idx, codes, income,
                                        balance, express, notice)
        panels = _clip_panels(panels, _FE_CLIP)
        log.info("fe_ 族 %d 个面板构建完成 %.0fs", len(panels), time.time() - t0)
        common.write_family_panels(
            ds_dir, panels, family="fundfresh", set_name="fundfresh",
            labels=_LABELS, close_adj=close_adj, clip=None,
            stats_file="factor_stats_fundfresh.jsonl", resume=args.resume,
            merge_kwargs={"source": "fundfresh:builders:all_a_2018_2026",
                          "family_tag": "基本面",
                          "maturity": "experimental"})
    if not args.skip_cashflow:
        panels = build_cashflow_panels(cal_idx, codes, cashflow)
        panels = _clip_panels(panels, _CF_CLIP)
        log.info("cf_ 族 %d 个面板构建完成 %.0fs", len(panels), time.time() - t0)
        common.write_family_panels(
            ds_dir, panels, family="cashflow_detail", set_name="cashflow_detail",
            labels=_LABELS, close_adj=close_adj, clip=None,
            stats_file="factor_stats_cashflow_detail.jsonl", resume=args.resume,
            merge_kwargs={"source": "cashflow_detail:builders:all_a_2018_2026",
                          "family_tag": "基本面",
                          "maturity": "experimental"})
    log.info("全部完成 %.0fs", time.time() - t0)


if __name__ == "__main__":
    main()
