"""全A主力机构持仓、北向/长线十大股东拆解与股票回购预案因子面板（inst_hold 族）→ 并入 all_a_2018_2026。

三类与纯量价高度正交的 P1 数据源（均严格 PIT 无前视）：
1. **东财全市场主力机构季度持仓**（``alt_inst_hold_em.parquet``，2017Q4–2026Q3，覆盖 ~98% 全 A）：
   - 基金持仓（Q2/Q4 全量持股 ~5,300 只，Q1/Q3 十大重仓 ~3,900 只）+ QFII / 社保 / 券商 / 保险 / 信托；
   - **严格同口径对比**：同比（``Q_t - Q_{t-4}``）与同类型半年度环比（Q2↔Q4 全量环比、Q1↔Q3 重仓环比），
     严禁拿 Q2/Q4 全量去减 Q1/Q3 重仓；
   - 持股比例 = 报告期持股市值 / 报告日总市值（完全免疫除权送转与披露滞后价差），按法定最晚披露日 ``pit_date`` 生效。
2. **十大股东长线机构细拆 + 北向陆股通**（``share_holder.parquet``，474 万行，精确 ``ann_date`` PIT 不断档至最新）：
   - 细拆 ``香港中央结算（北向）``、``社保+基本养老``、``QFII/外资``、``公募基金``、``险资``、``国家队``；
   - 每只股票按各自公告日 ``ann_date`` 独立生效，领先基金中报/年报且解决北向日频接口停服问题。
3. **上市公司股票回购**（``alt_repurchase_em.parquet``，6,000+ 条，2006–2026）：
   - **PIT 防前视红线**：东财回购表原地覆写最新价格/金额上限，**严禁**锚定到 ``start_date``
     （否则泄露后续上调上限的未来涨幅），一律严格锚定到 ``latest_ann_date + 1 交易日``。

防零膨胀（MAD 塌缩）守卫：
- 覆盖率不足 50% 的稀疏机构/回购因子（如北向、社保、QFII、回购）无持仓/无事件处保持 ``NaN`` 而非填 ``0``，
  避免截面 MAD=0 导致中性化全空。

用法::

    python -m scripts.builders.build_alla_inst_hold_factors
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.builders import common  # noqa: E402
from scripts.common.cli_common import setup_logging  # noqa: E402

log = setup_logging("build_alla_inst_hold")
DATASET = "all_a_2018_2026"

INST_HOLD_LABELS: dict[str, str] = {
    # A. 东财全市场主力机构季度持仓
    "fund_hold_ratio": "公募基金持股占市值比",
    "fund_cnt_log": "持有公募基金家数(log)",
    "fund_avg_pos_ratio": "单只公募平均持仓占比",
    "fund_hold_yoy": "公募持股占比同比变化",
    "fund_cnt_yoy": "公募持有家数同比变化(log)",
    "fund_hold_semichg": "公募持股占比同口径半年度环比",
    "fund_chg_pct": "公募当期持股变动比例",
    "em_inst_diversity": "六类主力机构共同持有种类数",
    "em_nonfund_mv_ratio": "非基金五大主力持股占市值比",
    "em_qfii_mv_ratio": "东财QFII持股占市值比",
    "em_social_mv_ratio": "东财社保持股占市值比",
    # B. 十大股东精确 ann_date 分类拆解 + 北向陆股通
    "sh_north_pct": "前十大股东北向(香港中央结算)持股比",
    "sh_north_chg": "前十大北向持股比环比变动",
    "sh_social_pct": "前十大社保与养老金持股比",
    "sh_qfii_pct": "前十大QFII外资持股比",
    "sh_fund_chg": "前十大公募基金持股比环比变动",
    "sh_smart_pct": "前十大长线聪明钱合计持股比",
    "sh_smart_chg": "前十大长线聪明钱持股比环比变动",
    # C. 上市公司股票回购预案（仅预案字段，严格 PIT）
    "repurch_plan_yield_250d": "股票回购预案收益率·250日",
    "repurch_plan_pct_250d": "股票回购预案占股本比·250日",
    "repurch_price_prem_120d": "股票回购价格上限溢价·120日",
}

_PAT_NORTH = "香港中央结算"
_PAT_SOCIAL = "社保基金|基本养老保险"
_PAT_QFII = "QFII|摩根|高盛|瑞银|花旗|美林|巴克莱|瑞士|挪威|阿布达比|淡马锡|科威特|汇丰|野村"
_PAT_FUND = "证券投资基金|交易型开放式|基金"
_PAT_INSUR = "保险|人寿|人保"


def _map_to_trade_day(dates: pd.Series, cal_idx: pd.DatetimeIndex,
                      lag_days: int = 0) -> pd.Series:
    """将自然日映射到首个 >= 该日的交易日（可选再向后保守滞后 lag_days 个交易日）。"""
    cal_ns = pd.DatetimeIndex(cal_idx).as_unit("ns").asi8
    dt = pd.to_datetime(dates, errors="coerce")
    ns = pd.DatetimeIndex(dt).as_unit("ns").asi8
    pos = np.searchsorted(cal_ns, ns, side="left") + int(lag_days)
    valid = dt.notna().to_numpy() & (pos < len(cal_idx))
    out = pd.Series(pd.NaT, index=dates.index, dtype="datetime64[ns]")
    if valid.any():
        out.iloc[np.where(valid)[0]] = cal_idx[pos[valid]]
    return out


def _mcap_at_report_date(mcap: pd.DataFrame, report_dates: pd.Series,
                         codes: pd.Series) -> np.ndarray:
    """取每个 (code, report_date) 在 <= report_date 最近交易日的总市值（元）。"""
    cal_ns = pd.DatetimeIndex(mcap.index).as_unit("ns").asi8
    rd_ns = pd.DatetimeIndex(pd.to_datetime(report_dates)).as_unit("ns").asi8
    pos = np.searchsorted(cal_ns, rd_ns, side="right") - 1
    code_to_col = {c: i for i, c in enumerate(mcap.columns)}
    c_idx = np.array([code_to_col.get(c, -1) for c in codes], dtype=np.int64)
    vals = mcap.to_numpy(dtype=np.float64)
    out = np.full(len(report_dates), np.nan, dtype=np.float64)
    ok = (pos >= 0) & (c_idx >= 0)
    if ok.any():
        out[ok] = vals[pos[ok], c_idx[ok]]
    out[out <= 0] = np.nan
    return out


def _ffill_pit_panel(df_long: pd.DataFrame, col: str,
                     cal_idx: pd.DatetimeIndex, codes: pd.Index,
                     max_ffill_days: int = 190) -> pd.DataFrame:
    """按 (eff, code) 透视并向后前向填充至多 max_ffill_days 个交易日（防退市/断报永久冻结）。"""
    sub = df_long[["eff", "code", col]].dropna(subset=["eff", "code", col])
    if sub.empty:
        return pd.DataFrame(np.nan, index=cal_idx, columns=codes, dtype=np.float32)
    sub = sub.sort_values(["eff", "code"]).drop_duplicates(subset=["eff", "code"], keep="last")
    piv = sub.pivot(index="eff", columns="code", values=col)
    piv = piv.reindex(index=cal_idx, columns=codes)
    return piv.ffill(limit=max_ffill_days).astype(np.float32)


def build_em_inst_panels(
    cal_idx: pd.DatetimeIndex,
    codes: pd.Index,
    inst_em: pd.DataFrame,
    mcap: pd.DataFrame,
) -> dict[str, pd.DataFrame]:
    """构建东财全市场主力机构季度持仓 11 个因子（严格 PIT + 同口径同比/半年度环比）。"""
    if inst_em is None or inst_em.empty:
        return {}

    df = inst_em.copy()
    df["report_date"] = pd.to_datetime(df["report_date"], errors="coerce")
    df["pit_date"] = pd.to_datetime(df["pit_date"], errors="coerce")
    df = df.dropna(subset=["code", "report_date", "pit_date", "inst_type"])
    df = df[df["code"].isin(codes)].copy()
    if df.empty:
        return {}

    df["eff"] = _map_to_trade_day(df["pit_date"], cal_idx, lag_days=0)
    df = df.dropna(subset=["eff"]).copy()
    df["hold_mv"] = pd.to_numeric(df["hold_mv"], errors="coerce")
    df["holder_cnt"] = pd.to_numeric(df["holder_cnt"], errors="coerce")
    df["chg_ratio"] = pd.to_numeric(df["chg_ratio"], errors="coerce")

    # 用报告日总市值归一化（精确免疫除权送转与披露滞后价格漂移）
    mcap_f = mcap.reindex(index=cal_idx, columns=codes).ffill()
    df["rep_mcap"] = _mcap_at_report_date(mcap_f, df["report_date"], df["code"])
    df["mv_ratio"] = (df["hold_mv"] / df["rep_mcap"]).clip(lower=0.0, upper=1.0)
    df.loc[df["mv_ratio"] <= 0, "mv_ratio"] = np.nan

    panels: dict[str, pd.DataFrame] = {}

    # 1) 公募基金子表（核心高覆盖主干）
    fund = df[df["inst_type"] == "fund"].copy()
    if not fund.empty:
        fund = fund.sort_values(["code", "report_date"]).drop_duplicates(
            subset=["code", "report_date"], keep="last"
        )
        fund["cnt_log"] = np.log1p(fund["holder_cnt"].clip(lower=0.0))
        fund["avg_pos_ratio"] = (
            fund["mv_ratio"] / fund["holder_cnt"].clip(lower=1.0)
        ).clip(lower=0.0, upper=1.0)
        fund["chg_pct_clean"] = (fund["chg_ratio"] / 100.0).clip(lower=-1.0, upper=5.0)

        # 严格同口径构造同比（report_date - 1Y）与半年度同类型环比（Q2<->Q4, Q1<->Q3）
        fund["q_month"] = fund["report_date"].dt.month
        fund["q_year"] = fund["report_date"].dt.year
        # 季度整数序号（year * 4 + quarter_idx），同比差 4，同口径半年度环比差 2
        q_idx = fund["q_year"] * 4 + (fund["q_month"] // 3 - 1)
        fund["q_idx"] = q_idx

        prev_yoy = fund[["code", "q_idx", "mv_ratio", "cnt_log"]].copy()
        prev_yoy["q_idx"] = prev_yoy["q_idx"] + 4
        prev_yoy = prev_yoy.rename(columns={"mv_ratio": "mv_yoy_prev", "cnt_log": "cnt_yoy_prev"})

        prev_semi = fund[["code", "q_idx", "mv_ratio"]].copy()
        prev_semi["q_idx"] = prev_semi["q_idx"] + 2
        prev_semi = prev_semi.rename(columns={"mv_ratio": "mv_semi_prev"})

        fund = fund.merge(prev_yoy, on=["code", "q_idx"], how="left")
        fund = fund.merge(prev_semi, on=["code", "q_idx"], how="left")
        fund["hold_yoy"] = (fund["mv_ratio"] - fund["mv_yoy_prev"]).clip(-0.5, 0.5)
        fund["cnt_yoy"] = (fund["cnt_log"] - fund["cnt_yoy_prev"]).clip(-5.0, 5.0)
        fund["hold_semichg"] = (fund["mv_ratio"] - fund["mv_semi_prev"]).clip(-0.5, 0.5)

        for fname, col in [
            ("fund_hold_ratio", "mv_ratio"),
            ("fund_cnt_log", "cnt_log"),
            ("fund_avg_pos_ratio", "avg_pos_ratio"),
            ("fund_hold_yoy", "hold_yoy"),
            ("fund_cnt_yoy", "cnt_yoy"),
            ("fund_hold_semichg", "hold_semichg"),
            ("fund_chg_pct", "chg_pct_clean"),
        ]:
            panels[fname] = _ffill_pit_panel(fund, col, cal_idx, codes, max_ffill_days=190)

    # 2) 六类机构共同持有种类数（按报告期汇总，取该报告期最晚 pit_date 防前视）
    div_df = (
        df.dropna(subset=["mv_ratio"])
        .groupby(["code", "report_date"], as_index=False)
        .agg(eff=("eff", "max"), diversity=("inst_type", "nunique"))
    )
    div_df["diversity"] = div_df["diversity"].astype(np.float32)
    panels["em_inst_diversity"] = _ffill_pit_panel(div_df, "diversity", cal_idx, codes, max_ffill_days=190)

    # 3) 非基金五大主力合计（QFII + 社保 + 保险 + 券商 + 信托）
    nonfund = df[df["inst_type"] != "fund"].dropna(subset=["mv_ratio"])
    if not nonfund.empty:
        nf_agg = (
            nonfund.groupby(["code", "report_date"], as_index=False)
            .agg(eff=("eff", "max"), nf_ratio=("mv_ratio", "sum"))
        )
        nf_agg["nf_ratio"] = nf_agg["nf_ratio"].clip(0.0, 1.0)
        panels["em_nonfund_mv_ratio"] = _ffill_pit_panel(nf_agg, "nf_ratio", cal_idx, codes, max_ffill_days=190)

    for itype, fname in [("qfii", "em_qfii_mv_ratio"), ("social", "em_social_mv_ratio")]:
        sub = df[df["inst_type"] == itype].dropna(subset=["mv_ratio"])
        panels[fname] = _ffill_pit_panel(sub, "mv_ratio", cal_idx, codes, max_ffill_days=190)

    return panels


def build_shareholder_class_panels(
    cal_idx: pd.DatetimeIndex,
    codes: pd.Index,
    share_holder: pd.DataFrame,
) -> dict[str, pd.DataFrame]:
    """从 share_holder.parquet 细拆北向/社保/QFII/公募/长线聪明钱 7 个因子（精确 ann_date PIT）。"""
    if share_holder is None or share_holder.empty:
        return {}

    sh = share_holder[["code", "ann_date", "holder_end_date", "holder_name", "holder_pct"]].copy()
    sh["ann_date"] = pd.to_datetime(sh["ann_date"], errors="coerce")
    sh["holder_end_date"] = pd.to_datetime(sh["holder_end_date"], errors="coerce")
    sh["pct"] = pd.to_numeric(sh["holder_pct"], errors="coerce")
    sh = sh.dropna(subset=["code", "ann_date", "holder_end_date", "pct"])
    sh = sh[sh["code"].isin(codes)].copy()
    # 仅保留 2015 年后的报告期（给 2016+ 环比留足历史）
    sh = sh[sh["holder_end_date"] >= "2015-01-01"].copy()
    if sh.empty:
        return {}

    hn = sh["holder_name"].fillna("").astype(str)
    is_north = hn.str.contains(_PAT_NORTH, regex=False)
    is_social = hn.str.contains(_PAT_SOCIAL, regex=True)
    is_qfii = hn.str.contains(_PAT_QFII, regex=True) & ~is_north
    is_fund = hn.str.contains(_PAT_FUND, regex=True) & ~is_social
    is_insur = hn.str.contains(_PAT_INSUR, regex=True) & ~is_social
    is_smart = is_north | is_social | is_qfii | is_insur

    sh["north_pct"] = np.where(is_north, sh["pct"], 0.0)
    sh["social_pct"] = np.where(is_social, sh["pct"], 0.0)
    sh["qfii_pct"] = np.where(is_qfii, sh["pct"], 0.0)
    sh["fund_pct"] = np.where(is_fund, sh["pct"], 0.0)
    sh["smart_pct"] = np.where(is_smart, sh["pct"], 0.0)

    agg = (
        sh.groupby(["code", "holder_end_date"], as_index=False)
        .agg(
            ann_date=("ann_date", "min"),
            north_pct=("north_pct", "sum"),
            social_pct=("social_pct", "sum"),
            qfii_pct=("qfii_pct", "sum"),
            fund_pct=("fund_pct", "sum"),
            smart_pct=("smart_pct", "sum"),
        )
        .sort_values(["code", "holder_end_date"])
        .reset_index(drop=True)
    )
    agg["eff"] = _map_to_trade_day(agg["ann_date"], cal_idx, lag_days=0)
    agg = agg.dropna(subset=["eff"]).copy()

    # 环比在报告期粒度上算（先于 PIT ffill）；仅两期至少一期 >0 才记变动，避免大量 0-0=0 导致 MAD=0
    for col, chg_col in [
        ("north_pct", "north_chg"),
        ("fund_pct", "fund_chg"),
        ("smart_pct", "smart_chg"),
    ]:
        prev = agg.groupby("code", sort=False)[col].shift(1)
        diff = agg[col] - prev
        active = (agg[col] > 0) | (prev > 0)
        agg[chg_col] = diff.where(active & (diff.abs() > 1e-6), np.nan)

    # 水平量：0 -> NaN（防 MAD 塌缩，只在有该类机构的股票截面内排优劣）
    for col in ("north_pct", "social_pct", "qfii_pct", "smart_pct"):
        agg[f"{col}_pos"] = agg[col].where(agg[col] > 0, np.nan)

    panels: dict[str, pd.DataFrame] = {}
    for fname, col in [
        ("sh_north_pct", "north_pct_pos"),
        ("sh_north_chg", "north_chg"),
        ("sh_social_pct", "social_pct_pos"),
        ("sh_qfii_pct", "qfii_pct_pos"),
        ("sh_fund_chg", "fund_chg"),
        ("sh_smart_pct", "smart_pct_pos"),
        ("sh_smart_chg", "smart_chg"),
    ]:
        panels[fname] = _ffill_pit_panel(agg, col, cal_idx, codes, max_ffill_days=190)

    return panels


def build_repurchase_panels(
    cal_idx: pd.DatetimeIndex,
    codes: pd.Index,
    repurchase: pd.DataFrame,
    mcap: pd.DataFrame,
    close_raw: pd.DataFrame,
) -> dict[str, pd.DataFrame]:
    """构建股票回购 3 个因子（严格 PIT：全部锚定到 latest_ann_date + 1 交易日，零前视）。

    东财回购表对同一方案原地更新最新上限价格/金额，锚定到 ``start_date`` 会泄露后续
    上调回购价上限的未来收益（实测前视 corr=+0.286）；锚定到 ``latest_ann_date + 1d``
    可确保该行全部字段在生效日均已公开。
    """
    if repurchase is None or repurchase.empty:
        return {}

    df = repurchase.copy()
    if "latest_ann_date" not in df.columns:
        return {}
    df["latest_ann_date"] = pd.to_datetime(df["latest_ann_date"], errors="coerce")
    df = df.dropna(subset=["code", "latest_ann_date"])
    df = df[df["code"].isin(codes)].copy()
    if df.empty:
        return {}

    # 严格锚定最新公告日并滞后 1 交易日，杜绝任何盘后/原地覆写前视
    df["eff"] = _map_to_trade_day(df["latest_ann_date"], cal_idx, lag_days=1)
    df = df.dropna(subset=["eff"]).copy()

    # 计划金额：优先取上限，缺失则退回下限
    amt_hi = pd.to_numeric(df.get("plan_amt_max"), errors="coerce")
    amt_lo = pd.to_numeric(df.get("plan_amt_min"), errors="coerce")
    df["plan_amt"] = amt_hi.fillna(amt_lo).clip(lower=0.0)

    pct_hi = pd.to_numeric(df.get("plan_pct_max"), errors="coerce")
    pct_lo = pd.to_numeric(df.get("plan_pct_min"), errors="coerce")
    df["plan_pct"] = (pct_hi.fillna(pct_lo) / 100.0).clip(lower=0.0, upper=0.5)

    px_hi = pd.to_numeric(df.get("plan_price_max"), errors="coerce")
    df["plan_px"] = px_hi.where(px_hi > 0)

    # 构造日度事件脉冲矩阵并滚动求和
    def _event_sum_matrix(val_col: str) -> pd.DataFrame:
        sub = df[["eff", "code", val_col]].dropna()
        if sub.empty:
            return pd.DataFrame(0.0, index=cal_idx, columns=codes, dtype=np.float32)
        g = sub.groupby(["eff", "code"], sort=False)[val_col].sum().unstack("code")
        return g.reindex(index=cal_idx, columns=codes).fillna(0.0).astype(np.float32)

    amt_daily = _event_sum_matrix("plan_amt")
    pct_daily = _event_sum_matrix("plan_pct")
    mcap_a = mcap.reindex(index=cal_idx, columns=codes).ffill().replace(0.0, np.nan)

    amt_250 = amt_daily.rolling(250, min_periods=1).sum()
    yield_250 = (amt_250 / mcap_a).clip(lower=0.0, upper=0.5)
    yield_250 = yield_250.where(amt_250 > 0, np.nan).astype(np.float32)

    pct_250 = pct_daily.rolling(250, min_periods=1).sum().clip(lower=0.0, upper=0.5)
    pct_250 = pct_250.where(pct_250 > 0, np.nan).astype(np.float32)

    # 计划回购价格上限相对公告前收盘价的溢价（120 日内最新一笔有效预案）
    cr_a = close_raw.reindex(index=cal_idx, columns=codes).ffill()
    sub_px = df[["eff", "code", "plan_px"]].dropna().sort_values(["eff", "code"]).drop_duplicates(
        subset=["eff", "code"], keep="last"
    )
    if not sub_px.empty:
        piv_px = sub_px.pivot(index="eff", columns="code", values="plan_px").reindex(index=cal_idx, columns=codes)
        prem_raw = (piv_px / cr_a.replace(0.0, np.nan) - 1.0).clip(lower=-0.5, upper=2.0)
        prem_120 = prem_raw.ffill(limit=120).astype(np.float32)
    else:
        prem_120 = pd.DataFrame(np.nan, index=cal_idx, columns=codes, dtype=np.float32)

    return {
        "repurch_plan_yield_250d": yield_250,
        "repurch_plan_pct_250d": pct_250,
        "repurch_price_prem_120d": prem_120,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="构建 P1 机构持仓/北向/股票回购因子面板")
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args(argv)

    from config import Config
    from research import alla_common as AC

    croot = Path(str(Config.cache()["root"]))
    lib_root = Path(str(Config.get()["factor_library"]["root"]))
    ds_dir = lib_root / DATASET

    close_adj = common.load_close_adj()
    cal_idx, codes = close_adj.index, close_adj.columns
    mcap = pd.read_parquet(AC.BASE_DIR / "market_cap.parquet")
    close_raw = pd.read_parquet(AC.BASE_DIR / "close_raw.parquet")

    panels_all: dict[str, pd.DataFrame] = {}

    inst_path = croot / "alt_inst_hold_em.parquet"
    if inst_path.exists():
        inst_em = pd.read_parquet(inst_path)
        p_em = build_em_inst_panels(cal_idx, codes, inst_em, mcap)
        log.info("东财六类机构持仓因子完成: %d 个", len(p_em))
        panels_all.update(p_em)
    else:
        log.warning("缺失 %s，跳过东财机构持仓因子", inst_path)

    sh_path = croot / "share_holder.parquet"
    if sh_path.exists():
        sh_df = pd.read_parquet(sh_path)
        p_sh = build_shareholder_class_panels(cal_idx, codes, sh_df)
        log.info("十大股东分类机构/北向因子完成: %d 个", len(p_sh))
        panels_all.update(p_sh)
    else:
        log.warning("缺失 %s，跳过十大股东细拆因子", sh_path)

    rep_path = croot / "alt_repurchase_em.parquet"
    if rep_path.exists():
        rep_df = pd.read_parquet(rep_path)
        p_rep = build_repurchase_panels(cal_idx, codes, rep_df, mcap, close_raw)
        log.info("股票回购预案因子完成: %d 个", len(p_rep))
        panels_all.update(p_rep)
    else:
        log.warning("缺失 %s，跳过回购预案因子", rep_path)

    if not panels_all:
        log.error("无任何 P1 机构/回购因子产出")
        return 1

    common.write_family_panels(
        ds_dir,
        panels_all,
        family="inst_hold",
        set_name="inst_hold",
        labels={k: INST_HOLD_LABELS.get(k, k) for k in panels_all},
        close_adj=close_adj,
        clip=common.CLIP["PCT"],
        resume=args.resume,
        merge_kwargs={"skip_existing": False, "empty_log": "无 inst_hold 因子统计产出"},
    )
    log.info("inst_hold 族构建完成（%d 个因子）", len(panels_all))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
