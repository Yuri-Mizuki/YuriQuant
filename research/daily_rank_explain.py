"""全A每日出榜的排名/行业聚合/因子释义与 SHAP 归因（纯函数库层）。

从 ``scripts/pipelines/alla_daily_rank.py`` 拆出：不依赖任何 ``scripts/`` 模块或
数据缓存 IO，可独立单测与复用。
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd

_ALPHA_PREFIXES = ("alpha158_", "alpha360_", "alpha101_", "alpha191_")
_FUND_VALUE_KEYS = {"bp", "sp_ttm", "div_yield", "ep_ttm"}

FACTOR_GLOSSARY: dict[str, tuple[str, str]] = {
    "bp": ("账面市值比", "市净率倒数，估值因子；值越高，股价相对每股净资产越便宜"),
    "sp_ttm": ("市销率倒数", "TTM 营收/市值，估值因子；值越高，营收相对市值越厚实"),
    "div_yield": ("股息率", "TTM 每股分红/股价，红利收益因子"),
    "ep_ttm": ("盈利收益率", "TTM 净利/市值（PE 倒数），估值因子；值越高越便宜"),
    "ln_mktcap": ("对数市值", "总市值取对数，规模因子"),
    "holder_num_yoy": ("股东户数同比", "股东户数较去年同期变化，筹码集中度（下降=筹码集中）"),
    "holder_num_chg": ("股东户数环比", "股东户数较上期变化，筹码集中度（下降=筹码集中）"),
    "altman_zscore": ("Altman Z 分数", "破产风险评分，越高财务越健康"),
    "alpha158_KLEN": ("K线长度", "(最高-最低)/开盘，日内振幅相对开盘价，波动/情绪"),
    "alpha158_VMA60": ("60日量能水平", "60日均量/最新成交量，>1 表示近期缩量"),
    "alpha158_QTLD60": ("60日低位分位", "60日20%分位价/最新收盘价，价格处于历史低位区"),
    "alpha158_MIN10": ("10日支撑", "10日最低价/最新收盘价，短期超跌/支撑位"),
    "alpha158_CORR10": ("10日量价相关", "10日收盘价与对数成交量相关性，量价配合度"),
    "alpha158_QTLD30": ("30日低位分位", "30日20%分位价/最新收盘价"),
    "alpha158_STD5": ("5日波动率", "5日收盘价标准差/最新收盘价"),
    "alpha158_CORD10": ("10日量价变动相关", "10日价格变动与量变动相关性，量价配合变化"),
    "alpha158_STD10": ("10日波动率", "10日收盘价标准差/最新收盘价"),
    "alpha158_VSUMN60": ("60日量缩占比", "60日中成交量减少天数占比，缩量程度"),
    "alpha158_MIN5": ("5日支撑", "5日最低价/最新收盘价，超短支撑位"),
    "alpha101_040": ("高价波动×量价相关", "-rank(10日高价标准差)×10日量价相关，WorldQuant #040"),
    "alpha191_041": ("VWAP 短期加速反向", "-rank(5日窗口内 VWAP 3日变动的最大值)，#041"),
    "alpha191_070": ("6日成交额波动", "6日成交额标准差，短期资金活跃度，#070"),
    "alpha191_095": ("20日成交额波动", "20日成交额标准差，资金活跃度，#095"),
    "alpha191_118": ("多空实体强度", "20日阳线实体和/阴线实体和，多头占优程度，#118"),
    "alpha191_159": ("多尺度区间位置", "6/12/24日高低区间位置加权复合，RSV 类趋势位置，#159"),
    "alpha191_167": ("12日上行动量", "12日上涨日涨幅累和，短期动量，#167"),
    "limit_pos": ("封板位置", "（收盘-前收）/（涨停价-前收）：1.0=收盘封涨停，"
                             "0=跌停，0.5=区间中部；打板热度/连板惯性。"
                             "⚠ 收益主要来自次日跳空（T 日收盘已封板、纸面口径买入"
                             "不可成交），且极偏态易被截面 zscore 推到极端叶子，"
                             "分数不宜按绝对值解读"),
    "st_days": ("连续ST天数", "当前已连续处于 ST 状态的天数，治理恶化持续时间"),
    "notice_forecast_hit": ("预告相对上年净利同比",
                            "预告净利润上限/上年同期净利 - 1，业绩预告同比增速"),
    "sue_notice_20d": ("业绩预告SUE 20日累积",
                       "过去 20 交易日标准化预期外盈余（SUE）累积，预告窗口脉冲"),
    "lhb_count_20d": ("龙虎榜20日上榜次数",
                      "过去 20 交易日龙虎榜上榜次数，事件热度"),
    "margin_bal_chg_20d": ("两融余额20日变化率",
                           "融资融券余额 20 日变化率，中期杠杆趋势"),
}


def lookup_glossary(name: str) -> tuple[str, str]:
    """特征名 → (中文名, 释义)；alpha360/alpha158 价格量能族按参数通配。"""
    if name in FACTOR_GLOSSARY:
        return FACTOR_GLOSSARY[name]
    m = re.fullmatch(r"alpha360_VOLUME(\d+)", name)
    if m:
        return (f"{m.group(1)}日量能回溯",
                f"{m.group(1)}日前成交量/最新成交量，量能回溯比；>1 表示较"
                f"{m.group(1)}日前缩量")
    m = re.fullmatch(r"alpha360_LOW(\d+)", name)
    if m:
        return (f"{m.group(1)}日最低价回溯",
                f"{m.group(1)}日前最低价/最新收盘价")
    m = re.fullmatch(r"alpha360_(OPEN|HIGH|CLOSE|VWAP)(\d+)", name)
    if m:
        field = {"OPEN": "开盘价", "HIGH": "最高价",
                 "CLOSE": "收盘价", "VWAP": "VWAP 均价"}[m.group(1)]
        return (f"{m.group(1)}日{field}回溯",
                f"{m.group(1)}日前{field}/最新收盘价")
    m = re.fullmatch(r"alpha158_(OPEN|HIGH|LOW|VWAP)(\d+)", name)
    if m:
        field = {"OPEN": "开盘价", "HIGH": "最高价",
                 "LOW": "最低价", "VWAP": "VWAP 均价"}[m.group(1)]
        return (f"价格相对·{field}", f"{field}/收盘价（Alpha158 价格相对因子）")
    return (name, "未收录释义")


def factor_family(name: str) -> str:
    """因子族：估值/规模/筹码/财务质量/量价。"""
    if name.startswith(_ALPHA_PREFIXES):
        return "量价因子"
    if name in _FUND_VALUE_KEYS:
        return "估值因子"
    if name == "ln_mktcap":
        return "规模因子"
    if name.startswith("holder_"):
        return "筹码因子"
    if name == "altman_zscore":
        return "财务质量"
    return "其他"


def industry_series(panel: pd.DataFrame | None, predict_date: pd.Timestamp,
                    name_map: pd.Series,
                    panel_l2: pd.DataFrame | None = None,
                    name_map_l2: pd.Series | None = None) -> pd.DataFrame:
    """行业归属面板预测日行 → 每股行业标注（两列：一级 + 二级）。"""
    if panel is None or panel.empty or predict_date not in panel.index:
        return pd.DataFrame()
    codes = panel.loc[predict_date].dropna().astype(str)
    if name_map is None or name_map.empty:
        l1 = codes
    else:
        l1 = codes.map(name_map.astype(str)).fillna(codes)
    out = pd.DataFrame({"industry_l1": l1})

    has_l2 = (panel_l2 is not None and not panel_l2.empty
              and predict_date in panel_l2.index
              and name_map_l2 is not None and not name_map_l2.empty)
    if not has_l2:
        out["industry_l2"] = ""
        return out
    l2_codes = panel_l2.loc[predict_date].dropna().astype(str)
    l2 = l2_codes.map(name_map_l2.astype(str)).fillna(l2_codes)
    out["industry_l2"] = l2.reindex(out.index).fillna("")
    return out


def build_ranking(scores: pd.Series, tradable: pd.Series, frac: float,
                  names: pd.Series | None = None,
                  industry: pd.DataFrame | pd.Series | None = None,
                  ) -> tuple[pd.DataFrame, pd.DataFrame]:
    """分数 → 排名表 + 持仓候选（top-frac 且信号日可交易，等权参考权重）。"""
    df = pd.DataFrame({"score": scores.dropna().sort_values(ascending=False)})
    df["rank"] = np.arange(1, len(df) + 1)
    df["pct_rank"] = df["score"].rank(pct=True)
    k = max(1, int(round(len(df) * frac)))
    df["top_frac"] = df["rank"] <= k
    df["tradable"] = tradable.reindex(df.index).fillna(False).astype(bool)
    df["flag"] = np.where(df["tradable"], "", "不可交易")
    if names is not None:
        df["name"] = names.reindex(df.index).fillna("")
    if industry is not None:
        if isinstance(industry, pd.DataFrame):
            l2_s = industry["industry_l2"].reindex(df.index).fillna("")
            df["industry_l2"] = l2_s.replace("", "二级未知") if (l2_s != "").any() else l2_s
            df["industry_l1"] = industry["industry_l1"].reindex(df.index) \
                .fillna("未知").replace("", "未知")
        else:
            df["industry_l2"] = ""
            df["industry_l1"] = industry.reindex(df.index) \
                .fillna("未知").replace("", "未知")
    cols = [c for c in ("rank", "name", "industry_l2", "industry_l1", "score",
                        "pct_rank", "top_frac", "tradable", "flag")
            if c in df.columns]
    ranking = df[cols].copy()
    picks = ranking[ranking["top_frac"] & ranking["tradable"]].copy()
    if len(picks):
        picks["weight"] = 1.0 / len(picks)
    return ranking, picks


def build_deliverable(ranking: pd.DataFrame, k: int) -> pd.DataFrame:
    """从排名表取「可交易 + 分数最高的 k 只」作为可交付组合（等权）。"""
    if not k or k <= 0:
        return pd.DataFrame()
    elig = ranking[ranking["tradable"]] if "tradable" in ranking.columns else ranking
    top = elig.head(int(k)).copy()
    if len(top):
        top["weight"] = 1.0 / len(top)
    return top


def _industry_top_label(df: pd.DataFrame, col: str) -> pd.Series:
    if df.empty or "score" not in df.columns:
        return pd.Series(dtype=object)
    firsts = df.sort_values("score", ascending=False).drop_duplicates(col, keep="first")
    has_name = "name" in firsts.columns
    codes = firsts["code"] if "code" in firsts.columns else firsts.index
    labels = [
        f"{code} {nm}".strip() if has_name and isinstance(nm, str) and nm else str(code)
        for code, nm in zip(codes, firsts["name"] if has_name else [""] * len(firsts))
    ]
    return pd.Series(labels, index=firsts[col].values)


def build_industry_table(ranking: pd.DataFrame) -> pd.DataFrame:
    """行业板块排名：按申万二级行业聚合个股模型分数。"""
    df = ranking.copy()
    if "industry_l2" not in df.columns:
        df["industry_l2"] = ""
    df["industry_l2"] = df["industry_l2"].fillna("未知").replace("", "未知")
    g = df.groupby("industry_l2")
    out = pd.DataFrame({
        "n_stocks": g.size(),
        "mean_score": g["score"].mean(),
        "median_score": g["score"].median(),
        "mean_pct_rank": g["pct_rank"].mean(),
        "n_top_frac": g["top_frac"].sum().astype(int),
    })
    if "industry_l1" in df.columns:
        out["industry_l1"] = g["industry_l1"].agg(
            lambda s: s.dropna().mode().iat[0] if len(s.dropna().mode()) else "未知")
    out["top_frac_share"] = (out["n_top_frac"] / out["n_stocks"]).round(4)
    out["top_stock"] = _industry_top_label(df, "industry_l2").reindex(out.index).fillna("")
    out = out.sort_values("mean_score", ascending=False)
    out.insert(0, "rank", np.arange(1, len(out) + 1))
    out.index.name = "industry_l2"
    return out


def build_industry_table_l1(ranking: pd.DataFrame) -> pd.DataFrame:
    """一级行业排名：申万一级聚合（附可交易口径三列）。"""
    df = ranking.copy()
    if "industry_l1" not in df.columns:
        df["industry_l1"] = ""
    df["industry_l1"] = df["industry_l1"].fillna("未知").replace("", "未知")
    if "tradable" in df.columns:
        df["_is_pick"] = df["top_frac"].astype(bool) & df["tradable"].astype(bool)
    else:
        df["_is_pick"] = False
    g = df.groupby("industry_l1")
    out = pd.DataFrame({
        "n_stocks": g.size(),
        "mean_score": g["score"].mean(),
        "median_score": g["score"].median(),
        "mean_pct_rank": g["pct_rank"].mean(),
        "n_top_frac": g["top_frac"].sum().astype(int),
    })
    out["top_frac_share"] = (out["n_top_frac"] / out["n_stocks"]).round(4)
    out["top_stock"] = _industry_top_label(df, "industry_l1").reindex(out.index).fillna("")
    out["n_picks"] = g["_is_pick"].sum().astype(int)
    out["pick_share"] = (out["n_picks"] / out["n_stocks"]).round(4)
    tradable_df = df[df["tradable"].astype(bool)] if "tradable" in df.columns else df.iloc[:0]
    out["top_stock_tradable"] = _industry_top_label(tradable_df, "industry_l1") \
        .reindex(out.index).fillna("")
    out = out.sort_values("mean_score", ascending=False)
    out.insert(0, "rank", np.arange(1, len(out) + 1))
    out.index.name = "industry_l1"
    return out


def merge_industry_tables(l2: pd.DataFrame, l1: pd.DataFrame) -> pd.DataFrame:
    """二级/一级行业表合并为单表（``level`` 列区分 L2/L1）。"""
    parts, levels = [], []
    if l2 is not None and len(l2):
        parts.append(l2.copy())
        levels.append("L2")
    if l1 is not None and len(l1):
        parts.append(l1.copy())
        levels.append("L1")
    if not parts:
        return pd.DataFrame()
    out = pd.concat(parts, axis=0, sort=False)
    lv: list[str] = []
    for p, lvl in zip(parts, levels):
        lv.extend([lvl] * len(p))
    out.insert(0, "level", lv)
    out.index.name = "industry"
    return out


def explain_features(importance: pd.Series) -> pd.DataFrame:
    """模型级：gain 特征重要性 → 排序表（中文名/释义/因子族/归一化贡献）。"""
    df = pd.DataFrame({"feature": importance.index.astype(str)})
    df["importance_gain"] = importance.values.astype(float)
    total = float(df["importance_gain"].sum())
    df["share"] = (df["importance_gain"] / total).round(4) if total > 0 else 0.0
    df["cum_share"] = df["share"].cumsum().round(4)
    gl = [lookup_glossary(f) for f in df["feature"]]
    df["name_cn"] = [g[0] for g in gl]
    df["description"] = [g[1] for g in gl]
    df["family"] = df["feature"].map(factor_family)
    df.insert(0, "rank", np.arange(1, len(df) + 1))
    return df


def explain_stocks(contrib: pd.DataFrame, z_scores: dict[str, pd.Series],
                   ranking: pd.DataFrame, n_factors: int = 3) -> pd.DataFrame:
    """个股级：每股取 |SHAP 贡献| 最大的 n 个因子，附截面 z 与中文释义。"""
    feat_cols = [c for c in contrib.columns if c != "bias"]

    def _driver(code: str, f: str) -> dict:
        cval = float(contrib.loc[code, f])
        z = float(z_scores.get(f, pd.Series(dtype=float)).get(code, np.nan))
        name_cn, _desc = lookup_glossary(f)
        return {"feature": f, "name_cn": name_cn,
                "contrib": round(cval, 4), "z": round(z, 2)}

    rows = []
    for code, row in ranking.iterrows():
        if code not in contrib.index:
            continue
        top = contrib.loc[code, feat_cols].abs().nlargest(n_factors).index
        drv = [_driver(code, f) for f in top]

        def _note(p: dict) -> str:
            if p["contrib"] > 0 and p["z"] < -1:
                return f"{p['name_cn']} 低值看多(z={p['z']:+.2f})"
            if p["contrib"] < 0 and p["z"] > 1:
                return f"{p['name_cn']} 高值看空(z={p['z']:+.2f})"
            return f"{p['name_cn']}(z={p['z']:+.2f})"

        ups = [p for p in drv if p["contrib"] > 0]
        dns = [p for p in drv if p["contrib"] < 0]
        bits = []
        if ups:
            bits.append("主要驱动：" + "、".join(_note(p) for p in ups))
        if dns:
            bits.append("拖累：" + "、".join(_note(p) for p in dns))
        out = {"code": code,
               **{k: row.get(k, "") for k in
                  ("name", "industry_l2", "industry_l1", "rank", "score")}}
        for i, p in enumerate(drv, 1):
            out[f"drv{i}_feature"] = p["feature"]
            out[f"drv{i}_name"] = p["name_cn"]
            out[f"drv{i}_contrib"] = p["contrib"]
            out[f"drv{i}_z"] = p["z"]
        out["summary"] = "；".join(bits)
        rows.append(out)
    cols = ["code", "name", "industry_l2", "industry_l1", "rank", "score"]
    for i in range(1, n_factors + 1):
        cols += [f"drv{i}_feature", f"drv{i}_name", f"drv{i}_contrib", f"drv{i}_z"]
    cols.append("summary")
    return pd.DataFrame(rows, columns=cols)
