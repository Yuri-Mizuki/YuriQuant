"""全A卖方分析师评级、目标价与研报文本因子面板（analyst 族）→ 并入 all_a_2018_2026。

数据源（均已在本地缓存 ``Config.cache()["root"]``，严格 PIT 无前视）：
- ``alt_em_report_rating.parquet``（东财分析师评级 + 目标价，15.0 万条，2017–2026）
- ``text_ths_report.parquet``（同花顺卖方研报标题/摘要/评级，14.3 万篇，2011–2026）

口径：
- 节假日/周末发布的研报经 ``searchsorted(..., side="left")`` 对齐到**次一交易日**，
  严格不前视；
- 目标价隐含空间 = ``target_price / close_raw(pub_date) - 1``，截断 ``[-0.5, 2.0]``；
- 所有因子面板与 ``close_adj`` 对齐（date × code, float32），走 ``common.write_family_panels`` 入库。

用法::

    python -m scripts.builders.build_alla_analyst_factors
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.builders import common  # noqa: E402
from scripts.common.cli_common import setup_logging  # noqa: E402

log = setup_logging("build_alla_analyst")
DATASET = "all_a_2018_2026"

_POS_RE = re.compile(r"超预期|大超|高增|强劲|加速|拐点|突破|上调|景气|亮眼|反转|领跑|爆发|新高")
_NEG_RE = re.compile(r"不及预期|低于预期|承压|下滑|下调|亏损|放缓|低迷|疲软|不及|压力|走弱|萎缩")

ANALYST_LABELS: dict[str, str] = {
    "analyst_cov_60d": "卖方研报覆盖数·60日(log)",
    "analyst_cov_chg_60d": "卖方覆盖数环比变化·60日",
    "analyst_uniq_org_60d": "独立覆盖券商家数·60日",
    "analyst_rating_mean_60d": "卖方平均评级分·60日",
    "analyst_rating_chg_60d": "卖方评级变动均值·60日",
    "analyst_upgrade_net_60d": "卖方评级净上调次数·60日",
    "analyst_first_cov_60d": "卖方首次覆盖次数·60日",
    "analyst_tp_upside_60d": "目标价隐含涨幅均值·60日",
    "analyst_tp_disp_60d": "目标价相对分歧度·60日",
    "analyst_ths_cnt_60d": "同花顺研报篇数·60日(log)",
    "analyst_ths_buy_ratio_60d": "同花顺买入评级占比·60日",
    "analyst_ths_surprise_60d": "研报文本超预期净分·60日",
    "analyst_ths_surprise_20d": "研报文本超预期净分·20日",
    "analyst_recency": "卖方研报时效衰减热度",
}


def _map_to_trade_day(dates: pd.Series, cal_idx: pd.DatetimeIndex) -> pd.Series:
    """将公告/研报自然日映射到首个 >= 该日的交易日（超出日历末日置 NaT，严格 PIT）。"""
    cal_ns = pd.DatetimeIndex(cal_idx).as_unit("ns").asi8
    dt = pd.to_datetime(dates, errors="coerce").dt.normalize()
    dt_ns = pd.DatetimeIndex(dt).as_unit("ns").asi8
    pos = np.searchsorted(cal_ns, dt_ns, side="left")
    valid = dt.notna().to_numpy() & (pos < len(cal_idx))
    out = pd.Series(pd.NaT, index=dates.index, dtype="datetime64[ns]")
    out.iloc[valid] = cal_idx.take(pos[valid])
    return out


def _code6_map(codes: pd.Index) -> dict[str, str]:
    """6 位裸代码 → 带交易所后缀标准代码（从 close_adj.columns 真源构建）。"""
    return {str(c).split(".")[0]: str(c) for c in codes}


def _pivot_sum(df: pd.DataFrame, val_col: str, cal_idx: pd.DatetimeIndex,
               codes: pd.Index) -> pd.DataFrame:
    if df.empty:
        return pd.DataFrame(0.0, index=cal_idx, columns=codes, dtype=np.float32)
    g = df.groupby(["eff", "code"], sort=False)[val_col].sum().unstack("code")
    return g.reindex(index=cal_idx, columns=codes).fillna(0.0).astype(np.float32)


def _pivot_count(df: pd.DataFrame, cal_idx: pd.DatetimeIndex,
                 codes: pd.Index) -> pd.DataFrame:
    if df.empty:
        return pd.DataFrame(0.0, index=cal_idx, columns=codes, dtype=np.float32)
    g = df.groupby(["eff", "code"], sort=False).size().unstack("code")
    return g.reindex(index=cal_idx, columns=codes).fillna(0.0).astype(np.float32)


def _rolling_mean(sum_p: pd.DataFrame, cnt_p: pd.DataFrame, window: int) -> pd.DataFrame:
    s = sum_p.rolling(window, min_periods=1).sum()
    c = cnt_p.rolling(window, min_periods=1).sum()
    return (s / c.replace(0.0, np.nan)).astype(np.float32)


def _load_close_raw(cal_idx: pd.DatetimeIndex, codes: pd.Index) -> pd.DataFrame:
    from config import Config

    p = Path(str(Config.cache()["root"])) / "daily_all_a.parquet"
    raw = pd.read_parquet(p, columns=["close"])["close"].unstack("code")
    raw.index = pd.DatetimeIndex(raw.index).normalize()
    return raw.reindex(index=cal_idx, columns=codes).ffill().astype(np.float32)


def _text_surprise_score(titles: pd.Series, summaries: pd.Series) -> np.ndarray:
    """向量化研报标题+摘要超预期净分（正词数 − 负词数，标题权重 2×）。"""
    t = titles.fillna("").astype(str)
    s = summaries.fillna("").astype(str)
    pos = 2.0 * t.str.count(_POS_RE).to_numpy(dtype=np.float32) + s.str.count(_POS_RE).to_numpy(dtype=np.float32)
    neg = 2.0 * t.str.count(_NEG_RE).to_numpy(dtype=np.float32) + s.str.count(_NEG_RE).to_numpy(dtype=np.float32)
    return (pos - neg) / (1.0 + pos + neg)


def build_panels(
    cal_idx: pd.DatetimeIndex,
    codes: pd.Index,
    *,
    em: pd.DataFrame | None = None,
    ths: pd.DataFrame | None = None,
    close_raw: pd.DataFrame | None = None,
) -> dict[str, pd.DataFrame]:
    """构建 14 个卖方分析师与研报文本因子面板（纯函数，支持测试注入）。"""
    c6 = _code6_map(codes)
    valid_codes = set(codes)
    out: dict[str, pd.DataFrame] = {}

    # 1) 东财分析师评级与目标价
    em_df = pd.DataFrame()
    if em is not None and not em.empty:
        em_df = em.copy()
        raw_code = em_df["code"].astype(str)
        em_df["code"] = raw_code.map(lambda x: x if x in valid_codes else c6.get(x.split(".")[0]))
        em_df["eff"] = _map_to_trade_day(em_df["pub_date"], cal_idx)
        em_df = em_df.dropna(subset=["code", "eff"]).copy()
        em_df = em_df.drop_duplicates(subset=["code", "eff", "org_name"], keep="last")

    # 2) 同花顺卖方研报文本
    ths_df = pd.DataFrame()
    if ths is not None and not ths.empty:
        ths_df = ths.copy()
        raw_code = ths_df["code"].astype(str)
        ths_df["code"] = raw_code.map(lambda x: x if x in valid_codes else c6.get(x.split(".")[0]))
        ths_df["eff"] = _map_to_trade_day(ths_df["date"], cal_idx)
        ths_df = ths_df.dropna(subset=["code", "eff"]).copy()
        ths_df = ths_df.drop_duplicates(subset=["code", "eff", "org", "title"], keep="last")

    # 合并去重覆盖事件（以 (code, eff, org) 计）
    parts = []
    if not em_df.empty:
        parts.append(em_df[["code", "eff", "org_name"]].rename(columns={"org_name": "org"}))
    if not ths_df.empty:
        parts.append(ths_df[["code", "eff", "org"]])
    comb = (pd.concat(parts, ignore_index=True)
            .drop_duplicates(subset=["code", "eff", "org"])
            if parts else pd.DataFrame(columns=["code", "eff", "org"]))

    if not comb.empty:
        cnt_d = _pivot_count(comb, cal_idx, codes)
        cov60 = cnt_d.rolling(60, min_periods=1).sum()
        cov_prev60 = cov60.shift(60)
        # 零膨胀守卫：A 股 >50% 个股 60 日无研报，保留 0 会导致 MAD=0 中性化全 NaN；
        # 仅在覆盖股内打分（未覆盖置 NaN，覆盖时效由 analyst_recency 单独刻画）。
        out["analyst_cov_60d"] = np.log1p(cov60.where(cov60 > 0)).astype(np.float32)
        chg = np.log1p(cov60) - np.log1p(cov_prev60.fillna(0.0))
        out["analyst_cov_chg_60d"] = chg.where((cov60 > 0) | (cov_prev60.fillna(0.0) > 0)).astype(np.float32)

        uniq_d = comb.groupby(["eff", "code"], sort=False)["org"].nunique().unstack("code")
        uniq_d = uniq_d.reindex(index=cal_idx, columns=codes).fillna(0.0).astype(np.float32)
        u60 = uniq_d.rolling(60, min_periods=1).sum()
        out["analyst_uniq_org_60d"] = np.log1p(u60.where(u60 > 0)).astype(np.float32)

        # 时效衰减热度：距最近研报的交易日数指数衰减
        has_evt = cnt_d.to_numpy() > 0
        T, N = has_evt.shape
        days_since = np.full((T, N), np.nan, dtype=np.float32)
        cur = np.full(N, np.nan, dtype=np.float32)
        for t in range(T):
            cur = np.where(np.isfinite(cur), cur + 1.0, np.nan)
            cur = np.where(has_evt[t], 0.0, cur)
            days_since[t] = cur
        rec = np.exp(-days_since / 60.0)
        out["analyst_recency"] = pd.DataFrame(rec, index=cal_idx, columns=codes, dtype=np.float32)

    if not em_df.empty:
        # 评级均值 & 评级变动
        r_ok = em_df.dropna(subset=["rating_value"])
        r_sum = _pivot_sum(r_ok, "rating_value", cal_idx, codes)
        r_cnt = _pivot_count(r_ok, cal_idx, codes)
        out["analyst_rating_mean_60d"] = _rolling_mean(r_sum, r_cnt, 60)

        em_df["rating_diff"] = em_df["rating_value"] - em_df["last_rating_value"]
        d_ok = em_df.dropna(subset=["rating_diff"])
        d_ok = d_ok[d_ok["rating_diff"] != 0.0]
        out["analyst_rating_chg_60d"] = _rolling_mean(
            _pivot_sum(d_ok, "rating_diff", cal_idx, codes),
            _pivot_count(d_ok, cal_idx, codes),
            60,
        )

        rc = em_df["rating_change_raw"].astype(str)
        em_df["up_net"] = np.where(rc == "0", 1.0, np.where(rc == "1", -1.0, 0.0))
        em_df["is_first"] = (rc == "2").astype(np.float32)
        up_p = _pivot_sum(em_df, "up_net", cal_idx, codes).rolling(60, min_periods=1).sum()
        out["analyst_upgrade_net_60d"] = up_p.where(up_p != 0.0).astype(np.float32)
        fc_p = _pivot_sum(em_df, "is_first", cal_idx, codes).rolling(60, min_periods=1).sum()
        out["analyst_first_cov_60d"] = fc_p.where(fc_p > 0.0).astype(np.float32)

        # 目标价隐含空间 & 分歧度（严格用 eff 日收盘价计算，无前视）
        tp_ok = em_df.dropna(subset=["target_price"]).copy()
        tp_ok = tp_ok[tp_ok["target_price"] > 0]
        if not tp_ok.empty and close_raw is not None:
            px_s = close_raw.stack()
            px_s.index.names = ["eff", "code"]
            tp_ok = tp_ok.join(px_s.rename("px"), on=["eff", "code"])
            tp_ok = tp_ok[tp_ok["px"] > 0].copy()
            tp_ok["upside"] = (tp_ok["target_price"] / tp_ok["px"] - 1.0).clip(-0.5, 2.0)
            tp_ok["upside_sq"] = tp_ok["upside"] ** 2
            u_sum = _pivot_sum(tp_ok, "upside", cal_idx, codes)
            u_sq = _pivot_sum(tp_ok, "upside_sq", cal_idx, codes)
            u_cnt = _pivot_count(tp_ok, cal_idx, codes)
            u_mean = _rolling_mean(u_sum, u_cnt, 60)
            out["analyst_tp_upside_60d"] = u_mean
            c60 = u_cnt.rolling(60, min_periods=1).sum()
            mean_sq = (u_sq.rolling(60, min_periods=1).sum() / c60.replace(0.0, np.nan))
            var = (mean_sq - u_mean ** 2).clip(lower=0.0)
            out["analyst_tp_disp_60d"] = np.sqrt(var).where(c60 >= 2).astype(np.float32)

    if not ths_df.empty:
        t_cnt = _pivot_count(ths_df, cal_idx, codes)
        t60 = t_cnt.rolling(60, min_periods=1).sum()
        out["analyst_ths_cnt_60d"] = np.log1p(t60.where(t60 > 0)).astype(np.float32)

        ths_df["is_buy"] = (ths_df["rating"].astype(str) == "买入").astype(np.float32)
        b_sum = _pivot_sum(ths_df, "is_buy", cal_idx, codes)
        out["analyst_ths_buy_ratio_60d"] = _rolling_mean(b_sum, t_cnt, 60)

        ths_df["surp"] = _text_surprise_score(ths_df["title"], ths_df["summary"])
        s_sum = _pivot_sum(ths_df, "surp", cal_idx, codes)
        out["analyst_ths_surprise_60d"] = _rolling_mean(s_sum, t_cnt, 60)
        out["analyst_ths_surprise_20d"] = _rolling_mean(s_sum, t_cnt, 20)

    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="构建全A卖方分析师评级/目标价/研报文本因子")
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()

    from config import Config

    cache_root = Path(str(Config.cache()["root"]))
    lib_root = Path(str(Config.get()["factor_library"]["root"]))
    ds_dir = lib_root / DATASET

    close_adj = common.load_close_adj()
    cal_idx, codes = close_adj.index, close_adj.columns
    close_raw = _load_close_raw(cal_idx, codes)

    em_p = cache_root / "alt_em_report_rating.parquet"
    ths_p = cache_root / "text_ths_report.parquet"
    em = pd.read_parquet(em_p) if em_p.exists() else None
    ths = pd.read_parquet(ths_p) if ths_p.exists() else None

    panels = build_panels(cal_idx, codes, em=em, ths=ths, close_raw=close_raw)
    log.info("卖方分析师因子构建完成：%d 个面板", len(panels))
    common.write_family_panels(
        ds_dir, panels,
        family="analyst", set_name="analyst",
        labels=ANALYST_LABELS, close_adj=close_adj,
        clip=common.CLIP["RATIO"], resume=args.resume,
    )


if __name__ == "__main__":
    main()
