"""yqcore-focus-k8 生产持仓生成器（2026-11-10 建立）。

⚠️ 2026-12-05 起**纸面账户不再走本脚本**：账户 = 回测重放到最新日
（``scripts/live/paper_run.py``，与站内回测同一函数/成本/整手/周频 overlay）。
本脚本保留仅作「单期下单清单」的人工参考；它的收益口径（``市值/买入额``、零成本、
无现金拖累）与回测不可比，不要再用它报账户收益。

**输入** = 出榜链的 ``ranking_<ds>.csv``（solo 信号口径：882 ortho ·
``gbdt_mid13`` = h1:h5:h10:h20 = 2:1:1:2 秩平均），**输出** = 当期实际可下单
持仓（TopK + 每申万一级 ≤1 只 + 整手 100 股 + 指定资金）。

为什么需要它
------------
``scripts/pipelines/alla_daily_rank.py`` 的执行层只有两种产物：①
``picks``（top-frac + 分位缓冲带）②``--deliverable-k``（**无行业约束**的
可交易 TopN）。而 ``yqcore-focus-k8`` 的定义是
``SectorCappedBufferedTopKLongOnly``（参数取登记表 ``yqcore-focus-k8``）**+ 整手 100 股**
—— 两者都不在出榜链里（2026-11-10 复核：见
``reports/yqcore/README.md`` §未做项）。

本脚本把**回测用的同一个策略类**接到出榜链的排名上：不另写一套选股逻辑，
所以「回测口径」与「今日持仓」走同一条代码路径。

口径（与 ``evaluation.caliber.run_once`` 逐条对齐）
----------------------------------------------------------
- 信号日 T = 每月第一个交易日；**成交 T+1 开盘**（production profile）。
- 整手股数 ``trunc(w·capital/close_T/lot)·lot`` —— 与引擎
  ``backtest.engine._apply_lot_rounding`` **同式**：用 **T 收盘价**定量、
  T+1 开盘价成交（``run_once`` 的 ``price_panel=close_raw.ffill().shift(1)``
  正是这个语义，``shift(1)`` 是无前视的关键）。
- 可交易性取 ``ranking.tradable``（信号日停牌 / ST / 收盘封板 = 买不进），
  与回测的**回测执行口径**一致：回测不再预掩码信号，而是在 T+1 执行日按
  ``buyable/sellable`` 方向掩码单边约束；实盘在 T 日收盘后生成清单，拿不到
  T+1 的停牌/一字板状态，只能按 T 日筛 ⇒ 实盘比回测**更宽松**，
  T+1 开盘若停牌/封板需人工顺延到下一名。
- 缓冲带状态：登记值 ``exit_mult=1.0`` ⇒ 保留门槛 ``k·1.0`` = 建仓门槛 ``k``，
  **退化为无缓冲**（若登记表改成 >1，这里自动跟着变，无需改代码）；但上一期持仓
  仍要喂进去 —— 同行业撞车时「谁先占名额」
  依赖它（Rank 6 的旧仓会挤掉 Rank 3 的同行业新丁）。故用 ``seed_holdings``
  按 ``holdings_*.csv`` 时序链式传递，冷启动 = 空集（等价回测首期）。

用法::

    python -m scripts.live.solo_live --date 20261102 \
        --ranking reports/alla_daily_solo/ranking_20261102.csv \
        --capital 100000

产物落 ``reports/yqcore/live/``：``holdings_<ds>.csv``（含股数/金额）、
``orders_<ds>.csv``（仅「买什么、几股、限价参考」）。
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backtest.calendar import period_anchor  # noqa: E402
from config import Config  # noqa: E402
from strategy.cross_section import SectorCappedBufferedTopKLongOnly  # noqa: E402
from strategy.registry import get_tier  # noqa: E402

#: solo 档参数**真源**：``config/baselines.yaml`` 的 ``yqcore-focus-k8.execution``
#: （经 ``strategy.registry.tier_wiring`` 解析）。本文件不再写死 k / exit_mult /
#: max_per_sector —— 2026-11-12 消双真源，改口径只改登记表。
_SOLO_TIER = get_tier("yqcore-focus-k8")
_SOLO = _SOLO_TIER.params

#: 换期频率（= 登记表 ``rebalance_freq``）。期号由它 + 交易日历推导，
#: 不再用「账户最新一期」倒推（那等于把「上次做到哪」当成「这次该做哪」）。
PERIOD_FREQ = _SOLO_TIER.rebalance_freq

LIVE_DIR = ROOT / "reports" / "yqcore" / "live"


# ---------------------------------------------------------------------------
# 输入
# ---------------------------------------------------------------------------
def load_ranking(path: str | Path) -> pd.DataFrame:
    """读出榜链的 ``ranking_<ds>.csv``（index = 6 位代码）。"""
    df = pd.read_csv(Path(path), dtype={"code": str}, index_col="code")
    df.index = df.index.astype(str)
    for col in ("score", "pct_rank"):
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    if "tradable" in df.columns:
        df["tradable"] = df["tradable"].astype(str).str.lower().isin(
            ("true", "1", "1.0"))
    return df


def load_prices(cols: tuple[str, ...] = ("close",)) -> tuple[dict[str, pd.DataFrame],
                                                             pd.DatetimeIndex]:
    """从日线缓存取**未复权**价格宽表（date × code）+ 交易日历。"""
    fp = Path(str(Config.cache()["root"])) / "daily_all_a.parquet"
    px = pd.read_parquet(fp, columns=list(cols))
    dates = pd.to_datetime(px.index.get_level_values(0))
    px.index = pd.MultiIndex.from_arrays(
        [dates, px.index.get_level_values(1).astype(str)])
    out = {c: px[c].unstack(level=1) for c in cols}
    return out, pd.DatetimeIndex(dates.unique()).sort_values()


# ---------------------------------------------------------------------------
# 选股（复用回测策略类）
# ---------------------------------------------------------------------------
def refresh_tradable(ranking: pd.DataFrame,
                     date: pd.Timestamp) -> pd.Series:
    """用**信号日实时状态**重算可交易性，覆盖 ``ranking.csv`` 里可能过期的列。

    为什么需要（2026-11-10 事故）
    ---------------------------
    ``ranking.tradable`` 是出榜链在**出榜当时**算的。一旦状态表断更，那一列
    就永久停在旧口径上：本次状态表止于 10-22，11-02 的排名里 4 只 ST 全是
    ``tradable=True``，直接进持仓（Top10 里 5 只 ST）。持仓生成器如果只信
    这份 CSV，修好出榜链也救不回已经落盘的榜。

    这里直接调用出榜链同一个 ``signal_day_tradable``（同函数、同语义 ——
    状态表缺失日会降级为「日线涨跌停 + 最近可得 ST」），不另写判断。
    """
    from data.tradability import signal_day_tradable

    px, _ = load_prices(("close",))
    close_t = px["close"].reindex(columns=ranking.index)
    if date not in close_t.index:
        raise KeyError(f"日线缓存无信号日 {date.date()}，无法重算可交易性")
    one = pd.DataFrame([close_t.loc[date]], index=pd.DatetimeIndex([date]))
    return (signal_day_tradable(one, date)
            .reindex(ranking.index).fillna(False).astype(bool))


def solo_weights(ranking: pd.DataFrame, date: pd.Timestamp, k: int | None = None,
                 max_per_sector: int | None = None, prev: set | None = None,
                 gross_exposure: float | None = None,
                 min_holdings: int | None = None,
                 adv20: pd.Series | None = None,
                 min_adv: float = 0.0,
                 *,
                 mcap: pd.Series | None = None,
                 slow_score: pd.Series | None = None,
                 drop_mcap_pct: float = 0.0,
                 drop_slow_pct: float = 0.0,
                 size_tilt: float = 0.0,
                 dynamic_size_tilt: bool = False,
                 overlay_weight: float = 1.0) -> pd.Series:
    """solo 目标权重（等权，行业去重，缓冲带由 ``prev`` 驱动，支持 ``d3+s30+a15`` / ``dynA`` / 阶梯降仓）。

    ``k`` / ``max_per_sector`` / ``gross_exposure`` / ``min_holdings`` 缺省取登记表
    （``_SOLO``）；显式传入即覆盖（消融/敏感性分析/实盘硬风控用）。
    ``overlay_weight``（如 ``topping-guard`` 阶梯倍率 1.0/0.8/0.6）会乘到总仓位上；
    若开启 ``dynamic_size_tilt`` 且 ``overlay_weight < 1.0``，组合层市值旋钮自动归零。
    """
    from research.focus_portfolio import apply_focus_gates_and_tilt_day

    k = _SOLO["k"] if k is None else k
    max_per_sector = _SOLO["max_per_sector"] if max_per_sector is None else max_per_sector
    base_gross = (_SOLO.get("gross_exposure", 1.0)
                  if gross_exposure is None else float(gross_exposure))
    eff_gross = base_gross * float(overlay_weight)
    min_h = (_SOLO.get("min_holdings", 1)
             if min_holdings is None else int(min_holdings))
    scores = ranking["score"].dropna()
    if mcap is None and "mktcap" in ranking.columns:
        mcap = pd.to_numeric(ranking["mktcap"], errors="coerce")
    if drop_mcap_pct > 0 or drop_slow_pct > 0 or size_tilt > 0:
        scores = apply_focus_gates_and_tilt_day(
            scores, mcap=mcap, slow_score=slow_score,
            drop_mcap_pct=drop_mcap_pct, drop_slow_pct=drop_slow_pct,
            size_tilt=size_tilt, dynamic_size_tilt=dynamic_size_tilt,
            overlay_weight=overlay_weight,
        )
    if "tradable" in ranking.columns:
        scores = scores.where(ranking.loc[scores.index, "tradable"].fillna(False))
    if adv20 is not None and min_adv > 0:
        liq_ok = adv20.reindex(scores.index).fillna(0.0) >= float(min_adv)
        scores = scores.where(liq_ok)
    sector = (ranking["industry_l1"].reindex(scores.index).fillna("未知")
              .astype(str) if "industry_l1" in ranking.columns
              else pd.Series("未知", index=scores.index))
    sectors = pd.DataFrame([sector], index=pd.DatetimeIndex([date]))
    strat = SectorCappedBufferedTopKLongOnly(
        sectors, **{**_SOLO, "k": k, "max_per_sector": max_per_sector,
                    "gross_exposure": eff_gross, "min_holdings": min_h})
    strat.seed_holdings(prev or set())
    return strat.get_weights_at(date, scores)


def merge_tranche_holdings(tranche_frames: list[pd.DataFrame],
                           total_capital: float) -> pd.DataFrame:
    """合并多批次错峰子组合（E4b ``2sub``/``4sub``）为统一汇总持仓表。"""
    non_empty = [df for df in tranche_frames if df is not None and not df.empty]
    if not non_empty:
        return pd.DataFrame(columns=["name", "industry", "shares", "amount", "weight_actual", "n_tranches"])
    cat = pd.concat(non_empty, axis=0)
    cat.index = cat.index.astype(str)
    g = cat.groupby(level=0)
    out = pd.DataFrame({
        "name": g["name"].first() if "name" in cat.columns else "",
        "industry": g["industry"].first() if "industry" in cat.columns else "",
        "shares": g["shares"].sum().astype(int),
        "amount": g["amount"].sum().astype(float),
        "n_tranches": g.size().astype(int),
    })
    out["weight_actual"] = out["amount"] / float(total_capital) if total_capital > 0 else 0.0
    out.index.name = "code"
    return out.sort_values("amount", ascending=False)


def compute_adv20(date: pd.Timestamp, codes: pd.Index | list[str],
                  px_amount: pd.DataFrame | None = None) -> pd.Series:
    """截至信号日 ``date``（含）的滚动 20 日均成交额（单位：元，无前视）。"""
    if px_amount is None:
        px, _ = load_prices(("amount",))
        px_amount = px["amount"]
    sub = px_amount.loc[px_amount.index <= date].tail(20)
    return sub.reindex(columns=codes).mean(axis=0)


def build_risk_flags(codes: pd.Index | list[str], date: pd.Timestamp,
                     weight_target: pd.Series,
                     adv20_yuan: pd.Series | None = None,
                     cache_root: Path | None = None) -> pd.DataFrame:
    """为实盘候选持仓生成排雷体检列（PIT 安全，表缺失时优雅降级为 NaN/空）。

    返回 DataFrame(index=codes)，列：
    - ``adv20_wan``：截至信号日近 20 日均成交额（万元）；
    - ``pledge_pct``：近 365 日未解押/未解冻质押冻结占总股本比（%）；
    - ``unlock_30d_pct``：未来 30 个自然日内限售解禁占总股本比（%）；
    - ``risk_flags``：触发的告警标签（LOW_ADV / HEAVY_W / JUDICIAL_FREEZE / HIGH_PLEDGE / UNLOCK_30D）。
    """
    from data.financials import to_datetime_col

    idx = pd.Index(codes, dtype=str)
    out = pd.DataFrame(index=idx)
    out["adv20_wan"] = (adv20_yuan.reindex(idx) / 1e4
                        if adv20_yuan is not None else np.nan)
    out["pledge_pct"] = np.nan
    out["unlock_30d_pct"] = 0.0
    judicial = pd.Series(False, index=idx)

    croot = Path(cache_root) if cache_root is not None else Path(str(Config.cache()["root"]))

    # 1) 质押与司法冻结（严格 ann_date <= date，仅看未解冻记录）
    pf_path = croot / "equity_pledge_freeze.parquet"
    if pf_path.exists():
        try:
            pf = pd.read_parquet(
                pf_path,
                columns=["code", "ann_date", "IS_DISFROZEN",
                         "FREEZE_TYPE", "fro_shr_to_total_ratio"],
            )
            pf = pf[pf["code"].astype(str).isin(idx)].copy()
            if not pf.empty:
                pf["ann_dt"] = to_datetime_col(pf["ann_date"])
                lo = date - pd.Timedelta(days=365)
                pf = pf[(pf["ann_dt"] <= date) & (pf["ann_dt"] >= lo)]
                active = pf[pf["IS_DISFROZEN"].fillna(0).astype(float) != 1.0]
                if not active.empty:
                    rat = pd.to_numeric(active["fro_shr_to_total_ratio"], errors="coerce")
                    by_code = rat.groupby(active["code"].astype(str)).max()
                    out["pledge_pct"] = by_code.reindex(idx)
                    j_codes = set(active.loc[
                        pd.to_numeric(active["FREEZE_TYPE"], errors="coerce") == 2.0,
                        "code",
                    ].astype(str))
                    judicial = pd.Series([c in j_codes for c in idx], index=idx)
        except Exception:  # noqa: BLE001 - 体检列不阻断出单
            pass

    # 2) 未来 30 天限售解禁（解禁计划在 list_date 之前已知，属事前排雷）
    ul_path = croot / "equity_restricted.parquet"
    if ul_path.exists():
        try:
            ul = pd.read_parquet(ul_path, columns=["code", "list_date", "share_ratio"])
            ul = ul[ul["code"].astype(str).isin(idx)].copy()
            if not ul.empty:
                ul["ld"] = to_datetime_col(ul["list_date"])
                hi = date + pd.Timedelta(days=30)
                sub = ul[(ul["ld"] > date) & (ul["ld"] <= hi)]
                if not sub.empty:
                    sr = pd.to_numeric(sub["share_ratio"], errors="coerce").fillna(0.0)
                    out["unlock_30d_pct"] = sr.groupby(sub["code"].astype(str)).sum().reindex(idx).fillna(0.0)
        except Exception:  # noqa: BLE001
            pass

    flags = []
    wt = weight_target.reindex(idx).fillna(0.0)
    for c in idx:
        f = []
        adv = out.at[c, "adv20_wan"]
        if pd.notna(adv) and adv < 2000.0:
            f.append("LOW_ADV(<2000万)")
        if float(wt.at[c]) > 0.20 + 1e-9:
            f.append(f"HEAVY_W({wt.at[c]*100:.0f}%)")
        if bool(judicial.at[c]):
            f.append("JUDICIAL_FREEZE")
        pl = out.at[c, "pledge_pct"]
        if pd.notna(pl) and pl >= 15.0:
            f.append(f"HIGH_PLEDGE({pl:.1f}%)")
        ul_pct = out.at[c, "unlock_30d_pct"]
        if pd.notna(ul_pct) and ul_pct >= 5.0:
            f.append(f"UNLOCK_30D({ul_pct:.1f}%)")
        flags.append("; ".join(f))
    out["risk_flags"] = flags
    return out


def lot_sizing(weights: pd.Series, prices: pd.Series,
               capital: float, lot: int = 100) -> pd.DataFrame:
    """整手取整（``trunc`` 向零，与 ``_apply_lot_rounding`` 同式）。"""
    px = prices.reindex(weights.index).astype(float)
    out = pd.DataFrame({"weight_target": weights})
    out["price_ref"] = px
    ok = np.isfinite(px.to_numpy()) & (px.to_numpy() > 0)
    shares = np.zeros(len(out))
    w = weights.to_numpy()
    shares[ok] = np.trunc(w[ok] * capital / px.to_numpy()[ok] / lot) * lot
    out["shares"] = shares.astype(int)
    out["amount"] = (out["shares"] * px).to_numpy()
    gross = float(w.sum())
    out["weight_actual"] = (out["amount"] / capital).to_numpy()
    out.attrs["invest"] = float(out["amount"].sum() / capital)
    out.attrs["gross_target"] = gross
    return out


# ---------------------------------------------------------------------------
# 时序状态
# ---------------------------------------------------------------------------
def load_prev_holdings(live_dir: Path, before: pd.Timestamp) -> tuple[set, str]:
    """读**严格早于** ``before`` 的最近一期持仓（无则空集 = 冷启动）。"""
    ds = before.strftime("%Y%m%d")
    cands = sorted((p for p in live_dir.glob("holdings_*.csv")
                    if p.stem.rsplit("_", 1)[-1].isdigit()
                    and p.stem.rsplit("_", 1)[-1] < ds),
                   key=lambda p: p.stem.rsplit("_", 1)[-1])
    if not cands:
        return set(), ""
    df = pd.read_csv(cands[-1], dtype={"code": str}, index_col="code")
    return set(df.index.astype(str)), cands[-1].name


def _ranking_for(date: str) -> Path:
    """按信号日找 solo 链出榜产物（``reports/alla_daily_solo*/ranking_<ds>.csv``）。"""
    hit = [d / f"ranking_{date}.csv"
           for d in sorted((ROOT / "reports").glob("alla_daily_solo*"))
           if (d / f"ranking_{date}.csv").exists()]
    if not hit:
        raise SystemExit(
            f"本期信号日 {date} 的 solo 榜未出（reports/alla_daily_solo*/ranking_{date}.csv）。\n"
            "先跑出榜链（`python -m scripts.pipelines.alla_daily_rank` 缺省一次产 _defv+_solo），"
            "或显式传 --ranking")
    return max(hit, key=lambda p: p.stat().st_mtime)


def _latest_tranche_holdings(tranche_dir: Path, up_to_ds: str) -> pd.DataFrame | None:
    """取某批次目录中 ``<= up_to_ds`` 的最新一期持仓表。"""
    if not tranche_dir.exists():
        return None
    cands = sorted(
        (p for p in tranche_dir.glob("holdings_*.csv")
         if p.stem.rsplit("_", 1)[-1].isdigit()
         and p.stem.rsplit("_", 1)[-1] <= up_to_ds),
        key=lambda p: p.stem.rsplit("_", 1)[-1],
    )
    if not cands:
        return None
    return pd.read_csv(cands[-1], dtype={"code": str}, index_col="code")


def main() -> None:
    from research.focus_portfolio import (
        DEFAULT_DROP_MCAP_PCT,
        DEFAULT_DROP_SLOW_PCT,
        DEFAULT_SIZE_TILT,
        load_live_slow_score_day,
    )

    ap = argparse.ArgumentParser(description="yqcore-focus-k8 生产持仓生成器")
    ap.add_argument("--ranking", default=None,
                    help="出的榜 ranking_<ds>.csv（缺省=按信号日在 solo 链产物里找）")
    ap.add_argument("--date", default=None,
                    help="信号日 YYYYMMDD（缺省=当期：本月首个交易日。当期持仓已存在即只重估，"
                        "不存在则建仓）")
    ap.add_argument("--capital", type=float, default=100000.0, help="总资金（元）")
    ap.add_argument("--k", type=int, default=_SOLO["k"],
                    help=f"目标只数（缺省 = 登记表 {_SOLO['k']}）")
    ap.add_argument("--max-per-sector", type=int, default=_SOLO["max_per_sector"],
                    help=f"每申万一级最多几只（缺省 = 登记表 {_SOLO['max_per_sector']}）")
    ap.add_argument("--gross", type=float, default=None,
                    help="目标总仓位 0~1（缺省 = 登记表 1.0）。**风险档位旋钮**："
                         "0.75 = 只投 75%%、余下留现金")
    ap.add_argument("--overlay", default="topping-guard",
                    help="组合层过热降仓 overlay（缺省 topping-guard 阶梯 0.80/0.60；传空串关闭）")
    ap.add_argument("--drop-mcap-pct", type=float, default=DEFAULT_DROP_MCAP_PCT,
                    help=f"E4a 壳股地板：剔除市值截面后 X 分位（缺省 {DEFAULT_DROP_MCAP_PCT}）")
    ap.add_argument("--drop-slow-pct", type=float, default=DEFAULT_DROP_SLOW_PCT,
                    help=f"E3 基本面底线：剔除干净 B 族慢分后 X 分位（缺省 {DEFAULT_DROP_SLOW_PCT}）")
    ap.add_argument("--size-tilt", type=float, default=DEFAULT_SIZE_TILT,
                    help=f"组合层显式市值旋钮 α（缺省 {DEFAULT_SIZE_TILT}；0=关）")
    ap.add_argument("--dynamic-size-tilt", action="store_true",
                    help="可选 dynA：过热降仓周（overlay<1.0）自动将 size-tilt 降至 0")
    ap.add_argument("--n-tranches", type=int, choices=(1, 2, 4), default=1,
                    help="E4b 错峰子组合批次数（1=单批次，2=半月双批，4=周度四批）")
    ap.add_argument("--tranche", type=int, default=0,
                    help="当前调仓的批次编号（0..n-tranches-1，仅 n-tranches>1 生效）")
    ap.add_argument("--min-holdings", type=int, default=None,
                    help="单票权重上限分母（缺省 = 登记表；设 5 即单票恒 ≤20%%，不足留现金）")
    ap.add_argument("--min-adv-wan", type=float, default=0.0,
                    help="流动性地板：剔除近 20 日均成交额低于此值（万元）的股票（缺省 0 = 仅告警不剔除）")
    ap.add_argument("--lot", type=int, default=100, help="最小交易单位")
    ap.add_argument("--prev", default=None,
                    help="显式指定上期持仓 CSV（缺省 = 自动取最近一期）")
    ap.add_argument("--exec-date", default=None,
                    help="成交日（缺省 = 信号日的下一个交易日，T+1 开盘）")
    ap.add_argument("--mark-date", default=None,
                    help="估值日（缺省 = 缓存最新交易日）：填了才算浮盈")
    ap.add_argument("--out-dir", default=None, help="产物目录（缺省 reports/yqcore/live）")
    ap.add_argument("--no-refresh-tradable", action="store_true",
                    help="沿用 ranking.csv 的 tradable 列（默认改为信号日实时重算）")
    args = ap.parse_args()

    if not (0 <= args.tranche < args.n_tranches):
        ap.error(f"--tranche={args.tranche} 必须落在 0..{args.n_tranches - 1}")

    root_out = Path(args.out_dir) if args.out_dir else LIVE_DIR
    out_dir = (root_out / f"tranche_{args.tranche}" if args.n_tranches > 1 else root_out)
    out_dir.mkdir(parents=True, exist_ok=True)
    tranche_capital = float(args.capital) / float(args.n_tranches)

    # 期号 = 日历函数（与出榜共用 period_anchor）。月中 → 本月首日仅重估；
    # 月初首日 → 今天，holdings_ 不存在则自动建仓。
    date_s = args.date or period_anchor(
        load_prices(("close",))[1], pd.Timestamp.today(), PERIOD_FREQ).strftime("%Y%m%d")
    rank_p = Path(args.ranking) if args.ranking else _ranking_for(date_s)
    date = pd.Timestamp(date_s)
    print(f"信号日 {date_s} · 榜单 {rank_p}"
          + (f" · 批次 {args.tranche + 1}/{args.n_tranches}（单批资金 {tranche_capital:,.0f}）"
             if args.n_tranches > 1 else ""))

    ranking = load_ranking(rank_p)
    traded = {"refreshed": False}
    if not args.no_refresh_tradable:
        new_ok = refresh_tradable(ranking, date)
        old_ok = (ranking["tradable"].astype(bool) if "tradable" in ranking.columns
                  else pd.Series(True, index=ranking.index))
        flipped = old_ok & ~new_ok
        ranking["tradable"] = new_ok
        traded = {"refreshed": True,
                  "n_now_blocked": int((~new_ok).sum()),
                  "n_flipped": int(flipped.sum()),
                  "flipped_codes": ranking.index[flipped].tolist()}
        if int(flipped.sum()):
            print(f"可交易性重算：{int(flipped.sum())} 只由「可交易」翻为「不可交易」")
    if args.prev:
        prev = set(pd.read_csv(args.prev, dtype={"code": str},
                               index_col="code").index.astype(str))
        prev_src = Path(args.prev).name
    else:
        prev, prev_src = load_prev_holdings(out_dir, date)

    px, tdays = load_prices(("open", "close", "amount"))
    later = tdays[tdays > date]
    exec_d = pd.Timestamp(args.exec_date) if args.exec_date else (
        later[0] if len(later) else pd.NaT)
    mark_d = pd.Timestamp(args.mark_date) if args.mark_date else tdays[-1]

    # 组合层过热降仓 PIT 倍率（按执行日查询，周五收盘 → 下周一自动推进一期）
    ov_weight, ov_period = 1.0, None
    if args.overlay:
        from research.topping_overlay import live_weight
        ov_weight, ov_period = live_weight(exec_d if pd.notna(exec_d) else date,
                                           overlay_id=args.overlay)
        print(f"过热降仓 overlay({args.overlay}): 倍率 {ov_weight:.2f}（期次 {ov_period}）"
              + (" · dynA 触发 α→0" if (args.dynamic_size_tilt and ov_weight < 1.0) else ""))

    slow_day = (load_live_slow_score_day(date, ranking.index)
                if args.drop_slow_pct > 0 else None)
    adv20_all = compute_adv20(date, ranking.index, px_amount=px["amount"])
    weights = solo_weights(ranking, date, k=args.k,
                           max_per_sector=args.max_per_sector, prev=prev,
                           gross_exposure=args.gross,
                           min_holdings=args.min_holdings,
                           adv20=adv20_all,
                           min_adv=args.min_adv_wan * 1e4,
                           slow_score=slow_day,
                           drop_mcap_pct=args.drop_mcap_pct,
                           drop_slow_pct=args.drop_slow_pct,
                           size_tilt=args.size_tilt,
                           dynamic_size_tilt=args.dynamic_size_tilt,
                           overlay_weight=ov_weight)
    close_t = px["close"].loc[date]
    sized = lot_sizing(weights, close_t, tranche_capital, lot=args.lot)

    if pd.notna(exec_d) and exec_d in px["open"].index:
        fill = px["open"].loc[exec_d].reindex(sized.index)
    else:
        fill = pd.Series(np.nan, index=sized.index)
    last = px["close"].loc[mark_d].reindex(sized.index) if mark_d in px["close"].index \
        else pd.Series(np.nan, index=sized.index)
    sized["open_exec"] = fill
    sized["cost"] = sized["shares"] * fill
    sized["last_close"] = last
    sized["mv"] = sized["shares"] * last
    sized["ret_since_exec"] = last / fill - 1.0
    sized["pnl"] = sized["mv"] - sized["cost"]

    hold = ranking.reindex(sized.index)
    sized["rank"] = hold["rank"] if "rank" in hold.columns else np.nan
    sized["name"] = hold["name"] if "name" in hold.columns else ""
    sized["industry"] = hold["industry_l1"] if "industry_l1" in hold.columns else ""
    rf = build_risk_flags(sized.index, date, sized["weight_target"], adv20_yuan=adv20_all)
    for c in ("adv20_wan", "pledge_pct", "unlock_30d_pct", "risk_flags"):
        sized[c] = rf[c]
    sized = sized.sort_values("weight_target", ascending=False)

    ds = date.strftime("%Y%m%d")
    hpath = out_dir / f"holdings_{ds}.csv"
    sized.index.name = "code"
    cols = ["rank", "name", "industry", "weight_target", "price_ref",
            "shares", "amount", "weight_actual", "open_exec", "cost",
            "last_close", "mv", "ret_since_exec", "pnl",
            "adv20_wan", "pledge_pct", "unlock_30d_pct", "risk_flags"]
    sized[cols].to_csv(hpath, encoding="utf-8-sig")
    sized[cols].to_csv(out_dir / f"orders_{ds}.csv", encoding="utf-8-sig")

    combined_path = None
    if args.n_tranches > 1:
        frames = [
            _latest_tranche_holdings(root_out / f"tranche_{t}", ds)
            for t in range(args.n_tranches)
        ]
        comb = merge_tranche_holdings(frames, float(args.capital))
        combined_path = root_out / f"holdings_combined_{ds}.csv"
        comb.to_csv(combined_path, encoding="utf-8-sig")

    spend = float(sized["cost"].sum())
    mv = float(sized["mv"].sum())
    flagged = {c: str(v) for c, v in sized["risk_flags"].items() if v}
    meta = {
        "signal_date": ds,
        "exec_date": None if pd.isna(exec_d) else str(exec_d.date()),
        "mark_date": str(mark_d.date()),
        "capital": tranche_capital,
        "total_capital": float(args.capital),
        "n_tranches": args.n_tranches,
        "tranche": args.tranche,
        "k": args.k,
        "max_per_sector": args.max_per_sector,
        "min_holdings": args.min_holdings,
        "min_adv_wan": args.min_adv_wan,
        "overlay": args.overlay or None,
        "overlay_weight": ov_weight,
        "overlay_period": None if ov_period is None else str(ov_period),
        "drop_mcap_pct": args.drop_mcap_pct,
        "drop_slow_pct": args.drop_slow_pct,
        "size_tilt": args.size_tilt,
        "dynamic_size_tilt": bool(args.dynamic_size_tilt),
        "lot": args.lot,
        "n_holdings": int(len(sized)),
        "cash_ratio": round(1.0 - spend / tranche_capital, 6),
        "portfolio_ret": round(mv / spend - 1.0, 6) if spend > 0 else None,
        "prev_source": prev_src,
        "prev_n": len(prev),
        "ranking": str(rank_p),
        "tradable": traded,
        "risk_alerts": flagged,
    }
    (out_dir / f"meta_{ds}.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"信号日 {ds} → 成交 {meta['exec_date']}（T+1 开盘）| 估值 {meta['mark_date']}")
    print(f"资金 {tranche_capital:,.0f} | 目标 {args.k} 只 | 实持 {len(sized)} 只 "
          f"| 投入 {spend:,.0f}（{spend / tranche_capital * 100:.2f}%）"
          f"| 持仓市值 {mv:,.0f}（组合 {meta['portfolio_ret'] * 100:+.2f}%）"
          if meta["portfolio_ret"] is not None else
          f"资金 {tranche_capital:,.0f} | 目标 {args.k} 只 | 实持 {len(sized)} 只")
    print(f"上期持仓 ← {prev_src or '无（冷启动）'}（{len(prev)} 只）")
    if flagged:
        print(f"⚠️ 排雷告警（{len(flagged)} 只）：{flagged}")
    show = sized[cols].copy()
    for c in ("weight_target", "weight_actual", "ret_since_exec"):
        show[c] = (show[c] * 100).round(2)
    for c in ("amount", "cost", "mv", "pnl", "adv20_wan"):
        show[c] = show[c].round(0)
    for c in ("pledge_pct", "unlock_30d_pct"):
        show[c] = show[c].round(1)
    print(show.to_string())
    print(f"\n产物: {hpath}")
    if combined_path is not None:
        print(f"多批次汇总: {combined_path}")


if __name__ == "__main__":
    main()
