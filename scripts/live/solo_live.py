"""yqcore-focus-k8 生产持仓生成器（2026-11-10 建立）。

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

from config import Config  # noqa: E402
from strategy.cross_section import SectorCappedBufferedTopKLongOnly  # noqa: E402
from strategy.registry import get_tier  # noqa: E402

#: solo 档参数**真源**：``config/baselines.yaml`` 的 ``yqcore-focus-k8.execution``
#: （经 ``strategy.registry.tier_wiring`` 解析）。本文件不再写死 k / exit_mult /
#: max_per_sector —— 2026-11-12 消双真源，改口径只改登记表。
_SOLO = get_tier("yqcore-focus-k8").params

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
                 min_adv: float = 0.0) -> pd.Series:
    """solo 目标权重（等权，行业去重，缓冲带由 ``prev`` 驱动）。

    ``k`` / ``max_per_sector`` / ``gross_exposure`` / ``min_holdings`` 缺省取登记表
    （``_SOLO``）；显式传入即覆盖（消融/敏感性分析/实盘硬风控用）。
    ``adv20``（信号日滚动 20 日均成交额，单位元）与 ``min_adv > 0`` 同时传入时，
    在选股前过滤掉低于流动性地板的股票（无前视）。
    """
    k = _SOLO["k"] if k is None else k
    max_per_sector = _SOLO["max_per_sector"] if max_per_sector is None else max_per_sector
    gross_exposure = (_SOLO.get("gross_exposure", 1.0)
                      if gross_exposure is None else gross_exposure)
    min_h = (_SOLO.get("min_holdings", 1)
             if min_holdings is None else int(min_holdings))
    scores = ranking["score"].dropna()
    if "tradable" in ranking.columns:
        scores = scores.where(ranking.loc[scores.index, "tradable"].fillna(False))
    if adv20 is not None and min_adv > 0:
        liq_ok = adv20.reindex(scores.index).fillna(0.0) >= float(min_adv)
        scores = scores.where(liq_ok)
    sector = (ranking["industry_l1"].reindex(scores.index).fillna("未知")
              .astype(str) if "industry_l1" in ranking.columns
              else pd.Series("未知", index=scores.index))
    sectors = pd.DataFrame([sector], index=pd.DatetimeIndex([date]))
    # 整套用登记参数构造（含 min_sectors）：live 与回测必须同一条代码路径。
    # min_sectors 在 k=8 上 93 期从未触发（见 registry notes），故与不传时逐位相同。
    strat = SectorCappedBufferedTopKLongOnly(
        sectors, **{**_SOLO, "k": k, "max_per_sector": max_per_sector,
                    "gross_exposure": gross_exposure, "min_holdings": min_h})
    strat.seed_holdings(prev or set())
    return strat.get_weights_at(date, scores)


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


# ---------------------------------------------------------------------------
def _latest_period(out_dir: Path) -> str:
    """当前纸面账户的信号日 = ``live/`` 里最新一期 ``holdings_<ds>.csv``。"""
    ds = [p.stem.split("_")[-1] for p in out_dir.glob("holdings_*.csv")]
    ds = [s for s in ds if s.isdigit() and len(s) == 8]
    if not ds:
        raise SystemExit(f"{out_dir} 里没有 holdings_*.csv；先开立一期账户或显式传 --date")
    return max(ds)


def _ranking_for(date: str) -> Path:
    """按信号日找 solo 链出榜产物（``reports/alla_daily_solo*/ranking_<ds>.csv``）。"""
    hit = [d / f"ranking_{date}.csv"
           for d in sorted((ROOT / "reports").glob("alla_daily_solo*"))
           if (d / f"ranking_{date}.csv").exists()]
    if not hit:
        raise SystemExit(f"找不到 solo 链 ranking_{date}.csv；先跑出榜或显式传 --ranking")
    return max(hit, key=lambda p: p.stat().st_mtime)


def main() -> None:
    ap = argparse.ArgumentParser(description="yqcore-focus-k8 生产持仓生成器")
    ap.add_argument("--ranking", default=None,
                    help="出的榜 ranking_<ds>.csv（缺省=按信号日在 solo 链产物里找）")
    ap.add_argument("--date", default=None,
                    help="信号日 YYYYMMDD（缺省=当前账户最新一期，即日更只重估不换仓）")
    ap.add_argument("--capital", type=float, default=100000.0, help="资金（元）")
    ap.add_argument("--k", type=int, default=_SOLO["k"],
                    help=f"目标只数（缺省 = 登记表 {_SOLO['k']}）")
    ap.add_argument("--max-per-sector", type=int, default=_SOLO["max_per_sector"],
                    help=f"每申万一级最多几只（缺省 = 登记表 {_SOLO['max_per_sector']}）")
    ap.add_argument("--gross", type=float, default=None,
                    help="目标总仓位 0~1（缺省 = 登记表 1.0）。**风险档位旋钮**："
                         "0.75 = 只投 75%%、余下留现金。"
                         "不要用 --capital 减半代替 —— 策略权重恒归一到满仓，"
                         "减资金只影响整手颗粒度，不降敞口")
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

    out_dir = Path(args.out_dir) if args.out_dir else LIVE_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    date_s = args.date or _latest_period(out_dir)
    rank_p = Path(args.ranking) if args.ranking else _ranking_for(date_s)
    date = pd.Timestamp(date_s)
    print(f"信号日 {date_s} · 榜单 {rank_p}")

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
    adv20_all = compute_adv20(date, ranking.index, px_amount=px["amount"])
    weights = solo_weights(ranking, date, k=args.k,
                           max_per_sector=args.max_per_sector, prev=prev,
                           gross_exposure=args.gross,
                           min_holdings=args.min_holdings,
                           adv20=adv20_all,
                           min_adv=args.min_adv_wan * 1e4)
    close_t = px["close"].loc[date]
    sized = lot_sizing(weights, close_t, args.capital, lot=args.lot)

    # 成交日 = 信号日的下一个交易日；估值日 = 缓存最新交易日（可覆盖）
    later = tdays[tdays > date]
    exec_d = pd.Timestamp(args.exec_date) if args.exec_date else (
        later[0] if len(later) else pd.NaT)
    mark_d = pd.Timestamp(args.mark_date) if args.mark_date else tdays[-1]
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

    spend = float(sized["cost"].sum())
    mv = float(sized["mv"].sum())
    flagged = {c: str(v) for c, v in sized["risk_flags"].items() if v}
    meta = {
        "signal_date": ds,
        "exec_date": None if pd.isna(exec_d) else str(exec_d.date()),
        "mark_date": str(mark_d.date()),
        "capital": args.capital,
        "k": args.k,
        "max_per_sector": args.max_per_sector,
        "min_holdings": args.min_holdings,
        "min_adv_wan": args.min_adv_wan,
        "lot": args.lot,
        "n_holdings": int(len(sized)),
        "cash_ratio": round(1.0 - spend / args.capital, 6),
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
    print(f"资金 {args.capital:,.0f} | 目标 {args.k} 只 | 实持 {len(sized)} 只 "
          f"| 投入 {spend:,.0f}（{spend / args.capital * 100:.2f}%）"
          f"| 持仓市值 {mv:,.0f}（组合 {meta['portfolio_ret'] * 100:+.2f}%）")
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


if __name__ == "__main__":
    main()
