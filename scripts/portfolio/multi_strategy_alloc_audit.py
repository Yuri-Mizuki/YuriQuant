"""多策略账户层资金配比审计（2026-12-14）：
把现役三条已收口生产策略放到统一共同窗口（2020-01 ~ 最新）下做真实组合审计：
  1. yqcore（breadth / k15 / k8，来自 reports/yqcore/nav_native.csv，已含 topping-guard + 511260 停泊）；
  2. etf_monthly（5 相位真实 PaperLedger 等权均值净值，已含 511260+518880 MA200 + 去 dead buffer）；
  3. inc_pure（400 万固定本金 NAV 计仓 + 单笔 10% 上限真实账本，含全实盘闸门与 27bp 往返成本）。

输出：
  - 全段相关性矩阵 + 下跌日尾部相关性（验证谁是真正的风险分散腿）；
  - 单策略、两腿、三腿配比方案的季度再平衡绩效（全段 + 2020-2022 / 2023-2026 + 逐年收益）；
  - 产物落 reports/multi_strategy_alloc_audit/。
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backtest import calendar as CAL  # noqa: E402
from backtest.costs import TransactionCosts  # noqa: E402
from backtest.paper_ledger import PaperLedger  # noqa: E402
from data.cache import DataCache  # noqa: E402
from data.datasource import create_datasource  # noqa: E402
from research.etf_contest_spec import FINAL as ETF_SPEC_FINAL  # noqa: E402
from research.etf_contest_spec import PROFILES  # noqa: E402
from research.etf_rotation_engine import (  # noqa: E402
    WARMUP_BEGIN,
    build_panels,
    load_bundle,
    run_variant,
)
from research.etf_rotation_panels import (  # noqa: E402
    BOND,
    DEF_TREND_MA,
    GOLD,
    build_extra_panels,
    defense_level,
    level_from_returns,
)
from scripts.portfolio.inc_pure_ledger_audit import (  # noqa: E402
    load_live_aux,
    simulate_fixed_capital_ledger,
)
from stats.perf import annual_return, max_drawdown, sharpe_ratio  # noqa: E402
from strategy import event_driven as evd  # noqa: E402

OUT_DIR = ROOT / "reports" / "multi_strategy_alloc_audit"
START_TS = pd.Timestamp("2020-01-01")
REBAL_COST_ONE_WAY = 0.0010  # 跨策略季度再平衡摩擦（10bp 单边保守估计）


def load_yqcore_returns() -> pd.DataFrame:
    """读取 yqcore 三档现行生产净值（含 topping-guard + 511260 停泊）。"""
    p = ROOT / "reports" / "yqcore" / "nav_native.csv"
    df = pd.read_csv(p, parse_dates=["date"]).set_index("date").sort_index()
    rename = {
        "yqcore-breadth": "breadth",
        "yqcore-focus-k15": "k15",
        "yqcore-focus-k8": "k8",
    }
    df = df.rename(columns=rename)
    cols = [c for c in ("breadth", "k15", "k8") if c in df.columns]
    return df[cols].pct_change().dropna(how="all")


def load_etf_monthly_5phase_return() -> pd.Series:
    """现算现行 etf_monthly（511260+518880 MA200，纯月频 Top3）5 相位 PaperLedger 均值日收益。"""
    cache = DataCache(create_datasource())
    bundle = load_bundle(cache, WARMUP_BEGIN, None)
    uni, close, amount, _bench = bundle
    raw = cache.read_daily("etf")
    rc = raw["close"].unstack("code").reindex(index=close.index, columns=close.columns)
    ro = raw["open"].unstack("code").reindex(index=close.index, columns=close.columns)
    open_adj = (ro * (close / rc)).astype(float)
    panels = build_extra_panels(close, build_panels(close, amount, uni.load_list_day()), rc)

    spec = dict(PROFILES["monthly"])
    def_ret = defense_level(close, trend_ma=DEF_TREND_MA)
    ex = pd.DataFrame({"DEF": level_from_returns(def_ret)})
    idx_sub = close.loc[START_TS:].index
    tdays = idx_sub

    g = close[GOLD]
    gold_on = (g > g.rolling(DEF_TREND_MA).mean()).fillna(True)
    costs = TransactionCosts(
        commission_rate=float(ETF_SPEC_FINAL["commission_bp"]) / 1e4,
        commission_min=0.0,
        stamp_duty=0.0,
        slippage_bp=float(ETF_SPEC_FINAL["slippage_bp"]),
    )

    phase_rets = []
    for p in range(5):
        sig_days = list(CAL.rebalance_days(idx_sub, "M", phase=p))
        res_sig = run_variant(
            bundle, panels, spec, 20200101, None,
            extra_close=ex, rebalance_days=set(sig_days), execution_shift=False,
        )
        w_hist = res_sig["weights"]
        targets: dict[pd.Timestamp, dict[str, float]] = {}
        for d in sig_days:
            if d not in w_hist.index:
                continue
            raw_w = w_hist.loc[d]
            raw_w = raw_w[raw_w > 1e-9].copy()
            if raw_w.empty:
                raw_w = pd.Series({"DEF": 1.0})
            tw: dict[str, float] = {}
            for c, wv in raw_w.items():
                if c in ("DEF", "CASH"):
                    if bool(gold_on.loc[d]):
                        tw[BOND] = tw.get(BOND, 0.0) + float(wv) * 0.5
                        tw[GOLD] = tw.get(GOLD, 0.0) + float(wv) * 0.5
                    else:
                        tw[BOND] = tw.get(BOND, 0.0) + float(wv)
                else:
                    tw[str(c)] = tw.get(str(c), 0.0) + float(wv)
            targets[d] = {k: v for k, v in tw.items() if v > 1e-9}

        ledger = PaperLedger(tier=f"etf_p{p+1}", initial_capital=10_000_000.0, lot_size=100)
        for i, d in enumerate(tdays):
            ts = pd.Timestamp(d)
            tw = targets.get(ts)
            nxt = pd.Timestamp(tdays[i + 1]) if i + 1 < len(tdays) else None
            ledger.advance_day(
                ts, open_row=open_adj.loc[ts], close_row=close.loc[ts],
                costs=costs, trigger_rebalance=(tw is not None),
                target_weights_override=tw, next_trading_day=nxt,
            )
        eq = ledger.equity_frame()
        s = pd.Series(eq["nav"].astype(float).values, index=pd.DatetimeIndex(eq["date"]))
        phase_rets.append(s.pct_change().fillna(0.0))

    return pd.concat(phase_rets, axis=1).mean(axis=1).rename("etf_monthly")


def load_inc_pure_ledger_return() -> pd.Series:
    """现算现行 inc_pure 生产账本（400 万、NAV 计仓、单笔 10% 上限、全实盘闸门）日收益。"""
    env = evd.load_base()
    cal = env["cal"]
    ev = evd.inc_pure_events(cal)
    ev_codes = sorted(set(ev["code"]) & set(env["close"].columns))
    aux = load_live_aux(cal, ev_codes)
    res = simulate_fixed_capital_ledger(
        ev, env, aux,
        initial_capital=4_000_000.0,
        hold=20,
        max_open=30,
        max_single_pct=0.10,
        sizing_base="nav",
    )
    return res["dr"].rename("inc_pure")


def simulate_blend(
    rets: pd.DataFrame,
    weights: dict[str, float],
    rebal_freq: str = "Q",
    cost_one_way: float = REBAL_COST_ONE_WAY,
) -> pd.Series:
    """按给定目标权重与再平衡频率（Q 季度 / M 月度）模拟真实漂移与再平衡扣费。"""
    cols = list(weights.keys())
    w_tgt = np.array([weights[c] for c in cols], dtype=float)
    w_tgt = w_tgt / w_tgt.sum()
    r_mat = rets[cols].fillna(0.0).to_numpy(dtype=float)
    idx = rets.index
    n = len(idx)

    # 识别季度/月度首交易日作为再平衡日
    if rebal_freq == "Q":
        periods = idx.to_period("Q")
    else:
        periods = idx.to_period("M")
    is_rebal = np.zeros(n, dtype=bool)
    for i in range(1, n):
        if periods[i] != periods[i - 1]:
            is_rebal[i] = True

    w_cur = w_tgt.copy()
    port_r = np.zeros(n, dtype=float)
    for i in range(n):
        fee = 0.0
        if is_rebal[i]:
            turnover = float(np.abs(w_tgt - w_cur).sum())  # 双边换手
            fee = turnover * cost_one_way
            w_cur = w_tgt.copy()
        gross = float(np.dot(w_cur, r_mat[i]))
        port_r[i] = gross - fee
        # 权重随当日收益自然漂移
        grown = w_cur * (1.0 + r_mat[i])
        tot = float(grown.sum())
        if tot > 1e-12:
            w_cur = grown / tot
    return pd.Series(port_r, index=idx)


def summarize_series(s: pd.Series) -> dict:
    def _m(sub: pd.Series) -> dict:
        ann = float(annual_return(sub))
        sr = float(sharpe_ratio(sub))
        mdd = float(abs(max_drawdown(sub)))
        vol = float(sub.std() * np.sqrt(252.0))
        return {"ann": ann, "vol": vol, "sr": sr, "mdd": mdd, "calmar": ann / max(mdd, 1e-9)}

    full = _m(s)
    s1 = _m(s.loc[:"2022-12-31"])
    s2 = _m(s.loc["2023-01-01":])
    yr = (1.0 + s).groupby(s.index.year).prod() - 1.0
    return {
        "ann": round(full["ann"] * 100, 2),
        "vol": round(full["vol"] * 100, 2),
        "sr": round(full["sr"], 3),
        "mdd": round(full["mdd"] * 100, 2),
        "calmar": round(full["calmar"], 3),
        "s1_ann": round(s1["ann"] * 100, 2),
        "s1_sr": round(s1["sr"], 3),
        "s2_ann": round(s2["ann"] * 100, 2),
        "s2_sr": round(s2["sr"], 3),
        "worst_yr": round(float(yr.min()) * 100, 2),
        "pos_yrs": f"{int((yr > 0).sum())}/{len(yr)}",
        "yearly": {str(int(y)): round(float(v) * 100, 2) for y, v in yr.items()},
    }


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print("[1/3] 装载三条生产策略日收益序列...", flush=True)
    yq = load_yqcore_returns()
    etf = load_etf_monthly_5phase_return()
    inc = load_inc_pure_ledger_return()

    df = yq.join(etf, how="inner").join(inc, how="inner").loc[START_TS:].dropna()
    print(f"      共同对齐窗口：{df.index[0].date()} ~ {df.index[-1].date()}（{len(df)} 交易日）", flush=True)

    # 1. 相关性矩阵（全段 + 股票下跌日尾部相关性）
    print("\n[2/3] 相关性矩阵（全段 vs k15 下跌日尾部）...", flush=True)
    corr_full = df.corr().round(3)
    down_days = df["k15"] < -0.01
    corr_tail = df.loc[down_days].corr().round(3)
    print("全段日收益相关：")
    print(corr_full.to_string())
    print(f"\nk15 单日跌幅 >1% 时（{int(down_days.sum())} 日）的尾部相关：")
    print(corr_tail.to_string())
    corr_full.to_csv(OUT_DIR / "corr_full.csv")
    corr_tail.to_csv(OUT_DIR / "corr_tail_down1pct.csv")

    # 2. 账户配比方案扫描（季度再平衡 + 10bp 单边摩擦）
    print("\n[3/3] 多策略账户配比方案对比（季度再平衡，10bp 摩擦）...", flush=True)
    portfolios = [
        # 单腿对照
        ("单腿_k15 (集中档)", {"k15": 1.0}),
        ("单腿_breadth (广度档)", {"breadth": 1.0}),
        ("单腿_k8 (小资金档)", {"k8": 1.0}),
        ("单腿_etf_monthly (多资产)", {"etf_monthly": 1.0}),
        ("单腿_inc_pure (事件驱动)", {"inc_pure": 1.0}),
        # 两腿配比（k15 + ETF）
        ("两腿_k15_80 + etf_20", {"k15": 0.80, "etf_monthly": 0.20}),
        ("两腿_k15_70 + etf_30", {"k15": 0.70, "etf_monthly": 0.30}),
        ("两腿_k15_60 + etf_40", {"k15": 0.60, "etf_monthly": 0.40}),
        ("两腿_k15_50 + etf_50", {"k15": 0.50, "etf_monthly": 0.50}),
        ("两腿_k15_40 + etf_60", {"k15": 0.40, "etf_monthly": 0.60}),
        # 两腿配比（breadth + ETF）
        ("两腿_breadth_60 + etf_40", {"breadth": 0.60, "etf_monthly": 0.40}),
        ("两腿_breadth_50 + etf_50", {"breadth": 0.50, "etf_monthly": 0.50}),
        # 三腿配比（k15 + ETF + inc_pure）
        ("三腿_k15_55 + etf_35 + inc_10", {"k15": 0.55, "etf_monthly": 0.35, "inc_pure": 0.10}),
        ("三腿_k15_50 + etf_35 + inc_15", {"k15": 0.50, "etf_monthly": 0.35, "inc_pure": 0.15}),
        ("三腿_k15_45 + etf_45 + inc_10", {"k15": 0.45, "etf_monthly": 0.45, "inc_pure": 0.10}),
        ("三腿_k15_40 + etf_40 + inc_20", {"k15": 0.40, "etf_monthly": 0.40, "inc_pure": 0.20}),
        # 四腿分散（breadth + k15 + ETF + inc_pure）
        ("四腿_br25+k15_30+etf35+inc10", {"breadth": 0.25, "k15": 0.30, "etf_monthly": 0.35, "inc_pure": 0.10}),
        # 逆波动平价（三腿 k15/etf/inc 按全段 1/σ 参考）
        ("参考_逆波动(k15_27+etf50+inc23)", {"k15": 0.27, "etf_monthly": 0.50, "inc_pure": 0.23}),
    ]

    rows = []
    yearly_map = {}
    for name, w in portfolios:
        s = simulate_blend(df, w, rebal_freq="Q", cost_one_way=REBAL_COST_ONE_WAY)
        m = summarize_series(s)
        yearly_map[name] = m.pop("yearly")
        rows.append({"portfolio": name, **m})

    res_df = pd.DataFrame(rows)
    res_df.to_csv(OUT_DIR / "allocation_compare.csv", index=False)
    print(res_df.to_string(index=False))

    yr_df = pd.DataFrame(yearly_map).T
    yr_df.to_csv(OUT_DIR / "allocation_yearly.csv")
    print("\n关键方案逐年收益(%)：")
    key_names = [
        "单腿_k15 (集中档)",
        "单腿_breadth (广度档)",
        "单腿_etf_monthly (多资产)",
        "单腿_inc_pure (事件驱动)",
        "两腿_k15_60 + etf_40",
        "两腿_k15_50 + etf_50",
        "三腿_k15_50 + etf_35 + inc_15",
        "三腿_k15_45 + etf_45 + inc_10",
        "四腿_br25+k15_30+etf35+inc10",
    ]
    print(yr_df.loc[key_names].to_string())

    (OUT_DIR / "audit_summary.json").write_text(
        json.dumps({
            "window": f"{df.index[0].date()}..{df.index[-1].date()}",
            "n_days": len(df),
            "corr_full": corr_full.to_dict(),
            "corr_tail": corr_tail.to_dict(),
            "allocations": rows,
            "yearly": yearly_map,
        }, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"\n完成！产物已写入 {OUT_DIR}")


if __name__ == "__main__":
    main()
