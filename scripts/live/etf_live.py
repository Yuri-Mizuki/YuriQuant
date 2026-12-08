"""ETF 多资产轮动 · 持久化模拟盘账本（共享 ``backtest.paper_ledger.PaperLedger``）。

与股票多因子 ``paper_run.py`` 共用同一套不可变增量账本引擎：
- 按真实 ETF 交易日历逐日推进（不改历史）；
- 信号日（``meta.json::asof_rebalance``）挂出目标权重待执行单，次一交易日开盘按真实开盘价
  与整手 100 份成交、扣 ETF 交易成本（免印花税，万1佣金 + 5bp滑点）、入账；
- 产物统一落 ``reports/etf_champ/live/``，与股票三档同 schema：
  ``ledger_etf_monthly.json`` / ``paper_etf_monthly_<asof>.json`` /
  ``holdings_<asof>.csv`` / ``orders_<asof>.csv`` / ``equity_etf_monthly.csv`` / ``trades_etf_monthly.csv``。

用法::

    python -m scripts.live.etf_live sync                 # 盘后日更幂等入口（刷新信号并推进账本）
    python -m scripts.live.etf_live build --reset        # 显式重建账本
    python -m scripts.live.etf_live check                # 查看当前持仓与累计净值
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backtest.calendar import next_trading_day  # noqa: E402
from backtest.costs import TransactionCosts  # noqa: E402
from backtest.paper_ledger import PaperLedger  # noqa: E402
from config import Config  # noqa: E402
from research.etf_contest_spec import FINAL as ETF_SPEC_FINAL  # noqa: E402

SIGNAL_DIR = ROOT / "reports" / "etf_champ"
LIVE = SIGNAL_DIR / "live"
TIER = "etf_monthly"
LOT = 100
DEFAULT_CAPITAL = 10_000_000.0
#: ETF 免印花税：佣金与滑点单点继承 research.etf_contest_spec.FINAL
ETF_COSTS = TransactionCosts(
    commission_rate=float(ETF_SPEC_FINAL["commission_bp"]) / 1e4,
    commission_min=0.0,
    stamp_duty=0.0,
    slippage_bp=float(ETF_SPEC_FINAL["slippage_bp"]),
)


def _pct(s) -> float:
    if isinstance(s, (int, float)) and not isinstance(s, bool):
        return float(s)
    return float(str(s).strip().rstrip("%")) / 100.0


def _load_prices() -> tuple[pd.DataFrame, pd.DataFrame]:
    p = Path(str(Config.cache()["root"])) / "daily_etf.parquet"
    d = pd.read_parquet(p, columns=["open", "close"])
    opens = d["open"].unstack("code").sort_index()
    closes = d["close"].unstack("code").sort_index()
    opens.index = pd.DatetimeIndex(opens.index).normalize()
    closes.index = pd.DatetimeIndex(closes.index).normalize()
    return opens, closes


def _summary_metrics(eq_df: pd.DataFrame) -> dict[str, float | None]:
    if eq_df.empty:
        return {"ret": None, "ann": None, "vol": None, "sharpe": None, "max_dd": None}
    nav = eq_df["nav"].astype(float)
    n_days = len(nav)
    ret = float(nav.iloc[-1] - 1.0) if n_days else None
    ann = (
        float((1.0 + ret) ** (252.0 / n_days) - 1.0)
        if (ret is not None and n_days > 1 and (1.0 + ret) > 0) else None
    )
    dr = nav.pct_change().dropna()
    vol = float(dr.std() * np.sqrt(252.0)) if len(dr) > 2 else None
    sharpe = float(ann / vol) if (ann is not None and vol and vol > 0) else None
    max_dd = float(eq_df["dd"].astype(float).min()) if n_days else None
    return {"ret": ret, "ann": ann, "vol": vol, "sharpe": sharpe, "max_dd": max_dd}


def _load_signal_bundle() -> tuple[pd.Timestamp, float, dict[str, float], dict[str, str], dict[str, str], dict]:
    meta_p = SIGNAL_DIR / "meta.json"
    sig_p = SIGNAL_DIR / "signals.csv"
    if not meta_p.exists() or not sig_p.exists():
        raise SystemExit("缺 signals.csv/meta.json，请先跑 python -m scripts.portfolio.etf_champ_signals")
    meta = json.loads(meta_p.read_text(encoding="utf-8"))
    sig_ts = pd.Timestamp(meta["asof_rebalance"]).normalize()
    cap = float(meta.get("capital") or DEFAULT_CAPITAL)
    sig = pd.read_csv(sig_p, dtype={"code": str})
    weights = {str(r["code"]): _pct(r["weight"]) for _, r in sig.iterrows()}
    names = {str(r["code"]): str(r.get("name", "")) for _, r in sig.iterrows()}
    cats = {str(r["code"]): str(r.get("category", "")) for _, r in sig.iterrows()}
    return sig_ts, cap, weights, names, cats, meta


def advance_ledger(
    *,
    capital: float | None = None,
    start: str | None = None,
    reset: bool = False,
) -> int:
    """增量推进 ETF 持久化纸面账本至最新交易日（与全A三档共享 PaperLedger）。"""
    sig_ts, meta_cap, weights, names, cats, sig_meta = _load_signal_bundle()
    opens, closes = _load_prices()
    tdays = closes.index
    if len(tdays) == 0:
        raise SystemExit("daily_etf.parquet 为空，无法推进 ETF 模拟账户")
    asof = pd.Timestamp(tdays[-1])

    LIVE.mkdir(parents=True, exist_ok=True)
    ledger_path = LIVE / f"ledger_{TIER}.json"
    cap = float(capital if (capital is not None and capital > 0) else meta_cap)

    if ledger_path.exists() and not reset:
        ledger = PaperLedger.load(ledger_path)
        if ledger.last_date is not None:
            days_to_run = tdays[tdays > pd.Timestamp(ledger.last_date)]
        else:
            anchor = pd.Timestamp(ledger.account_start) if ledger.account_start else sig_ts
            days_to_run = tdays[tdays >= anchor]
    else:
        ledger = PaperLedger(tier=TIER, initial_capital=cap, lot_size=LOT)
        anchor = pd.Timestamp(start).normalize() if start else sig_ts
        days_to_run = tdays[tdays >= anchor]

    for d in days_to_run:
        ts = pd.Timestamp(d)
        nxt = next_trading_day(tdays, ts)
        trig = (ts == sig_ts)
        ledger.advance_day(
            ts,
            open_row=opens.loc[ts],
            close_row=closes.loc[ts],
            costs=ETF_COSTS,
            trigger_rebalance=trig,
            target_weights_override=(weights if trig else None),
            next_trading_day=nxt,
        )

    ledger.save(ledger_path)
    mark_ts = pd.Timestamp(ledger.last_date) if ledger.last_date else asof
    ds_compact = mark_ts.strftime("%Y%m%d")

    holdings_df = ledger.holdings_frame(names=names, industries=cats)
    holdings_df.to_csv(LIVE / f"holdings_{ds_compact}.csv", encoding="utf-8-sig")
    holdings_df.to_csv(LIVE / f"orders_{ds_compact}.csv", encoding="utf-8-sig")
    if ledger.pending is not None:
        ledger.pending_orders_frame(names=names, industries=cats).to_csv(
            LIVE / f"pending_orders_{ds_compact}.csv", encoding="utf-8-sig",
        )

    eq_df = ledger.equity_frame()
    eq_df.to_csv(LIVE / f"equity_{TIER}.csv", index=False, encoding="utf-8-sig")

    trades_df = ledger.trades_frame()
    if not trades_df.empty and names:
        trades_df.insert(3, "name", trades_df["code"].astype(str).map(lambda c: names.get(c, "")))
    trades_df.to_csv(LIVE / f"trades_{TIER}.csv", index=False, encoding="utf-8-sig")

    m = _summary_metrics(eq_df)
    cur_eq = ledger.current_equity()
    invested = float(holdings_df["mv"].sum() / cur_eq) if (cur_eq > 0 and len(holdings_df)) else 0.0
    cash_ratio = round(float(ledger.cash / cur_eq), 6) if cur_eq > 0 else 1.0

    meta = {
        "tier": TIER,
        "signal_date": (ledger.last_signal_date or sig_ts.strftime("%Y-%m-%d")).replace("-", ""),
        "asof_rebalance": sig_ts.strftime("%Y-%m-%d"),
        "exec_date": ledger.last_exec_date,
        "mark_date": mark_ts.strftime("%Y-%m-%d"),
        "asof": mark_ts.strftime("%Y-%m-%d"),
        "capital": float(ledger.initial_capital),
        "equity": round(float(cur_eq), 2),
        "cash": round(float(ledger.cash), 2),
        "lot": ledger.lot_size,
        "pool_size": sig_meta.get("pool_size", 50),
        "profile": sig_meta.get("profile", "monthly"),
        "since": ledger.account_start,
        "account_start": ledger.account_start,
        "n_holdings": int(len(holdings_df)),
        "cash_ratio": cash_ratio,
        "portfolio_ret": m["ret"],
        "ann": m["ann"],
        "vol": m["vol"],
        "sharpe": m["sharpe"],
        "max_dd": m["max_dd"],
        "has_pending_orders": ledger.pending is not None,
        "pending_signal_date": ledger.pending.signal_date if ledger.pending else None,
        "pending_reason": ledger.pending.reason if ledger.pending else None,
        "n_trades": int(len(ledger.trades)),
        "source": "backtest.paper_ledger.PaperLedger（共享回测规则的不可变增量账本）",
    }
    (LIVE / f"paper_{TIER}_{ds_compact}.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8",
    )

    print(
        f"[ETF 纸面] 推进至 {meta['asof']}（+{len(days_to_run)} 日）| "
        f"初始 {ledger.initial_capital:,.0f} → 权益 {cur_eq:,.0f} | "
        f"持仓 {meta['n_holdings']} 只 | 实投 {invested*100:.1f}% | 现金 {cash_ratio*100:.1f}%"
    )
    if len(holdings_df):
        print(holdings_df[["name", "shares", "open_exec", "last_close", "mv", "pnl"]].to_string())
    return 0


def check() -> int:
    ledger_path = LIVE / f"ledger_{TIER}.json"
    if not ledger_path.exists():
        print("还没有 ETF PaperLedger 纸面账户，请先跑 sync 或 build")
        return 0
    ledger = PaperLedger.load(ledger_path)
    eq = ledger.current_equity()
    ret = (eq / ledger.initial_capital - 1.0) if ledger.initial_capital > 0 else 0.0
    print(f"[ETF 纸面] 截至 {ledger.last_date} | 本金 {ledger.initial_capital:,.0f} → "
          f"权益 {eq:,.0f} ({ret:+.2%}) | 持仓 {len(ledger.positions)} 只 | 成交 {len(ledger.trades)} 笔")
    df = ledger.holdings_frame()
    if len(df):
        print(df[["shares", "open_exec", "last_close", "mv", "pnl", "ret_since_exec"]].to_string())
    return 0


def sync(capital: float | None = None) -> int:
    """盘后幂等同步：刷新 ETF 信号板并增量推进 PaperLedger 账本。"""
    cmd = [sys.executable, "-m", "scripts.portfolio.etf_champ_signals"]
    if capital is not None and capital > 0:
        cmd += ["--capital", str(capital)]
    rc = subprocess.call(cmd, cwd=str(ROOT))
    if rc != 0:
        return rc
    return advance_ledger(capital=capital)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="ETF 月频 Top3 持久化纸面账户（PaperLedger）")
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build", help="初始化或推进 ETF 纸面账本")
    b.add_argument("--capital", type=float, default=None)
    b.add_argument("--from", dest="start", default=None)
    b.add_argument("--reset", action="store_true")
    s = sub.add_parser("sync", help="刷新信号并增量推进账本（日更幂等入口）")
    s.add_argument("--capital", type=float, default=None)
    sub.add_parser("check", help="查看当前持仓与累计净值")
    args = ap.parse_args(argv)
    if args.cmd == "build":
        return advance_ledger(capital=args.capital, start=args.start, reset=args.reset)
    if args.cmd == "sync":
        return sync(args.capital)
    return check()


if __name__ == "__main__":
    raise SystemExit(main())
