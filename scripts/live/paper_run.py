"""纸面账户 = 「回测跑到最后一天」，不另写一套选股/整手/估值。

设计
----
实盘与回测不一致的根因是**两条执行链**：回测走 ``run_tier_backtest``（同一策略类、
同一成本模型、同一周频 overlay 调仓计划、同一整手约束），纸面账户却在
``scripts/live/solo_live.py`` 里自己算权重、按开盘价全额成交、不算成本、收益用
``市值/买入额``。两套代码必然漂移（2026-12-05 复核：11 月同期持仓 0/14 重合）。

本脚本把它压成一条：直接调 ``scripts.reporting.yqcore_report.run_tier_backtest``，
把回测跑到最新交易日，然后

- ``res.weights_history`` 末行 = 今日应有持仓（含周频 overlay 降仓、整手、成本后）
- ``res.equity_curve`` = 账户净值（含现金、含成本）
- 建仓价取 ``ctx.fill``（复权开盘）在**最后一次调仓执行日**的价格，收益同理用复权价

产物（``reports/yqcore/live/paper/``）::

    paper_<tier>_<asof>.json   元信息（含建仓以来年化/Sharpe/回撤、实投率、现金）
    holdings_<asof>.csv       逐票股数/成本/市值/盈亏（与旧 live 表同列名）
    orders_<asof>.csv         下单清单
    equity_<tier>.csv         日频净值（date, nav, dd）

用法::

    python -m scripts.live.paper_run                         # 跑到最新交易日
    python -m scripts.live.paper_run --asof 20261204 --from 20261103
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backtest.metrics import drawdown_series  # noqa: E402
from config import Config  # noqa: E402
from evaluation import caliber as cal  # noqa: E402
from scripts.reporting.yqcore_report import (  # noqa: E402
    END_ALIGN,
    LOT,
    PROFILE,
    run_tier_backtest,
)

DEFAULT_OUT = ROOT / "reports" / "yqcore" / "live" / "paper"
COLS = ["rank", "name", "industry", "weight_target", "price_ref", "shares",
        "amount", "weight_actual", "open_exec", "last_close", "mv",
        "pnl", "ret_since_exec"]


def _name_map(asof: pd.Timestamp) -> tuple[dict[str, str], dict[str, str]]:
    """最新一份出榜 CSV → (代码→名称, 代码→申万一级)。拿不到就返回空映射。"""
    best = None
    for d in sorted((ROOT / "reports").glob("alla_daily_*/ranking_*.csv")):
        if d.stem.split("_")[-1] <= asof.strftime("%Y%m%d"):
            best = d
    if best is None:
        return {}, {}
    df = pd.read_csv(best, dtype={"code": str})
    names = dict(zip(df["code"].astype(str), df.get("name", pd.Series(dtype=str))))
    ind = dict(zip(df["code"].astype(str), df.get("industry_l1", pd.Series(dtype=str))))
    return names, ind


def _overlay_weight(asof: pd.Timestamp, overlay_id: str) -> float | None:
    if not overlay_id:
        return None
    from research.topping_overlay import live_weight
    return float(live_weight(asof, overlay_id=overlay_id)[0])


def _raw_px(cols: tuple[str, ...] = ("open", "close")) -> dict[str, pd.DataFrame]:
    """不复权价宽表（date × code）——展示与整手用，与行情软件对得上。"""
    fp = Path(str(Config.cache()["root"])) / "daily_all_a.parquet"
    px = pd.read_parquet(fp, columns=list(cols))
    px.index = pd.MultiIndex.from_arrays(
        [pd.to_datetime(px.index.get_level_values(0)),
         px.index.get_level_values(1).astype(str)])
    return {c: px[c].unstack(level=1) for c in cols}


def _last_exec(res) -> pd.Timestamp:
    """引擎**实际执行过调仓**的最后一天。

    用 ``turnover_series``（只在调仓日有值，含换手 0 的调仓事件），不用权重 diff：
    等权 K8 连续两期选到同一批票时 diff 恰为 0，会把真调仓日误判成更早的日子
    （2026-12-06：12-04 调仓被漏报成"仍是 11-03 建仓"）。
    """
    ts = res.turnover_series.dropna()
    if len(ts):
        return pd.Timestamp(ts.index[-1])
    wh = res.weights_history
    moved = wh.diff().abs().sum(axis=1)
    idx = wh.index[moved.fillna(True)]
    return idx[-1] if len(idx) else wh.index[0]


def _account_start(out: Path, tier: str, default: pd.Timestamp) -> pd.Timestamp:
    """账户开仓日 —— 取已落盘快照里最早的那个，**不随后续调仓滚动**。

    账户是持续运行的：``exec_date`` 每次调仓都会前进，若「建仓以来」跟着它走，
    每次调仓都会把历史清零（2026-12-06 实际读到：调仓到 12-04 后收益只剩 1 天）。
    """
    best: pd.Timestamp | None = None
    for p in sorted(out.glob(f"paper_{tier}_*.json")):
        try:
            m = json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            continue
        v = m.get("account_start") or m.get("since")
        if not v:
            continue
        t = pd.Timestamp(v)
        best = t if best is None or t < best else best
    return best if best is not None else default


def _to_frame(res, ctx, capital: float, asof: pd.Timestamp) -> pd.DataFrame:
    """末行权重的逐票明细。

    股数用**不复权**收盘价（与引擎 ``price_panel`` 同价、与行情软件同价），
    所以 ``shares × 参考价`` 与引擎的整手约束自洽；盈亏同用不复权价（不含分红，
    账户级净值仍取引擎的复权口径）。
    """
    w = res.weights_history.iloc[-1]
    w = w[w.abs() > 1e-9].sort_values(ascending=False)
    exec_d = _last_exec(res)
    raw = _raw_px()
    cal_days = raw["close"].index[raw["close"].index < exec_d]
    signal_d = cal_days[-1] if len(cal_days) else exec_d
    size_px = raw["close"].loc[signal_d].reindex(w.index).astype(float) \
        if signal_d in raw["close"].index else pd.Series(np.nan, index=w.index)
    fill_px = raw["open"].loc[exec_d].reindex(w.index).astype(float) \
        if exec_d in raw["open"].index else pd.Series(np.nan, index=w.index)
    close = raw["close"].loc[asof].reindex(w.index).astype(float) \
        if asof in raw["close"].index else pd.Series(np.nan, index=w.index)
    names, inds = _name_map(asof)
    rows = []
    for code, weight in w.items():
        p_sz = size_px.get(code, np.nan)          # 信号日收盘（引擎定手数用价）
        p_in = fill_px.get(code, np.nan)          # T+1 开盘（实际成交价）
        p_now = close.get(code, np.nan)
        shares = int(round(weight * capital / p_sz / LOT) * LOT) \
            if np.isfinite(p_sz) and p_sz > 0 else 0
        cost = shares * p_in
        mv = shares * p_now
        rows.append({
            "rank": np.nan,
            "name": names.get(code, ""),
            "industry": inds.get(code, ""),
            "weight_target": float(weight),
            "price_ref": float(p_in) if np.isfinite(p_in) else np.nan,
            "shares": shares,
            "amount": float(cost),
            "weight_actual": float(mv / capital) if np.isfinite(mv) else np.nan,
            "open_exec": float(p_in) if np.isfinite(p_in) else np.nan,
            "last_close": float(p_now) if np.isfinite(p_now) else np.nan,
            "mv": float(mv),
            "pnl": float(mv - cost),
            "ret_since_exec": float(p_now / p_in - 1) if np.isfinite(p_now) and p_in else np.nan,
        })
    frame = pd.DataFrame(rows, index=pd.Index(list(w.index), name="code"))
    return frame[COLS], exec_d


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--tier", default="yqcore-focus-k8")
    ap.add_argument("--capital", type=float, default=100000.0)
    ap.add_argument("--overlay", default="topping-guard", help="传空串关闭")
    ap.add_argument("--asof", default=None,
                    help="YYYYMMDD，缺省 = 今天（超出数据末端自动截断）")
    ap.add_argument("--from", dest="start", default=None,
                    help="建仓以来指标起点 YYYYMMDD，缺省 = 末窗首日")
    ap.add_argument("--out-dir", default=str(DEFAULT_OUT))
    a = ap.parse_args(argv)

    end = int(a.asof) if a.asof else int(datetime.now().strftime("%Y%m%d"))
    end = max(end, int(END_ALIGN))          # 数据末端不足时至少跑到登记末窗
    cost = cal.cost_profile(PROFILE)
    res, ctx, spec = run_tier_backtest(a.tier, cost, a.capital, LOT,
                                       overlay=a.overlay, end_align=end,
                                       allow_last_rebalance=True)
    asof = pd.Timestamp(res.equity_curve.index[-1])
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    frame, exec_d = _to_frame(res, ctx, a.capital, asof)
    ds = asof.strftime("%Y%m%d")
    frame.to_csv(out / f"holdings_{ds}.csv", encoding="utf-8-sig")
    frame.to_csv(out / f"orders_{ds}.csv", encoding="utf-8-sig")

    eq = res.equity_curve.dropna()
    dd = drawdown_series(eq)
    pd.DataFrame({"date": eq.index.strftime("%Y-%m-%d"),
                  "nav": (eq / float(eq.iloc[0])).to_numpy(),
                  "dd": dd.to_numpy()}).to_csv(
        out / f"equity_{a.tier}.csv", index=False, encoding="utf-8-sig")

    # 「建仓以来」= 账户开仓日（首份快照固定下来，不随后续调仓滚动）。
    if a.start:
        start = pd.Timestamp(a.start)
    else:
        before = eq.index[eq.index < exec_d]
        start = _account_start(out, a.tier,
                              before[-1] if len(before) else eq.index[0])
    seg = eq.loc[eq.index >= start]
    seg_ret = seg / float(seg.iloc[0])
    dd_seg = seg_ret / seg_ret.cummax() - 1
    n_days = len(seg_ret)
    ret = float(seg_ret.iloc[-1] - 1) if n_days else None
    ann = float((1 + ret) ** (252 / n_days) - 1) if n_days and n_days > 1 else None
    dr = seg_ret.pct_change().dropna()
    vol = float(dr.std() * np.sqrt(252)) if len(dr) > 2 else None

    # 信号面板缺口：账户能跑到哪天由 p2_focus_a15 面板决定，不由行情决定。
    # 判据用**交易日缺口**而不是日历天差 —— 2026-12-06 事故就栽在这里：面板缺
    # 12-02/12-03 两个交易日，日历差只有 3 天（阈值 >3 不触发），于是 12 月这笔
    # 月频调仓的执行日被从 12-02 顺延到 12-04（末日），再被末日规则吞掉，
    # 页面整月显示 11-03 建仓，而没有任何告警。
    px_idx = _raw_px(("close",))["close"].index
    px_last = px_idx.max()
    sig_last = pd.Timestamp(ctx.pred.index[-1])
    missing = [d for d in px_idx[px_idx > sig_last]]
    lag_days = int((px_last - sig_last).days)
    if missing:
        head = ", ".join(str(pd.Timestamp(d).date()) for d in missing[:6])
        more = f" 等 {len(missing)} 天" if len(missing) > 6 else ""
        print(f"⚠️ 信号面板缺 {len(missing)} 个交易日：{head}{more}"
              f"——调仓执行日会被顺延到 {asof.date()}；先补 p2_focus_a15 面板",
              file=sys.stderr)

    invested = float(frame["weight_actual"].sum())
    # 信号日 T = 执行日 E 的前一交易日（T 收盘选股、E 开盘成交），别拿 E 冒充。
    sig_rows = ctx.pred.index[ctx.pred.index < exec_d]
    sig_d = sig_rows[-1] if len(sig_rows) else exec_d
    meta = {
        "tier": a.tier,
        "signal_date": sig_d.strftime("%Y%m%d"),
        "exec_date": exec_d.strftime("%Y-%m-%d"),
        "mark_date": asof.strftime("%Y-%m-%d"),
        "asof": asof.strftime("%Y-%m-%d"),
        "capital": float(a.capital),
        "overlay": a.overlay or None,
        "overlay_weight": _overlay_weight(asof, a.overlay),
        "lot": LOT,
        "cost_profile": PROFILE,
        "since": pd.Timestamp(start).strftime("%Y-%m-%d"),
        "account_start": pd.Timestamp(start).strftime("%Y-%m-%d"),
        "n_holdings": int(len(frame)),
        "cash_ratio": round(1 - invested, 6),
        "portfolio_ret": ret,
        "ann": ann,
        "vol": vol,
        "sharpe": float(ann / vol) if ann is not None and vol else None,
        "max_dd": float(dd_seg.min()) if n_days else None,
        "signal_panel_date": sig_last.strftime("%Y-%m-%d"),
        "price_last_date": px_last.strftime("%Y-%m-%d"),
        "signal_lag_days": lag_days,
        "signal_missing_n": int(len(missing)),
        "signal_missing_dates": [str(pd.Timestamp(d).date()) for d in missing],
        "source": "scripts.reporting.yqcore_report.run_tier_backtest（与站内回测同一函数）",
    }
    (out / f"paper_{a.tier}_{ds}.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"回测跑到 {meta['asof']} | {a.tier} | 资金 {a.capital:,.0f} | overlay {a.overlay or '关'}")
    print(f"持仓 {meta['n_holdings']} 只 | 实投 {invested*100:.1f}% | 现金 {meta['cash_ratio']*100:.1f}%"
          f" | 最后调仓 {meta['exec_date']}")
    if ret is not None:
        print(f"建仓以来（{meta['since']} 起）：收益 {ret*100:+.2f}% | 年化 {ann*100:+.2f}%"
              f" | 波动 {vol*100:.1f}% | 回撤 {meta['max_dd']*100:.1f}%")
    show = frame.drop(columns=["rank"]).copy()
    for c in ("weight_target", "weight_actual", "ret_since_exec"):
        show[c] = (show[c] * 100).round(2)
    for c in ("amount", "mv", "pnl"):
        show[c] = show[c].round(0)
    print(show.to_string())
    print(f"产物: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
