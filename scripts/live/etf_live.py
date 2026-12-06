"""ETF 多资产轮动 · 纸面账户（Top3，2026-11-28）

把 ``reports/etf_champ`` 的**当前一期目标权重**落成纸面持仓，供策略首页「模拟持仓」页
展示。与股票线 K8 同一套文件约定：

    reports/etf_champ/live/holdings_<signal_date>.csv   持仓（code 索引）
    reports/etf_champ/live/orders_<signal_date>.csv     同口径下单清单
    reports/etf_champ/live/meta_<signal_date>.json      本金/成交日/快照收益自检

口径：

  - 信号日 = 最近一个调仓日（``meta.json.asof_rebalance``，月频首个交易日）；
  - 成交 = **次一交易日开盘价**，与回测 ``T+1 open`` 一致；
  - 整手 100 份；权重取 ``signals.csv``（已含 12% 目标波动缩放与债金防御腿）；
  - 估值在页面渲染时按最新收盘重算，本脚本只落**建仓快照**，不改历史。

用法::

    python -m scripts.live.etf_live build            # 按 signals.csv 建仓（重复跑覆盖同期）
    python -m scripts.live.etf_live build --capital 5000000
    python -m scripts.live.etf_live check            # 打印当前持仓与最新盈亏
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from config import Config

ROOT = Path(__file__).resolve().parents[2]
SIGNAL_DIR = ROOT / "reports" / "etf_champ"
LIVE = SIGNAL_DIR / "live"


def _pct(s) -> float:
    """'31.45%' / 0.3145 → 0.3145。"""
    if isinstance(s, (int, float)) and not isinstance(s, bool):
        return float(s)
    return float(str(s).strip().rstrip("%")) / 100.0


def _load_prices() -> tuple[pd.DataFrame, pd.DataFrame]:
    p = Path(str(Config.cache()["root"])) / "daily_etf.parquet"
    d = pd.read_parquet(p, columns=["open", "close"])
    return d["open"].unstack("code").sort_index(), d["close"].unstack("code").sort_index()


def build(capital: float | None = None) -> int:
    meta_p = SIGNAL_DIR / "meta.json"
    sig_p = SIGNAL_DIR / "signals.csv"
    if not meta_p.exists() or not sig_p.exists():
        raise SystemExit("缺 signals.csv/meta.json，请先跑 "
                         "python -m scripts.portfolio.etf_champ_signals")
    meta = json.loads(meta_p.read_text(encoding="utf-8"))
    ds = pd.Timestamp(meta["asof_rebalance"])
    cap = float(capital or meta.get("capital") or 0.0)
    if cap <= 0:
        raise SystemExit("本金必须为正：--capital")

    sig = pd.read_csv(sig_p, dtype={"code": str})
    sig["w"] = sig["weight"].map(_pct)
    sig = sig.set_index("code")

    opens, closes = _load_prices()
    cal = opens.index[opens.index > ds]
    if not len(cal):
        raise SystemExit(f"行情没有信号日 {ds.date()} 之后的交易日")
    exec_day = cal[0]
    px = opens.loc[exec_day].reindex(sig.index)
    if px.isna().any():
        raise SystemExit(f"成交日 {exec_day.date()} 缺开盘价：{px[px.isna()].index.tolist()}")

    shares = np.floor(sig["w"].to_numpy() * cap / (px.to_numpy() * 100.0)) * 100
    df = pd.DataFrame({
        "name": sig["name"].to_numpy(),
        "rank": range(1, len(sig) + 1),
        "shares": shares.astype(int),
        "open_exec": px.to_numpy(),
        "cost": shares * px.to_numpy(),
        "weight": sig["w"].to_numpy(),
    }, index=sig.index)
    df = df[df["shares"] > 0]
    cost_sum = float(df["cost"].sum())
    latest = closes.index[-1]
    mv = float((df["shares"] * closes.loc[latest].reindex(df.index)).sum())
    pf_ret = mv / cost_sum - 1.0 if cost_sum else 0.0

    LIVE.mkdir(parents=True, exist_ok=True)
    tag = ds.strftime("%Y%m%d")
    df.to_csv(LIVE / f"holdings_{tag}.csv", encoding="utf-8-sig")
    df.to_csv(LIVE / f"orders_{tag}.csv", encoding="utf-8-sig")
    out = {
        "capital": cap,
        "signal_date": ds.strftime("%Y-%m-%d"),
        "exec_date": exec_day.strftime("%Y-%m-%d"),
        "mark_date": latest.strftime("%Y-%m-%d"),
        "portfolio_ret": round(pf_ret, 6),
        "invest": round(cost_sum / cap, 4),
        "cash": round(cap - cost_sum, 2),
        "n_hold": int(len(df)),
        "profile": meta.get("profile", "monthly"),
        "top_k": (meta.get("strategy") or {}).get("top_k"),
        "generated": datetime.now().isoformat(timespec="seconds"),
    }
    (LIVE / f"meta_{tag}.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"[ETF 纸面] 信号日 {out['signal_date']} · 成交 {out['exec_date']} · "
          f"本金 {cap:,.0f} · 持仓 {len(df)} 只 · 建仓 {cost_sum:,.0f} ({cost_sum / cap:.1%})")
    print(df[["name", "shares", "open_exec", "cost"]].to_string())
    print(f"[out] {LIVE / f'holdings_{tag}.csv'}")
    return 0


def _latest_period() -> str | None:
    ps = sorted(p.stem.rsplit("_", 1)[-1] for p in LIVE.glob("holdings_*.csv"))
    return ps[-1] if ps else None


def check() -> int:
    tag = _latest_period()
    if tag is None:
        print("还没有纸面账户")
        return 0
    df = pd.read_csv(LIVE / f"holdings_{tag}.csv", dtype={"code": str}, index_col="code")
    meta = json.loads((LIVE / f"meta_{tag}.json").read_text(encoding="utf-8"))
    _, closes = _load_prices()
    latest = closes.index[-1]
    last = closes.loc[latest].reindex(df.index)
    mv = float((df["shares"] * last).sum())
    cost = float(df["cost"].sum())
    print(f"信号日 {meta['signal_date']}  成交 {meta['exec_date']}  估值 {latest.date()}")
    print(f"本金 {meta['capital']:,.0f}  建仓 {cost:,.0f}  市值 {mv:,.0f}  "
          f"浮动 {mv - cost:+,.0f} ({mv / cost - 1:+.2%})")
    out = df.assign(last=last, ret=last / df["open_exec"] - 1,
                    mv=df["shares"] * last)
    print(out[["name", "shares", "open_exec", "last", "ret", "mv"]].to_string())
    return 0


def sync(capital: float | None = None) -> int:
    """盘后幂等同步：刷新 ETF 信号板；若进入新调仓期且 T+1 开盘价已就绪则自动建仓。"""
    cmd = [sys.executable, "-m", "scripts.portfolio.etf_champ_signals"]
    if capital is not None and capital > 0:
        cmd += ["--capital", str(capital)]
    rc = subprocess.call(cmd, cwd=str(ROOT))
    if rc != 0:
        return rc

    meta_p = SIGNAL_DIR / "meta.json"
    if not meta_p.exists():
        return 1
    meta = json.loads(meta_p.read_text(encoding="utf-8"))
    ds = pd.Timestamp(meta["asof_rebalance"])
    tag = ds.strftime("%Y%m%d")
    if (LIVE / f"meta_{tag}.json").exists():
        print(f"[ETF 纸面] 当期 {tag} 已建仓，仅重估最新净值")
        return check()

    opens, _ = _load_prices()
    if not len(opens.index[opens.index > ds]):
        print(f"[ETF 纸面] 新信号日 {ds.date()} 已生成，待下一交易日开盘数据落盘后自动建仓")
        return check()
    return build(capital)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="ETF 月频 Top3 纸面账户")
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build", help="按当前 signals.csv 建仓")
    b.add_argument("--capital", type=float, default=None)
    s = sub.add_parser("sync", help="刷新信号并在新期次 T+1 就绪时自动建仓（日更幂等入口）")
    s.add_argument("--capital", type=float, default=None)
    sub.add_parser("check", help="查看当前持仓与最新盈亏")
    args = ap.parse_args(argv)
    if args.cmd == "build":
        return build(args.capital)
    if args.cmd == "sync":
        return sync(args.capital)
    return check()


if __name__ == "__main__":
    raise SystemExit(main())
