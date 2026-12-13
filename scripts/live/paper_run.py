"""纸面模拟交易账户 —— 共享回测执行规则的「持久化增量账本」（Append-Only）。

设计（2026-12-06 重构）
----------------------
此前两版各自踩过一个极端：
- 旧版 ``solo_live.py`` 另写了一套选股/估值逻辑（零成本、无现金拖累）⇒ 与回测漂移；
- 上一版 ``paper_run.py`` 每天从 2019 重放全历史回测 ⇒ 撞上三个结构缺陷：
  1. 末日跳过规则导致最新信号日无法生成明日开盘待执行单；
  2. T+1 靠信号面板行号 ``pos+1`` 定位，面板缺日会把调仓日静默顺延；
  3. 每次从 2019 重放会导致上游数据更新/勘误回溯改写历史持仓与净值，且 2019 起复利后的
     资金规模与当前本金不一致（整手口径失真）。

现架构改为「**共享单步规则 + 持久化增量账本**」（核心实现见 :mod:`backtest.paper_ledger`）：
- **共享规则**：复用同一策略类（``strategy.registry.get_tier``）、同一单边可交易约束
  （``_apply_tradability_constraints``）、同一整手向下取整（``_apply_lot_rounding``）、
  同一成本模型（``caliber.cost_profile("production")``）与同一周频 overlay 规则；
- **真实交易日历主轴**：按行情真实交易日逐日向前推进，不依赖信号面板行号连续性；
- **历史不可篡改**：已推进日期（``<= ledger.last_date``）永不重跑、永不覆写；
- **两阶段挂单/成交**：信号日 T 盘后立即生成 ``pending`` 待执行单（末日也落地），
  真实下一个交易日 T+1 开盘按实际开盘价与当日可交易掩码成交入账，并按 ``dividend.parquet``
  自动处理除权除息（现金分红入现金、送转股增股数）。

产物（``reports/yqcore/live/paper/``）::

    ledger_<tier>.json          持久化账本真源（现金/真实持仓/待执行单/历史净值/成交流水）
    paper_<tier>_<asof>.json    当日账户快照元信息（供 export_site_data 读取）
    holdings_<asof>.csv         逐票真实股数/成本/市值/盈亏
    orders_<asof>.csv           当日持仓或下单明细（兼容前端）
    pending_orders_<asof>.csv   若有待执行单，显式输出次日开盘参考下单单
    equity_<tier>.csv           只追加的日频净值（date, nav, dd, equity, cash, invested_ratio）
    trades_<tier>.csv           只追加的逐笔成交流水

用法::

    python -m scripts.live.paper_run                           # 增量推进到最新交易日
    python -m scripts.live.paper_run --asof 20261204 --from 20261102
    python -m scripts.live.paper_run --reset --from 20261102   # 显式重建账本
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

from backtest.calendar import next_trading_day, period_anchor, rebalance_days  # noqa: E402
from backtest.paper_ledger import MissingSignalError, PaperLedger  # noqa: E402
from config import Config  # noqa: E402
from data.tradability import build_st_mask, build_tradable_masks  # noqa: E402
from evaluation import caliber as cal  # noqa: E402
from research.alla_common import BASE_DIR, load_same_day_masks  # noqa: E402
from strategy.registry import YQCORE_NATIVE_CAPITAL, get_tier  # noqa: E402

DEFAULT_OUT = ROOT / "reports" / "yqcore" / "live" / "paper"
ALL_YQCORE_TIERS: tuple[str, ...] = (
    "yqcore-focus-k8",
    "yqcore-focus-k15",
    "yqcore-breadth",
)
#: 模拟盘默认本金（广度档 ~340 票 × 3 万/票；1,000 万是刻意高于回测 native 2e6 的宽松值，
#: 让整手现金空置不干扰周频推进。不改 registry 里的回测 native 口径）
PAPER_DEFAULT_CAPITAL: dict[str, float] = {
    **YQCORE_NATIVE_CAPITAL,
    "yqcore-breadth": 1.0e7,
}
PROFILE = "production"
LOT = 100


def tier_out_dir(base_out: Path, tier: str) -> Path:
    """按档位隔离纸面账本目录（k8 沿用根目录保持历史兼容，其余档位落独立子目录）。"""
    if tier == "yqcore-focus-k8":
        return base_out
    return base_out / tier


def _name_map(asof: pd.Timestamp) -> tuple[dict[str, str], dict[str, str]]:
    """全市场 (代码→名称, 代码→申万一级)：直接读缓存 code_info + _base/industry + 行业名称表。"""
    names: dict[str, str] = {}
    ind: dict[str, str] = {}

    cache_root = Path(str(Config.cache()["root"]))
    ci = cache_root / "code_info.parquet"
    if ci.exists():
        try:
            cdf = pd.read_parquet(ci, columns=["symbol"])
            for code, sym in zip(cdf.index.astype(str), cdf["symbol"]):
                if pd.notna(sym) and str(sym).strip():
                    names[code] = str(sym).strip()
        except Exception:  # noqa: BLE001
            pass

    # 行业代码 → 申万一级中文名（单源：缓存 industry_classification_level1.parquet）
    ind_code_to_name: dict[str, str] = {}
    il1_path = cache_root / "industry_classification_level1.parquet"
    if il1_path.exists():
        try:
            idf = pd.read_parquet(il1_path, columns=["industry_code", "industry_name"]).dropna()
            for ic, inm in zip(idf["industry_code"].astype(str), idf["industry_name"].astype(str)):
                if ic and inm:
                    ind_code_to_name[ic] = inm
        except Exception:  # noqa: BLE001
            pass

    ind_panel_path = BASE_DIR / "industry.parquet"
    if ind_panel_path.exists():
        try:
            ip = pd.read_parquet(ind_panel_path)
            ip.index = pd.DatetimeIndex(ip.index).normalize()
            valid = ip.index[ip.index <= pd.Timestamp(asof).normalize()]
            if len(valid):
                row = ip.loc[valid[-1]].dropna()
                for code, ic in row.items():
                    ics = str(ic).strip()
                    if ics:
                        ind[str(code)] = ind_code_to_name.get(ics, ics)
        except Exception:  # noqa: BLE001
            pass
    return names, ind


def _raw_px(cols: tuple[str, ...] = ("open", "close", "volume")) -> dict[str, pd.DataFrame]:
    """不复权价宽表（date × code）—— 真实交易日历与实盘成交/估值真源。"""
    fp = Path(str(Config.cache()["root"])) / "daily_all_a.parquet"
    px = pd.read_parquet(fp, columns=list(cols))
    px.index = pd.MultiIndex.from_arrays([
        pd.to_datetime(px.index.get_level_values(0)).normalize(),
        px.index.get_level_values(1).astype(str),
    ])
    return {c: px[c].unstack(level=1).sort_index() for c in cols}


def _load_signal_panel(signal_key: str) -> pd.DataFrame:
    """按登记键读取信号面板（不裁剪到 pred 自身索引外，保持原日期与列）。"""
    return cal.load_signal_panel(signal_key)


def _load_dividends_by_date() -> dict[str, list[tuple[str, float, float]]]:
    """加载分红送转表并按除权除息日 ``ex_date`` 索引。"""
    fp = Path(str(Config.cache()["root"])) / "dividend.parquet"
    if not fp.exists():
        return {}
    df = pd.read_parquet(fp)
    if df.empty or "ex_date" not in df.columns or "code" not in df.columns:
        return {}
    df = df.dropna(subset=["ex_date"]).copy()
    df["ex_str"] = pd.to_datetime(df["ex_date"], errors="coerce").dt.strftime("%Y-%m-%d")
    df = df.dropna(subset=["ex_str"])
    cps = pd.to_numeric(df.get("cash_per_share_pre_tax"), errors="coerce").fillna(0.0)
    bon = pd.to_numeric(df.get("bonus_rate"), errors="coerce").fillna(0.0)
    out: dict[str, list[tuple[str, float, float]]] = {}
    for ex_s, code, c_val, b_val in zip(df["ex_str"], df["code"].astype(str), cps, bon):
        if c_val > 0 or b_val > 0:
            out.setdefault(ex_s, []).append((code, float(c_val), float(b_val)))
    return out


def _overlay_helper(overlay_id: str, trading_days: pd.DatetimeIndex):
    """构造 overlay 查表器与周期末日集合（复用 ``topping_overlay.extended_weights`` 唯一实现）。"""
    if not overlay_id:
        return None, set(), False
    from research.style_returns import month_last, week_last
    from research.topping_overlay import extended_weights

    extended, freq = extended_weights(overlay_id)
    is_weekly = freq.startswith("W")
    period_ends = set(pd.DatetimeIndex(
        (week_last(trading_days) if is_weekly else month_last(trading_days)).to_numpy()
    ))

    def _weight_on(exec_date: pd.Timestamp | None, *, next_after: pd.Timestamp | None = None) -> float:
        if extended.empty:
            return 1.0
        if exec_date is not None:
            per = pd.Timestamp(exec_date).to_period(freq)
        elif next_after is not None:
            # 行情末日恰为周期末日时（含节前最后交易日），直接探测下一周期，避免 BDay(1) 落入假期周
            per = pd.Timestamp(next_after).to_period(freq) + 1
        else:
            return float(extended.iloc[-1])
        if per in extended.index:
            return float(extended.loc[per])
        past = extended.loc[extended.index <= per]
        return float(past.iloc[-1]) if not past.empty else 1.0

    return _weight_on, period_ends, is_weekly


def _legacy_account_start(out: Path, tier: str) -> pd.Timestamp | None:
    """兼容旧快照：从已有 ``paper_<tier>_*.json`` 继承最早账户开仓日。"""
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
    return best


def _load_masks(close_raw: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """读取同日有方向可交易掩码（execution_lag=0）与当日 ST 面板。"""
    try:
        buy_m, sell_m = load_same_day_masks()
    except FileNotFoundError:
        buy_m, sell_m = build_tradable_masks(close_raw, execution_lag=0)
    buy_m.index = pd.DatetimeIndex(buy_m.index).normalize()
    sell_m.index = pd.DatetimeIndex(sell_m.index).normalize()
    st_m = build_st_mask(close_raw)
    st_m.index = pd.DatetimeIndex(st_m.index).normalize()
    return buy_m, sell_m, st_m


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


def _run_one_tier(
    tier: str,
    *,
    capital: float,
    overlay: str,
    start: str | None,
    reset: bool,
    base_out: Path,
    raw: dict[str, pd.DataFrame],
    all_tdays: pd.DatetimeIndex,
    tdays: pd.DatetimeIndex,
    asof: pd.Timestamp,
    cost,
    buy_m: pd.DataFrame,
    sell_m: pd.DataFrame,
    st_m: pd.DataFrame,
    div_map: dict[str, list[tuple[str, float, float]]],
    ov_fn,
    period_ends: set,
) -> int:
    out = tier_out_dir(base_out, tier)
    out.mkdir(parents=True, exist_ok=True)
    ledger_path = out / f"ledger_{tier}.json"

    # 加载策略规格与信号面板
    spec = get_tier(tier)
    sig_panel = _load_signal_panel(spec.runnable_signal)
    overrides = {}
    if spec.panel is not None:
        ind = pd.read_parquet(BASE_DIR / f"{spec.panel}.parquet")
        ind.index = pd.DatetimeIndex(ind.index).normalize()
        ind.columns = ind.columns.astype(str)
        overrides[spec.panel] = ind
    strat = spec.build(**overrides)

    # 加载已有不可变账本，或冷启动新建账本
    if ledger_path.exists() and not reset:
        ledger = PaperLedger.load(ledger_path)
        start_anchor = pd.Timestamp(ledger.account_start) if ledger.account_start else tdays[0]
        if ledger.last_date is not None:
            days_to_run = tdays[tdays > pd.Timestamp(ledger.last_date)]
        else:
            days_to_run = tdays[tdays >= start_anchor]
    else:
        ledger = PaperLedger(tier=tier, initial_capital=float(capital), lot_size=LOT)
        if start:
            start_anchor = pd.Timestamp(start)
        else:
            legacy_start = _legacy_account_start(out, tier)
            start_anchor = (
                legacy_start if legacy_start is not None
                else period_anchor(tdays, asof, freq=spec.rebalance_freq)
            )
        days_to_run = tdays[tdays >= start_anchor]

    # 降仓闲置资金停泊（由 overlays.<id>.cash_park 驱动；未配置时为空）
    park_meta: dict[str, tuple[str, str]] = {}
    park_open_raw = pd.DataFrame()
    park_close_raw = pd.DataFrame()
    park_close_adj = pd.DataFrame()
    park_mode: str | None = None
    park_cost_ow: float = 5e-4
    if overlay:
        from research.topping_overlay import (
            cash_park_spec,
            load_park_etf_prices,
            park_etf_meta,
            park_weights_at,
        )
        cp = cash_park_spec(overlay)
        if cp:
            park_mode = str(cp.get("mode", ""))
            park_cost_ow = float(cp.get("etf_cost_bp", 5.0)) / 1e4
            park_meta = park_etf_meta(overlay)
            park_open_raw, park_close_raw = load_park_etf_prices(overlay, adjusted=False)
            _, park_close_adj = load_park_etf_prices(overlay, adjusted=True)

    # 调仓信号日严格锚定真实交易日历（与信号面板是否缺日无关）
    rb_signal_days = set(rebalance_days(tdays, freq=spec.rebalance_freq))

    # 按真实交易日历逐日增量推进（永不回改历史）
    for d in days_to_run:
        ts = pd.Timestamp(d)
        ds = ts.strftime("%Y-%m-%d")
        nxt = next_trading_day(tdays, ts)
        if ov_fn is not None:
            if nxt is not None:
                ow_next = ov_fn(nxt)
            elif ts in period_ends:
                ow_next = ov_fn(None, next_after=ts)
            else:
                ow_next = ov_fn(ts)
        else:
            ow_next = 1.0

        park_next = (
            park_weights_at(ts, ow_next, overlay_id=overlay, etf_close=park_close_adj)
            if park_mode else {}
        )
        cur_park_codes = {c for c in park_meta if c in ledger.positions}
        park_changed = bool(park_mode and ts in period_ends and set(park_next.keys()) != cur_park_codes)

        trig_reb = ts in rb_signal_days
        trig_ov = bool(
            ov_fn is not None
            and ts in period_ends
            and ledger.last_overlay_weight is not None
            and (abs(ow_next - ledger.last_overlay_weight) > 1e-9 or park_changed)
        )

        sig_row = sig_panel.loc[ts] if ts in sig_panel.index else None
        st_row = st_m.loc[ts] if ts in st_m.index else None
        buy_row = buy_m.loc[ts] if ts in buy_m.index else None
        sell_row = sell_m.loc[ts] if ts in sell_m.index else None
        vol_today = raw["volume"].loc[ts] if ("volume" in raw and ts in raw["volume"].index) else None
        susp_row = (vol_today.isna() | (vol_today <= 0)) if vol_today is not None else None

        open_row = raw["open"].loc[ts]
        close_row = raw["close"].loc[ts]
        if park_meta and not park_close_raw.empty:
            sub_o = park_open_raw.loc[park_open_raw.index <= ts]
            sub_c = park_close_raw.loc[park_close_raw.index <= ts]
            if not sub_c.empty:
                extra_o = sub_o.ffill().iloc[-1] if not sub_o.empty else sub_c.ffill().iloc[-1]
                extra_c = sub_c.ffill().iloc[-1]
                open_row = pd.concat([open_row, extra_o])
                close_row = pd.concat([close_row, extra_c])

        try:
            ledger.advance_day(
                ts,
                open_row=open_row,
                close_row=close_row,
                costs=cost,
                buyable_row=buy_row,
                sellable_row=sell_row,
                dividends=div_map.get(ds),
                trigger_rebalance=trig_reb,
                trigger_overlay=trig_ov,
                overlay_weight=ow_next,
                signal_row=sig_row,
                st_row=st_row,
                suspended_row=susp_row,
                strategy=strat,
                extra_target_weights=park_next or None,
                etf_codes=set(park_meta.keys()) if park_meta else None,
                etf_cost_one_way=park_cost_ow,
                next_trading_day=nxt,
            )
        except MissingSignalError as exc:
            # 原子保存已推进的完整日期，随后非零退出提醒补信号（绝不静默顺延！）
            if ledger.last_date is not None:
                ledger.save(ledger_path)
            print(f"❌ [{tier}] {exc}", file=sys.stderr)
            return 2

    # 持久化账本 + 导出兼容前端的快照产物
    ledger.save(ledger_path)
    mark_ts = pd.Timestamp(ledger.last_date) if ledger.last_date else asof
    ds_compact = mark_ts.strftime("%Y%m%d")
    names, inds = _name_map(mark_ts)
    for code, (cname, cind) in park_meta.items():
        names.setdefault(code, cname)
        inds.setdefault(code, cind)

    holdings_df = ledger.holdings_frame(names=names, industries=inds)
    holdings_df.to_csv(out / f"holdings_{ds_compact}.csv", encoding="utf-8-sig")

    pending_df = ledger.pending_orders_frame(names=names, industries=inds)
    if ledger.pending is not None:
        pending_df.to_csv(out / f"pending_orders_{ds_compact}.csv", encoding="utf-8-sig")
    # orders_<ds>.csv 保持旧列名兼容；有待执行单时优先落 pending_orders_<ds>.csv
    holdings_df.to_csv(out / f"orders_{ds_compact}.csv", encoding="utf-8-sig")

    eq_df = ledger.equity_frame()
    eq_df.to_csv(out / f"equity_{tier}.csv", index=False, encoding="utf-8-sig")

    trades_df = ledger.trades_frame()
    if not trades_df.empty and names:
        trades_df.insert(3, "name", trades_df["code"].astype(str).map(lambda c: names.get(c, "")))
    trades_df.to_csv(out / f"trades_{tier}.csv", index=False, encoding="utf-8-sig")

    # 信号面板新鲜度体检（仅供状态提示；账本推进本身不再受非调仓日缺口影响）
    px_last = pd.Timestamp(all_tdays.max())
    sig_last = pd.Timestamp(sig_panel.index.max()) if len(sig_panel) else mark_ts
    missing_sig = [d for d in all_tdays[all_tdays > sig_last]]
    lag_days = int((px_last - sig_last).days)
    if missing_sig:
        head = ", ".join(str(pd.Timestamp(d).date()) for d in missing_sig[:6])
        more = f" 等 {len(missing_sig)} 天" if len(missing_sig) > 6 else ""
        print(f"⚠️ [{tier}] 信号面板落后行情 {len(missing_sig)} 个交易日：{head}{more}"
              f"（非调仓日估值不受影响；调仓日前需补齐信号）", file=sys.stderr)

    m = _summary_metrics(eq_df)
    cur_eq = ledger.current_equity()
    invested = float(holdings_df["mv"].sum() / cur_eq) if (cur_eq > 0 and len(holdings_df)) else 0.0
    cash_ratio = round(float(ledger.cash / cur_eq), 6) if cur_eq > 0 else 1.0
    ov_now = ov_fn(mark_ts) if ov_fn is not None else None

    meta = {
        "tier": tier,
        "signal_date": (ledger.last_signal_date or "").replace("-", "") or None,
        "exec_date": ledger.last_exec_date,
        "mark_date": mark_ts.strftime("%Y-%m-%d"),
        "asof": mark_ts.strftime("%Y-%m-%d"),
        "capital": float(ledger.initial_capital),
        "equity": round(float(cur_eq), 2),
        "cash": round(float(ledger.cash), 2),
        "overlay": overlay or None,
        "overlay_weight": ov_now,
        "cash_park": park_mode,
        "lot": ledger.lot_size,
        "cost_profile": PROFILE,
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
        "signal_panel_date": sig_last.strftime("%Y-%m-%d"),
        "price_last_date": px_last.strftime("%Y-%m-%d"),
        "signal_lag_days": lag_days,
        "signal_missing_n": int(len(missing_sig)),
        "signal_missing_dates": [str(pd.Timestamp(d).date()) for d in missing_sig],
        "source": "backtest.paper_ledger.PaperLedger（共享回测规则的不可变增量账本）",
    }
    (out / f"paper_{tier}_{ds_compact}.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8",
    )

    print(
        f"账本推进至 {meta['asof']}（本次新增 {len(days_to_run)} 日）| {tier} "
        f"| 初始 {ledger.initial_capital:,.0f} → 当前权益 {cur_eq:,.0f} | overlay {overlay or '关'}"
    )
    print(
        f"持仓 {meta['n_holdings']} 只 | 实投 {invested*100:.1f}% | 现金 {cash_ratio*100:.1f}%"
        f" | 最后成交 {meta['exec_date'] or '无'} | 累计成交 {meta['n_trades']} 笔"
    )
    if ledger.pending is not None:
        print(
            f"📌 已生成待执行调仓单（信号日 {ledger.pending.signal_date} / {ledger.pending.reason}，"
            f"将于下一交易日开盘执行）→ {out / f'pending_orders_{ds_compact}.csv'}"
        )
    if m["ret"] is not None:
        ann_s = f"{m['ann']*100:+.2f}%" if m["ann"] is not None else "N/A"
        vol_s = f"{m['vol']*100:.1f}%" if m["vol"] is not None else "N/A"
        dd_s = f"{m['max_dd']*100:.1f}%" if m["max_dd"] is not None else "N/A"
        print(
            f"建仓以来（{meta['since']} 起）：收益 {m['ret']*100:+.2f}% | 年化 {ann_s}"
            f" | 波动 {vol_s} | 回撤 {dd_s}"
        )
    if len(holdings_df) and len(holdings_df) <= 30:
        show = holdings_df.drop(columns=["rank"]).copy()
        for c in ("weight_target", "weight_actual", "ret_since_exec"):
            show[c] = (show[c] * 100).round(2)
        for c in ("amount", "mv", "pnl"):
            show[c] = show[c].round(0)
        print(show.to_string())
    print(f"产物: {out}")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--tier", default="yqcore-focus-k8",
                    help="档位名，或 'all' 一次推进全部三档（k8/k15/breadth）")
    ap.add_argument("--capital", type=float, default=None,
                    help="初始本金（缺省按模拟盘默认：k8=10万 / k15=50万 / breadth=1000万）")
    ap.add_argument("--overlay", default="topping-guard", help="传空串关闭")
    ap.add_argument("--asof", default=None,
                    help="YYYYMMDD，缺省 = 行情缓存最新交易日")
    ap.add_argument("--from", dest="start", default=None,
                    help="冷启动开仓日 YYYYMMDD（已有账本时忽略，除非加 --reset）")
    ap.add_argument("--reset", action="store_true",
                    help="显式清空并从开仓日重建账本（谨慎使用）")
    ap.add_argument("--out-dir", default=str(DEFAULT_OUT))
    a = ap.parse_args(argv)

    tiers = list(ALL_YQCORE_TIERS) if a.tier == "all" else [t.strip() for t in a.tier.split(",") if t.strip()]
    base_out = Path(a.out_dir)

    # 1) 真实市场行情与交易日历（唯一时间主轴，多档共享加载一次）
    raw = _raw_px(("open", "close"))
    all_tdays = raw["close"].index
    if len(all_tdays) == 0:
        raise SystemExit("daily_all_a.parquet 为空，无法推进模拟账户")
    if a.asof:
        asof_cap = pd.Timestamp(a.asof)
        tdays = all_tdays[all_tdays <= asof_cap]
    else:
        tdays = all_tdays
    if len(tdays) == 0:
        raise SystemExit(f"行情缓存无 <= {a.asof} 的交易日")
    asof = pd.Timestamp(tdays[-1])

    cost = cal.cost_profile(PROFILE)
    buy_m, sell_m, st_m = _load_masks(raw["close"])
    div_map = _load_dividends_by_date()
    ov_fn, period_ends, _is_weekly = _overlay_helper(a.overlay, tdays)

    worst_rc = 0
    for tier in tiers:
        cap = float(a.capital) if (a.capital is not None and len(tiers) == 1) else float(
            PAPER_DEFAULT_CAPITAL.get(tier, 100000.0)
        )
        rc = _run_one_tier(
            tier,
            capital=cap,
            overlay=a.overlay,
            start=a.start,
            reset=a.reset,
            base_out=base_out,
            raw=raw,
            all_tdays=all_tdays,
            tdays=tdays,
            asof=asof,
            cost=cost,
            buy_m=buy_m,
            sell_m=sell_m,
            st_m=st_m,
            div_map=div_map,
            ov_fn=ov_fn,
            period_ends=period_ends,
        )
        if rc != 0:
            worst_rc = rc
    return worst_rc


if __name__ == "__main__":
    raise SystemExit(main())
