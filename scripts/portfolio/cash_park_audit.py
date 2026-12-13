"""`topping-guard` 降仓闲置资金停泊全维度审计（2026-12-13）。

四阶段系统审计，回应「债金趋势防御腿是否经受充分检验」的全部关键问题：
- Stage 1：三档全覆盖 21 相位（breadth uniform/native、k15 uniform/native、k8 native 10万），
           对照 cash / bond_5y / bond_10y / fixed_50_50 / def_bond_gold(W)；附 2019..2026 逐年拆解。
- Stage 2：黄金趋势参数灵敏度与防打脸审计 —— MA{120,150,200,250} × {W,D,M} 切换次数与换手，
           以及 ETF 成本压力（5 / 10 / 27bp）。
- Stage 3：真实历史 PaperLedger 端到端回放（2024-01-02..2025-12-31，覆盖 24-01 微盘崩与 2025 高频降仓），
           核验 10 万 k8 / 50 万 k15 / 200 万 breadth 的真实整手、防穿仓与追踪误差。

用法::
    python -m scripts.portfolio.cash_park_audit
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backtest.calendar import next_trading_day, rebalance_days  # noqa: E402
from backtest.paper_ledger import PaperLedger  # noqa: E402
from config import Config  # noqa: E402
from evaluation import caliber as cal  # noqa: E402
from research.topping_overlay import (  # noqa: E402
    apply_cash_park,
    extended_weights,
    gold_above_ma_series,
    load_etf_prices,
    overlay_plan,
    weekly_weights,
)
from research.topping_overlay import wrap as wrap_overlay  # noqa: E402
from stats.perf import annual_return, max_drawdown, sharpe_ratio  # noqa: E402
from strategy.registry import YQCORE_NATIVE_CAPITAL, get_tier  # noqa: E402

OUT = ROOT / "reports" / "cash_park_audit"
BASE_DIR = cal.BASE_DIR
END = 20261130
PHASES = 21
LOT = 100


def _load_all_park_etfs(adjusted: bool = True) -> tuple[pd.DataFrame, pd.DataFrame]:
    return load_etf_prices(("511010.SH", "511260.SH", "518880.SH"), adjusted=adjusted)


def _eval_dr(dr: pd.Series, bench: pd.Series) -> dict:
    b = bench.reindex(dr.index).fillna(0.0)
    out = {
        "ann": float(annual_return(dr)),
        "sharpe": float(sharpe_ratio(dr)),
        "max_dd": float(abs(max_drawdown(dr))),
        "ann_1923": float(annual_return(dr.loc[:"2023-12-31"])),
        "ann_2426": float(annual_return(dr.loc["2024-01-01":])),
        "ret_2401": float((1.0 + dr.loc["2024-01-01":"2024-02-08"]).prod() - 1.0),
    }
    for y in range(2019, 2027):
        sub = dr[dr.index.year == y]
        if len(sub):
            rp = float((1.0 + sub).prod() - 1.0)
            rb = float((1.0 + b[b.index.year == y]).prod() - 1.0)
            out[f"y{y}"] = rp
            out[f"ex{y}"] = (1.0 + rp) / (1.0 + rb) - 1.0
    return out


def _summarize(df: pd.DataFrame, base_arm: str = "cash") -> pd.DataFrame:
    base = df[df["arm"] == base_arm].set_index("phase")
    rows = []
    for arm, g in df.groupby("arm", sort=False):
        g = g.set_index("phase")
        d_ann = (g["ann"] - base["ann"]) * 100
        d_sr = g["sharpe"] - base["sharpe"]
        d_mdd = (g["max_dd"] - base["max_dd"]) * 100
        row = {
            "arm": arm,
            "ann%": g["ann"].mean() * 100,
            "SR": g["sharpe"].mean(),
            "MDD%": g["max_dd"].mean() * 100,
            "d_ann": d_ann.mean(),
            "win": int((d_ann > 0).sum()),
            "d_SR": d_sr.mean(),
            "d_MDD": d_mdd.mean(),
            "19-23%": g["ann_1923"].mean() * 100,
            "d19-23": (g["ann_1923"] - base["ann_1923"]).mean() * 100,
            "24-26%": g["ann_2426"].mean() * 100,
            "d24-26": (g["ann_2426"] - base["ann_2426"]).mean() * 100,
            "2401%": g["ret_2401"].mean() * 100,
        }
        for y in range(2019, 2027):
            row[f"dy{y}"] = (g[f"y{y}"] - base[f"y{y}"]).mean() * 100
        rows.append(row)
    return pd.DataFrame(rows)


def _run_base_21(tier_id: str, view: str, cost):
    """跑 21 相位纯股票 + topping-guard(无停泊)，返回 [(phase, res), ...]。"""
    spec = get_tier(tier_id)
    ctx = cal.load_context(signal=spec.runnable_signal, window="prod", end=END, execution="open")
    overrides = {}
    if spec.panel is not None:
        ind = pd.read_parquet(BASE_DIR / f"{spec.panel}.parquet")
        overrides[spec.panel] = ind.reindex(index=ctx.pred.index, columns=ctx.pred.columns)

    if view == "native":
        cap = float(YQCORE_NATIVE_CAPITAL[tier_id])
        lot = LOT
        raw_c = pd.read_parquet(BASE_DIR / "close_raw.parquet")
        px = raw_c.reindex(index=ctx.pred.index, columns=ctx.pred.columns).ffill().shift(1)
    else:
        cap = 1.0e6
        lot = None
        px = None

    freq = spec.rebalance_freq
    results = []
    for phase in range(PHASES):
        sd, inner = overlay_plan(ctx.pred.index, freq=freq, overlay_id="topping-guard",
                                 execution="open", phase=phase)
        strat = wrap_overlay(spec.build(**overrides), "topping-guard", inner_dates=inner)
        bt = cal.VectorBacktest(strategy=strat, rebalance_freq=freq, initial_capital=cap, costs=cost)
        res = cal.run_once(bt, ctx, "open", price_panel=px, lot_size=lot,
                           freq=freq, phase=phase, signal_days=sd)
        results.append((phase, res))
    return ctx, results


def stage1_and_stage2(bench: pd.Series, etf_open: pd.DataFrame, etf_close: pd.DataFrame) -> dict:
    cost = cal.cost_profile(cal.get_profile("production").cost)

    park_arms = {
        "cash": None,
        "bond_5y": {"mode": "bond_5y", "bond_code": "511010.SH", "etf_cost_bp": 5.0},
        "bond_10y": {"mode": "bond_5y", "bond_code": "511260.SH", "etf_cost_bp": 5.0},
        "fixed_50_50": {"mode": "fixed_50_50", "bond_code": "511010.SH", "gold_code": "518880.SH", "etf_cost_bp": 5.0},
        "def_gold_W200": {"mode": "def_bond_gold", "bond_code": "511010.SH", "gold_code": "518880.SH", "gold_ma": 200, "park_freq": "W", "etf_cost_bp": 5.0},
    }

    configs = [
        ("breadth_uniform", "yqcore-breadth", "uniform"),
        ("breadth_native", "yqcore-breadth", "native"),
        ("k15_uniform", "yqcore-focus-k15", "uniform"),
        ("k15_native", "yqcore-focus-k15", "native"),
        ("k8_native", "yqcore-focus-k8", "native"),
    ]

    all_summaries: dict[str, pd.DataFrame] = {}
    breadth_uniform_res = None

    for tag, tier_id, view in configs:
        t0 = time.time()
        print(f"\n=== Stage 1: {tag} ({tier_id}, {view}, 21 phases) ===", flush=True)
        ctx, base_list = _run_base_21(tier_id, view, cost)
        if tag == "breadth_uniform":
            breadth_uniform_res = (ctx, base_list)
        rows = []
        for arm_name, pspec in park_arms.items():
            for phase, res in base_list:
                r_use = res if pspec is None else apply_cash_park(
                    res, "topping-guard", etf_open=etf_open, etf_close=etf_close, park_spec_override=pspec
                )
                rows.append({"arm": arm_name, "phase": phase, **_eval_dr(r_use.daily_returns, bench)})
        df = pd.DataFrame(rows)
        df.to_csv(OUT / f"stage1_{tag}_phase21.csv", index=False)
        s = _summarize(df, "cash")
        s.to_csv(OUT / f"stage1_{tag}_summary.csv", index=False)
        all_summaries[tag] = s
        print(f"({time.time() - t0:.1f}s)", flush=True)
        cols_main = ["arm", "ann%", "SR", "MDD%", "d_ann", "win", "d_SR", "d_MDD", "d19-23", "d24-26", "2401%"]
        print(s[cols_main].to_string(index=False, float_format=lambda v: f"{v:.2f}"), flush=True)
        cols_yr = ["arm"] + [f"dy{y}" for y in range(2019, 2027)]
        print("逐年 Δ年化(pp vs cash):", flush=True)
        print(s[cols_yr].to_string(index=False, float_format=lambda v: f"{v:+.2f}"), flush=True)

    # ---- Stage 2：灵敏度（MA × 频率 × 成本）与切换次数统计（在 breadth_uniform 21 相位上） ----
    print("\n=== Stage 2: MA × 频率 × 成本灵敏度（breadth_uniform 21 相位） ===", flush=True)
    ctx_b, res_b = breadth_uniform_res
    idx = ctx_b.pred.index
    w_ov = weekly_weights("topping-guard")
    w_stock = pd.Series([float(w_ov.get(pd.Timestamp(d).to_period("W-FRI"), 1.0)) for d in idx], index=idx)
    idle = (1.0 - w_stock).clip(lower=0.0)

    sens_rows = []
    # 基准 cash
    base_metrics = [_eval_dr(r.daily_returns, bench) for _, r in res_b]
    base_ann = np.mean([m["ann"] for m in base_metrics])
    base_sr = np.mean([m["sharpe"] for m in base_metrics])
    base_mdd = np.mean([m["max_dd"] for m in base_metrics])

    grid_specs = [
        ("bond_5y_5bp", {"mode": "bond_5y", "bond_code": "511010.SH", "etf_cost_bp": 5.0}),
        ("bond_5y_27bp", {"mode": "bond_5y", "bond_code": "511010.SH", "etf_cost_bp": 27.0}),
        ("fixed_50_50_5bp", {"mode": "fixed_50_50", "bond_code": "511010.SH", "gold_code": "518880.SH", "etf_cost_bp": 5.0}),
        ("fixed_50_50_27bp", {"mode": "fixed_50_50", "bond_code": "511010.SH", "gold_code": "518880.SH", "etf_cost_bp": 27.0}),
    ]
    for ma in (120, 150, 200, 250):
        for pf in ("W", "D", "M"):
            grid_specs.append((
                f"MA{ma}_{pf}_5bp",
                {"mode": "def_bond_gold", "bond_code": "511010.SH", "gold_code": "518880.SH",
                 "gold_ma": ma, "park_freq": pf, "etf_cost_bp": 5.0},
            ))
    for bp in (10.0, 27.0):
        grid_specs.append((
            f"MA200_W_{int(bp)}bp",
            {"mode": "def_bond_gold", "bond_code": "511010.SH", "gold_code": "518880.SH",
             "gold_ma": 200, "park_freq": "W", "etf_cost_bp": bp},
        ))

    for name, sp in grid_specs:
        # 统计停泊 ETF 的真实切换天数与年化单边换手
        mode = sp["mode"]
        if mode == "bond_5y":
            wb = idle
            wg = pd.Series(0.0, index=idx)
        elif mode == "fixed_50_50":
            wb = idle * 0.5
            wg = idle * 0.5
        else:
            ab_d = gold_above_ma_series(etf_close, "518880.SH", int(sp["gold_ma"]))
            pf = sp["park_freq"]
            if pf == "D":
                ab = ab_d.shift(1).reindex(idx, method="ffill").fillna(False).astype(bool)
            else:
                pff = "W-FRI" if pf == "W" else "M"
                pflag = ab_d.groupby(ab_d.index.to_period(pff)).last().shift(1).fillna(False)
                ab = pd.Series([bool(pflag.get(pd.Timestamp(d).to_period(pff), False)) for d in idx], index=idx)
            wb = pd.Series(np.where(ab, idle * 0.5, idle), index=idx)
            wg = pd.Series(np.where(ab, idle * 0.5, 0.0), index=idx)
        dw = (wb - wb.shift(1).fillna(0)).abs() + (wg - wg.shift(1).fillna(0)).abs()
        n_switch = int((dw > 1e-6).sum())
        ann_to = float(dw.sum() / (len(idx) / 252.0))

        ms = []
        for _, res in res_b:
            r_use = apply_cash_park(res, "topping-guard", etf_open=etf_open, etf_close=etf_close, park_spec_override=sp)
            ms.append(_eval_dr(r_use.daily_returns, bench))
        ann = float(np.mean([m["ann"] for m in ms]))
        sr = float(np.mean([m["sharpe"] for m in ms]))
        mdd = float(np.mean([m["max_dd"] for m in ms]))
        sens_rows.append({
            "arm": name,
            "ann%": ann * 100,
            "d_ann": (ann - base_ann) * 100,
            "SR": sr,
            "d_SR": sr - base_sr,
            "MDD%": mdd * 100,
            "d_MDD": (mdd - base_mdd) * 100,
            "19-23%": float(np.mean([m["ann_1923"] for m in ms])) * 100,
            "24-26%": float(np.mean([m["ann_2426"] for m in ms])) * 100,
            "y22%": float(np.mean([m["y2022"] for m in ms])) * 100,
            "y26%": float(np.mean([m["y2026"] for m in ms])) * 100,
            "switch_days": n_switch,
            "etf_ann_to": ann_to,
        })
    df_sens = pd.DataFrame(sens_rows)
    df_sens.to_csv(OUT / "stage2_sensitivity.csv", index=False)
    print(df_sens.to_string(index=False, float_format=lambda v: f"{v:.2f}"), flush=True)
    return {"stage1": list(all_summaries.keys()), "n_sens": len(df_sens)}


def stage3_paper_ledger_replay(etf_open_raw: pd.DataFrame, etf_close_raw: pd.DataFrame, etf_close_adj: pd.DataFrame) -> pd.DataFrame:
    """用真实 PaperLedger 端到端回放 2024-01-02..2025-12-31（含微盘崩 + 2025 高频降仓）。"""
    print("\n=== Stage 3: 真实历史 PaperLedger 端到端回放 (2024-01-02..2025-12-31) ===", flush=True)
    from research.alla_common import build_st_mask, load_same_day_masks
    from research.style_returns import month_last, week_last

    raw = {}
    for col in ("open", "close", "volume"):
        df = pd.read_parquet(BASE_DIR / f"{col}_raw.parquet")
        df.index = pd.DatetimeIndex(df.index).normalize()
        df.columns = df.columns.astype(str)
        raw[col] = df

    all_tdays = pd.DatetimeIndex(raw["close"].index).sort_values()
    tdays = all_tdays[(all_tdays >= pd.Timestamp("2024-01-02")) & (all_tdays <= pd.Timestamp("2025-12-31"))]
    buy_m, sell_m = load_same_day_masks()
    buy_m.index = pd.DatetimeIndex(buy_m.index).normalize()
    sell_m.index = pd.DatetimeIndex(sell_m.index).normalize()
    st_m = build_st_mask(raw["close"])
    st_m.index = pd.DatetimeIndex(st_m.index).normalize()

    div_map: dict[str, list[tuple[str, float, float]]] = {}
    div_fp = Path(str(Config.paths()["cache_root"])) / "dividend.parquet"
    if div_fp.exists():
        ddf = pd.read_parquet(div_fp).dropna(subset=["ex_date"]).copy()
        ddf["ex_str"] = pd.to_datetime(ddf["ex_date"], errors="coerce").dt.strftime("%Y-%m-%d")
        ddf = ddf.dropna(subset=["ex_str"])
        cps = pd.to_numeric(ddf.get("cash_per_share_pre_tax"), errors="coerce").fillna(0.0)
        bon = pd.to_numeric(ddf.get("bonus_rate"), errors="coerce").fillna(0.0)
        for ex_s, code, cv, bv in zip(ddf["ex_str"], ddf["code"].astype(str), cps, bon):
            if cv > 0 or bv > 0:
                div_map.setdefault(ex_s, []).append((code, float(cv), float(bv)))

    cost = cal.cost_profile("production")
    ext_w, ov_freq = extended_weights("topping-guard")
    is_weekly = ov_freq.startswith("W")
    period_ends = set(pd.DatetimeIndex((week_last(tdays) if is_weekly else month_last(tdays)).to_numpy()))

    def ov_fn(exec_date, *, next_after=None) -> float:
        per = pd.Timestamp(exec_date).to_period(ov_freq) if exec_date is not None else (pd.Timestamp(next_after).to_period(ov_freq) + 1)
        if per in ext_w.index:
            return float(ext_w.loc[per])
        past = ext_w.loc[ext_w.index <= per]
        return float(past.iloc[-1]) if not past.empty else 1.0

    modes = [
        ("cash", None),
        ("bond_5y", {"mode": "bond_5y", "bond_code": "511010.SH", "etf_cost_bp": 5.0}),
        ("bond_10y", {"mode": "bond_5y", "bond_code": "511260.SH", "etf_cost_bp": 5.0}),
        ("def_gold_W200", {"mode": "def_bond_gold", "bond_code": "511010.SH", "gold_code": "518880.SH", "gold_ma": 200, "park_freq": "W", "etf_cost_bp": 5.0}),
    ]
    tiers = [
        ("yqcore-focus-k8", 100_000.0),
        ("yqcore-focus-k15", 500_000.0),
        ("yqcore-breadth", 2_000_000.0),
    ]

    rows = []
    for tier_id, cap in tiers:
        spec = get_tier(tier_id)
        sig_panel = cal.load_context(signal=spec.runnable_signal, window="prod", end=END, execution="open").pred
        sig_panel.index = pd.DatetimeIndex(sig_panel.index).normalize()
        sig_panel.columns = sig_panel.columns.astype(str)
        overrides = {}
        if spec.panel is not None:
            ind = pd.read_parquet(BASE_DIR / f"{spec.panel}.parquet")
            ind.index = pd.DatetimeIndex(ind.index).normalize()
            ind.columns = ind.columns.astype(str)
            overrides[spec.panel] = ind
        rb_signal_days = set(rebalance_days(tdays, freq=spec.rebalance_freq))

        for mname, pspec in modes:
            strat = spec.build(**overrides)
            ledger = PaperLedger(tier=tier_id, initial_capital=cap, lot_size=LOT)
            park_codes = set()
            if pspec:
                park_codes.add(pspec["bond_code"])
                if pspec.get("gold_code"):
                    park_codes.add(pspec["gold_code"])

            for d in tdays:
                ts = pd.Timestamp(d)
                ds = ts.strftime("%Y-%m-%d")
                nxt = next_trading_day(tdays, ts)
                ow_next = ov_fn(nxt) if nxt is not None else (ov_fn(None, next_after=ts) if ts in period_ends else ov_fn(ts))

                park_next: dict[str, float] = {}
                if pspec and (1.0 - ow_next) > 1e-9:
                    idle = 1.0 - ow_next
                    if pspec["mode"] == "bond_5y":
                        park_next = {pspec["bond_code"]: idle}
                    else:
                        sub_g = etf_close_adj.loc[etf_close_adj.index <= ts]
                        ab = gold_above_ma_series(sub_g, pspec["gold_code"], int(pspec["gold_ma"]))
                        if len(ab) and bool(ab.iloc[-1]):
                            park_next = {pspec["bond_code"]: idle * 0.5, pspec["gold_code"]: idle * 0.5}
                        else:
                            park_next = {pspec["bond_code"]: idle}

                cur_park = {c for c in park_codes if c in ledger.positions}
                park_chg = bool(pspec and ts in period_ends and set(park_next.keys()) != cur_park)
                trig_reb = ts in rb_signal_days
                trig_ov = bool(
                    ts in period_ends
                    and ledger.last_overlay_weight is not None
                    and (abs(ow_next - ledger.last_overlay_weight) > 1e-9 or park_chg)
                )

                open_row = raw["open"].loc[ts]
                close_row = raw["close"].loc[ts]
                if pspec:
                    eo = etf_open_raw.loc[etf_open_raw.index <= ts].ffill().iloc[-1]
                    ec = etf_close_raw.loc[etf_close_raw.index <= ts].ffill().iloc[-1]
                    open_row = pd.concat([open_row, eo])
                    close_row = pd.concat([close_row, ec])

                vol_today = raw["volume"].loc[ts] if ("volume" in raw and ts in raw["volume"].index) else None
                susp_row = (vol_today.isna() | (vol_today <= 0)) if vol_today is not None else None
                ledger.advance_day(
                    ts,
                    open_row=open_row,
                    close_row=close_row,
                    costs=cost,
                    buyable_row=buy_m.loc[ts] if ts in buy_m.index else None,
                    sellable_row=sell_m.loc[ts] if ts in sell_m.index else None,
                    dividends=div_map.get(ds),
                    trigger_rebalance=trig_reb,
                    trigger_overlay=trig_ov,
                    overlay_weight=ow_next,
                    signal_row=sig_panel.loc[ts] if ts in sig_panel.index else None,
                    st_row=st_m.loc[ts] if ts in st_m.index else None,
                    suspended_row=susp_row,
                    strategy=strat,
                    extra_target_weights=park_next or None,
                    next_trading_day=nxt,
                )

            eq = ledger.equity_frame()
            nav = eq["nav"].astype(float)
            dr = nav.pct_change().dropna()
            trades_df = ledger.trades_frame()
            etf_trades = trades_df[trades_df["code"].isin(park_codes)] if not trades_df.empty else trades_df
            etf_cost_yuan = float(etf_trades["cost"].sum()) if not etf_trades.empty else 0.0
            rows.append({
                "tier": tier_id,
                "capital": int(cap),
                "mode": mname,
                "tot_ret%": (float(nav.iloc[-1]) - 1.0) * 100,
                "ann%": float(annual_return(dr)) * 100,
                "SR": float(sharpe_ratio(dr)),
                "MDD%": float(abs(max_drawdown(dr))) * 100,
                "inv_mean%": float(eq["invested_ratio"].mean()) * 100,
                "min_cash": float(eq["cash"].min()),
                "n_trades": len(trades_df),
                "n_etf_trades": len(etf_trades),
                "etf_cost_bp": etf_cost_yuan / cap * 1e4,
            })
    df_rep = pd.DataFrame(rows)
    df_rep.to_csv(OUT / "stage3_paper_ledger_replay.csv", index=False)
    print(df_rep.to_string(index=False, float_format=lambda v: f"{v:.2f}"), flush=True)
    return df_rep


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["all", "12", "3"], default="all")
    args = ap.parse_args(argv)
    OUT.mkdir(parents=True, exist_ok=True)
    bench = pd.read_parquet(BASE_DIR / "bench_eqw.parquet")["ret"]
    bench.index = pd.to_datetime(bench.index)
    etf_open_adj, etf_close_adj = _load_all_park_etfs(adjusted=True)
    etf_open_raw, etf_close_raw = _load_all_park_etfs(adjusted=False)

    if args.stage in ("all", "12"):
        stage1_and_stage2(bench, etf_open_adj, etf_close_adj)
    if args.stage in ("all", "3"):
        stage3_paper_ledger_replay(etf_open_raw, etf_close_raw, etf_close_adj)
    print("\nALL STAGES DONE ->", OUT, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
