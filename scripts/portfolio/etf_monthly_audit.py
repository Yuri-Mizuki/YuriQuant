"""etf_monthly（多资产月频轮动）深度审计脚本：
1. 合成防御腿 VectorBacktest vs 真实展开防御腿 PaperLedger 5 相位全回放 (2020-01 ~ 最新)；
   ——检验免费日频 50/50 再平衡与零切换成本到底给回测注了多少水；
2. 防御债标的对照：511010.SH (5年国债) vs 511260.SH (10年国债) vs 静态债金 vs 纯债（全样本 + 前后半段）；
3. 2026-11-28 四项叠改的前后半段消融检验（2020–2022 vs 2023–2026，5 相位均值）：
   base(Top5+静态债金) → +pit3y → +Top3 → +gold_ma200 → +theme_cap=1 → +511260；
4. 执行层高溢价保护闸门审计：信号日 T 当日溢价 prem > 2% / 3% / 5% 时跳过买入（递补 vs 落 DEF），
   实测触发频次、命中标的（QDII）及对 5 相位收益/回撤的影响。

产物落 reports/etf_monthly_audit/。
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
from backtest.engine import build_execution_split  # noqa: E402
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
    DEF_TREND_MA,
    GOLD,
    build_extra_panels,
    defense_level,
    gold_trend_mask,
    level_from_returns,
)
from research.topping_overlay import load_etf_prices  # noqa: E402
from stats.perf import annual_return, max_drawdown, sharpe_ratio  # noqa: E402

OUT_DIR = ROOT / "reports" / "etf_monthly_audit"
START_INT = 20200101
START_TS = pd.Timestamp("2020-01-01")
PHASES = (0, 1, 2, 3, 4)


def _metrics_from_nav(nav: pd.Series) -> dict:
    nav = nav.dropna()
    if len(nav) < 30:
        return {}
    dr = nav.pct_change().dropna()
    ann = float(annual_return(dr))
    sr = float(sharpe_ratio(dr))
    mdd = float(abs(max_drawdown(dr)))
    return {
        "ann": ann,
        "sharpe": sr,
        "maxdd": mdd,
        "calmar": ann / max(mdd, 1e-9),
    }


def _agg_phases(phase_results: list[dict]) -> dict:
    """汇总 5 相位均值与极差（全段 + 2020–2022 前半段 + 2023–2026 后半段）。"""
    def _mean(key: str, sub: str = "full") -> float:
        vals = [r[sub][key] for r in phase_results if r.get(sub) and key in r[sub]]
        return float(np.mean(vals)) if vals else float("nan")

    anns = [r["full"]["ann"] for r in phase_results]
    return {
        "ann": round(_mean("ann", "full") * 100, 2),
        "ann_spread_pp": round((max(anns) - min(anns)) * 100, 2),
        "k1_ann": round(phase_results[0]["full"]["ann"] * 100, 2),
        "sharpe": round(_mean("sharpe", "full"), 3),
        "maxdd": round(_mean("maxdd", "full") * 100, 2),
        "calmar": round(_mean("calmar", "full"), 3),
        "s1_ann": round(_mean("ann", "seg1") * 100, 2),
        "s1_sr": round(_mean("sharpe", "seg1"), 3),
        "s1_mdd": round(_mean("maxdd", "seg1") * 100, 2),
        "s2_ann": round(_mean("ann", "seg2") * 100, 2),
        "s2_sr": round(_mean("sharpe", "seg2"), 3),
        "s2_mdd": round(_mean("maxdd", "seg2") * 100, 2),
        "turnover_ann": round(float(np.mean([r.get("turnover_ann", 0.0) for r in phase_results])), 2),
    }


def run_synthetic_5phases(
    bundle,
    panels: dict,
    spec: dict,
    open_adj: pd.DataFrame,
    close: pd.DataFrame,
    def_ret: pd.Series,
) -> list[dict]:
    """按 VectorBacktest 合成 DEF 口径跑 5 相位 T+1 open。"""
    ex = pd.DataFrame({"DEF": level_from_returns(def_ret)})
    cl = close.join(ex)
    od = open_adj.join(ex)
    idx_sub = close.loc[START_TS:].index
    out = []
    for p in PHASES:
        sig_days = set(CAL.rebalance_days(idx_sub, "M", phase=p))
        spl = build_execution_split(od, cl, sig_days)
        res = run_variant(
            bundle, panels, spec, START_INT, None,
            extra_close=ex,
            rebalance_days=sig_days,
            execution_split=spl,
            execution_shift=True,
        )
        eq = res["equity"].dropna()
        nav = eq / eq.iloc[0]
        years = max(len(nav) / 252.0, 1e-9)
        ann_turn = float(res["avg_turnover"] * res["n_rebalance"] / years)
        out.append({
            "phase": p + 1,
            "full": _metrics_from_nav(nav),
            "seg1": _metrics_from_nav(nav.loc[:"2022-12-31"]),
            "seg2": _metrics_from_nav(nav.loc["2023-01-01":]),
            "turnover_ann": ann_turn,
            "nav": nav,
        })
    return out


def build_signal_targets(
    bundle,
    panels: dict,
    spec: dict,
    close: pd.DataFrame,
    def_ret: pd.Series,
    phase: int,
    *,
    bond_code: str = "511010.SH",
    use_gold: bool = True,
    gold_ma: int | None = DEF_TREND_MA,
    prem_panel: pd.DataFrame | None = None,
    prem_cap: float | None = None,
    prem_mode: str = "def",  # "def" (超溢价权重落防御腿) | "mask" (选标前剔除，递补下一只)
) -> tuple[dict[pd.Timestamp, dict[str, float]], list[dict]]:
    """按严格 PIT 信号日计算目标权重，并把 DEF 展开为真实 ETF（债 + 金）。"""
    panels_use = panels
    prem_hits: list[dict] = []

    if prem_cap is not None and prem_panel is not None and prem_mode == "mask":
        # 选标前把 T 日单日溢价 > prem_cap 的标的置为不可买（严格 PIT，只用当日 prem）
        ok = (prem_panel <= prem_cap) | prem_panel.isna()
        panels_use = dict(panels)
        panels_use["mask"] = panels["mask"] & ok.reindex_like(panels["mask"]).fillna(True)

    ex = pd.DataFrame({"DEF": level_from_returns(def_ret)})
    idx_sub = close.loc[START_TS:].index
    sig_days = list(CAL.rebalance_days(idx_sub, "M", phase=phase))

    # 用非 shift 模式获取每个信号日 T 收盘后基于 <=T 数据算出的目标权重（无前视）
    res_sig = run_variant(
        bundle, panels_use, spec, START_INT, None,
        extra_close=ex,
        rebalance_days=set(sig_days),
        execution_shift=False,
    )
    w_hist = res_sig["weights"]

    # 黄金趋势旗标（注意：在信号日 T 收盘后判定，用 <=T 收盘价，次日 T+1 开盘执行）
    if use_gold and gold_ma is not None:
        g = close[GOLD]
        gold_on = (g > g.rolling(gold_ma).mean()).fillna(True)
    elif use_gold:
        gold_on = pd.Series(True, index=close.index)
    else:
        gold_on = pd.Series(False, index=close.index)

    targets: dict[pd.Timestamp, dict[str, float]] = {}
    for d in sig_days:
        if d not in w_hist.index:
            continue
        raw_w = w_hist.loc[d]
        raw_w = raw_w[raw_w > 1e-9].copy()
        if raw_w.empty:
            continue

        # 统计 prem_mode == "mask" 时哪些头部候选被拦；或 prem_mode == "def" 时直接将高溢价选中标转入 DEF
        if prem_cap is not None and prem_panel is not None and d in prem_panel.index:
            pr_row = prem_panel.loc[d]
            if prem_mode == "def":
                for c in list(raw_w.index):
                    if c in ("DEF", "CASH", bond_code, GOLD):
                        continue
                    v = float(pr_row.get(c, np.nan))
                    if np.isfinite(v) and v > prem_cap:
                        w_move = float(raw_w.pop(c))
                        raw_w["DEF"] = float(raw_w.get("DEF", 0.0)) + w_move
                        prem_hits.append({"date": str(d.date()), "code": c, "prem": round(v, 4), "w": round(w_move, 4)})
            elif prem_mode == "mask":
                # 检查未加闸门前本应排前 3 的高溢价标的
                fac = panels[spec["signal"]].where(panels["mask"]).loc[d].dropna().sort_values(ascending=False)
                for c in fac.index[: spec.get("top_k", 3)]:
                    v = float(pr_row.get(c, np.nan))
                    if np.isfinite(v) and v > prem_cap:
                        prem_hits.append({"date": str(d.date()), "code": str(c), "prem": round(v, 4)})

        # 展开 DEF 为真实债券/黄金 ETF
        tw: dict[str, float] = {}
        for c, wv in raw_w.items():
            if c == "CASH":
                continue
            if c == "DEF":
                on = bool(gold_on.loc[d])
                if on:
                    tw[bond_code] = tw.get(bond_code, 0.0) + float(wv) * 0.5
                    tw[GOLD] = tw.get(GOLD, 0.0) + float(wv) * 0.5
                else:
                    tw[bond_code] = tw.get(bond_code, 0.0) + float(wv)
            else:
                tw[str(c)] = tw.get(str(c), 0.0) + float(wv)
        targets[d] = {k: v for k, v in tw.items() if v > 1e-9}
    return targets, prem_hits


def replay_paper_ledger_5phases(
    bundle,
    panels: dict,
    spec: dict,
    open_all: pd.DataFrame,
    close_all: pd.DataFrame,
    def_ret: pd.Series,
    *,
    bond_code: str = "511010.SH",
    use_gold: bool = True,
    gold_ma: int | None = DEF_TREND_MA,
    costs: TransactionCosts,
    prem_panel: pd.DataFrame | None = None,
    prem_cap: float | None = None,
    prem_mode: str = "def",
) -> tuple[list[dict], list[dict]]:
    """用与实盘 etf_live 相同的 PaperLedger 逐日推进 5 相位（含真实整手/T+1开盘/债金真实切换成本）。"""
    tdays = close_all.loc[START_TS:].index
    all_hits: list[dict] = []
    phase_out: list[dict] = []

    for p in PHASES:
        targets, hits = build_signal_targets(
            bundle, panels, spec, bundle[1], def_ret, p,
            bond_code=bond_code, use_gold=use_gold, gold_ma=gold_ma,
            prem_panel=prem_panel, prem_cap=prem_cap, prem_mode=prem_mode,
        )
        all_hits.extend(hits)
        ledger = PaperLedger(tier=f"etf_p{p+1}", initial_capital=10_000_000.0, lot_size=100)
        for i, d in enumerate(tdays):
            ts = pd.Timestamp(d)
            tw = targets.get(ts)
            trig = tw is not None
            nxt = pd.Timestamp(tdays[i + 1]) if i + 1 < len(tdays) else None
            ledger.advance_day(
                ts,
                open_row=open_all.loc[ts],
                close_row=close_all.loc[ts],
                costs=costs,
                trigger_rebalance=trig,
                target_weights_override=tw,
                next_trading_day=nxt,
            )
        eq_df = ledger.equity_frame()
        # 从首次持仓日开始算净值（剔除月初前几天建仓前的 1.0 现金日，与 VectorBacktest 对齐）
        inv = eq_df["invested_ratio"].astype(float)
        first_pos = inv[inv > 1e-6].index
        if len(first_pos):
            eq_df = eq_df.loc[first_pos[0]:]
        nav = eq_df["nav"].astype(float)
        nav.index = pd.DatetimeIndex(eq_df["date"])
        nav = nav / nav.iloc[0]

        tr = ledger.trades_frame()
        years = max(len(nav) / 252.0, 1e-9)
        if not tr.empty:
            # 近似年化双边换手：总买卖额 / 均净值 / 年数
            avg_eq = float(eq_df["equity"].astype(float).mean())
            ann_turn = float(tr["amount"].astype(float).sum() / max(avg_eq, 1.0) / years)
        else:
            ann_turn = 0.0

        phase_out.append({
            "phase": p + 1,
            "full": _metrics_from_nav(nav),
            "seg1": _metrics_from_nav(nav.loc[:"2022-12-31"]),
            "seg2": _metrics_from_nav(nav.loc["2023-01-01":]),
            "turnover_ann": ann_turn,
            "n_trades": len(tr),
            "nav": nav,
        })
    return phase_out, all_hits


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print("[1/5] 装载 ETF 面板、原始开收盘价与 511260.SH...", flush=True)
    cache = DataCache(create_datasource())
    bundle = load_bundle(cache, WARMUP_BEGIN, None)
    uni, close, amount, _bench = bundle
    raw = cache.read_daily("etf")
    rc = raw["close"].unstack("code").reindex(index=close.index, columns=close.columns)
    ro = raw["open"].unstack("code").reindex(index=close.index, columns=close.columns)
    open_adj = (ro * (close / rc)).astype(float)

    list_day = uni.load_list_day()
    panels_pit3y = build_extra_panels(close, build_panels(close, amount, list_day, min_years=3.0), rc)
    panels_nopit = build_extra_panels(close, build_panels(close, amount, None), rc)

    # 确保 511260.SH 与 511010.SH、518880.SH 的复权开收盘齐全
    eo_extra, ec_extra = load_etf_prices(("511260.SH", "511010.SH", "518880.SH"), adjusted=True)
    open_all = open_adj.copy()
    close_all = close.copy()
    for c in ("511260.SH", "511010.SH", "518880.SH"):
        if c not in close_all.columns and c in ec_extra.columns:
            close_all[c] = ec_extra[c].reindex(close_all.index).ffill()
            open_all[c] = eo_extra[c].reindex(open_all.index).ffill()

    # 构造不同防御腿日收益序列（供 VectorBacktest 信号层波动/DEF 参照）
    def_511010_ma200 = defense_level(close, trend_ma=DEF_TREND_MA)
    ret_511260 = close_all["511260.SH"].pct_change(fill_method=None)
    ret_511010 = close_all["511010.SH"].pct_change(fill_method=None)
    ret_gold = close_all[GOLD].pct_change(fill_method=None)
    on_gold = gold_trend_mask(close, ma=DEF_TREND_MA, rebal_days=None)
    def_511260_ma200 = (0.5 * ret_511260 + 0.5 * ret_gold).where(on_gold, ret_511260)
    def_511010_static = 0.5 * ret_511010 + 0.5 * ret_gold
    def_511260_static = 0.5 * ret_511260 + 0.5 * ret_gold

    # 两种费率口径：实盘 ETF_COSTS (1bp + 5bp = 6bp) vs VectorBacktest 默认 (5bp + 5bp = 10bp)
    cost_live = TransactionCosts(
        commission_rate=float(ETF_SPEC_FINAL["commission_bp"]) / 1e4,
        commission_min=0.0,
        stamp_duty=0.0,
        slippage_bp=float(ETF_SPEC_FINAL["slippage_bp"]),
    )
    cost_vb = TransactionCosts(
        commission_rate=5e-4,
        commission_min=0.1,
        stamp_duty=0.0,
        slippage_bp=5.0,
    )

    spec_prod = dict(PROFILES["monthly"])

    # ---- Stage 1: 合成 DEF (VectorBacktest) vs 真实展开 DEF (PaperLedger) ----
    print("\n[2/5] Stage 1: 合成防御腿(VectorBacktest) vs 真实展开防御腿(PaperLedger, 5相位)...", flush=True)
    syn_5p = run_synthetic_5phases(bundle, panels_pit3y, spec_prod, open_adj, close, def_511010_ma200)
    real_vb_5p, _ = replay_paper_ledger_5phases(
        bundle, panels_pit3y, spec_prod, open_all, close_all, def_511010_ma200,
        bond_code="511010.SH", use_gold=True, gold_ma=DEF_TREND_MA, costs=cost_vb,
    )
    real_live_5p, _ = replay_paper_ledger_5phases(
        bundle, panels_pit3y, spec_prod, open_all, close_all, def_511010_ma200,
        bond_code="511010.SH", use_gold=True, gold_ma=DEF_TREND_MA, costs=cost_live,
    )

    s1_rows = [
        {"mode": "VectorBacktest_synthetic_DEF (10bp)", **_agg_phases(syn_5p)},
        {"mode": "PaperLedger_expanded_DEF (10bp同费)", **_agg_phases(real_vb_5p)},
        {"mode": "PaperLedger_expanded_DEF (6bp实盘费)", **_agg_phases(real_live_5p)},
    ]
    s1_df = pd.DataFrame(s1_rows)
    s1_df.to_csv(OUT_DIR / "stage1_synthetic_vs_ledger.csv", index=False)
    print(s1_df.to_string(index=False))

    # 同时输出 5 相位逐相位明细
    phase_detail = []
    for syn_r, rl_r in zip(syn_5p, real_live_5p):
        phase_detail.append({
            "phase": f"k={syn_r['phase']}",
            "syn_ann": round(syn_r["full"]["ann"] * 100, 2),
            "syn_sr": round(syn_r["full"]["sharpe"], 3),
            "syn_mdd": round(syn_r["full"]["maxdd"] * 100, 2),
            "ledger_ann": round(rl_r["full"]["ann"] * 100, 2),
            "ledger_sr": round(rl_r["full"]["sharpe"], 3),
            "ledger_mdd": round(rl_r["full"]["maxdd"] * 100, 2),
            "delta_ann_pp": round((rl_r["full"]["ann"] - syn_r["full"]["ann"]) * 100, 2),
        })
    pd_df = pd.DataFrame(phase_detail)
    pd_df.to_csv(OUT_DIR / "stage1_phase_detail.csv", index=False)
    print("\n  逐相位明细 (k=1..5):")
    print(pd_df.to_string(index=False))

    # ---- Stage 2: 防御腿标的对照 (511010 vs 511260 vs 纯债 vs 静态债金) ----
    print("\n[3/5] Stage 2: 防御腿对照 (511010 vs 511260, 真实 PaperLedger 6bp)...", flush=True)
    def_variants = [
        ("511010 + gold_MA200 (现行生产)", "511010.SH", True, DEF_TREND_MA, def_511010_ma200),
        ("511260 + gold_MA200 (10Y债+金趋势)", "511260.SH", True, DEF_TREND_MA, def_511260_ma200),
        ("511010 + gold_static (5Y债+静态50/50)", "511010.SH", True, None, def_511010_static),
        ("511260 + gold_static (10Y债+静态50/50)", "511260.SH", True, None, def_511260_static),
        ("511010_only (纯5Y债)", "511010.SH", False, None, ret_511010),
        ("511260_only (纯10Y债)", "511260.SH", False, None, ret_511260),
    ]
    s2_rows = []
    def_phase_map = {}
    for label, bcode, ugold, gma, dret in def_variants:
        res_5p, _ = replay_paper_ledger_5phases(
            bundle, panels_pit3y, spec_prod, open_all, close_all, dret,
            bond_code=bcode, use_gold=ugold, gold_ma=gma, costs=cost_live,
        )
        s2_rows.append({"defense": label, **_agg_phases(res_5p)})
        def_phase_map[label] = [r["full"]["ann"] for r in res_5p]
    # 计算 511260+gold_MA200 相对 511010+gold_MA200 的逐相位胜率
    base_anns = def_phase_map["511010 + gold_MA200 (现行生产)"]
    cand_anns = def_phase_map["511260 + gold_MA200 (10Y债+金趋势)"]
    win_511260 = sum(c > b for c, b in zip(cand_anns, base_anns))
    s2_df = pd.DataFrame(s2_rows)
    s2_df.to_csv(OUT_DIR / "stage2_defense_compare.csv", index=False)
    print(s2_df.to_string(index=False))
    print(f"  511260+MA200 vs 511010+MA200 逐相位胜率: {win_511260}/5, 差值(pp): {[round((c-b)*100, 2) for c, b in zip(cand_anns, base_anns)]}")

    # ---- Stage 3: 2026-11-28 四项叠改的前后半段消融检验 (2020-2022 vs 2023-2026) ----
    print("\n[4/5] Stage 3: 四项叠改前后半段消融 (PaperLedger 6bp, 5相位)...", flush=True)
    base_spec = dict(spec_prod)
    base_spec["top_k"] = 5
    base_spec.pop("theme_cap", None)

    step1_spec = dict(base_spec)  # + pit3y
    step2_spec = dict(step1_spec, top_k=3)  # + top3
    step3_spec = dict(step2_spec)  # + gold_ma200
    step4_spec = dict(step3_spec, theme_cap=1)  # + theme_cap=1 (生产)

    ablation_steps = [
        ("0_base_top5_static5050", panels_nopit, base_spec, "511010.SH", True, None, def_511010_static),
        ("1_+pit3y", panels_pit3y, step1_spec, "511010.SH", True, None, def_511010_static),
        ("2_+top3", panels_pit3y, step2_spec, "511010.SH", True, None, def_511010_static),
        ("3_+gold_ma200", panels_pit3y, step3_spec, "511010.SH", True, DEF_TREND_MA, def_511010_ma200),
        ("4_+theme_cap1 (现生产)", panels_pit3y, step4_spec, "511010.SH", True, DEF_TREND_MA, def_511010_ma200),
        ("5_+bond_511260", panels_pit3y, step4_spec, "511260.SH", True, DEF_TREND_MA, def_511260_ma200),
    ]
    s3_rows = []
    for name, pnl, sp, bcode, ugold, gma, dret in ablation_steps:
        res_5p, _ = replay_paper_ledger_5phases(
            bundle, pnl, sp, open_all, close_all, dret,
            bond_code=bcode, use_gold=ugold, gold_ma=gma, costs=cost_live,
        )
        s3_rows.append({"step": name, **_agg_phases(res_5p)})
    s3_df = pd.DataFrame(s3_rows)
    s3_df.to_csv(OUT_DIR / "stage3_ablation_split_half.csv", index=False)
    print(s3_df.to_string(index=False))

    # ---- Stage 4: 执行层高溢价保护闸门 (T 日单日 prem > 2% / 3% / 5%) ----
    print("\n[5/5] Stage 4: 执行层高溢价保护闸门 (prem > 2% / 3% / 5%, PaperLedger 6bp)...", flush=True)
    prem_daily = panels_pit3y.get("prem")
    s4_rows = []
    all_prem_hits = {}
    prem_cases = [
        ("no_guard (基准)", None, "def"),
        ("prem>2% -> DEF", 0.02, "def"),
        ("prem>3% -> DEF", 0.03, "def"),
        ("prem>5% -> DEF", 0.05, "def"),
        ("prem>2% -> 递补下一只", 0.02, "mask"),
        ("prem>3% -> 递补下一只", 0.03, "mask"),
        ("prem>5% -> 递补下一只", 0.05, "mask"),
    ]
    for label, cap, pmode in prem_cases:
        res_5p, hits = replay_paper_ledger_5phases(
            bundle, panels_pit3y, spec_prod, open_all, close_all, def_511010_ma200,
            bond_code="511010.SH", use_gold=True, gold_ma=DEF_TREND_MA, costs=cost_live,
            prem_panel=prem_daily, prem_cap=cap, prem_mode=pmode,
        )
        agg = _agg_phases(res_5p)
        agg["hits_5p"] = len(hits)
        s4_rows.append({"guard": label, **agg})
        if hits:
            all_prem_hits[label] = hits[:30]
    s4_df = pd.DataFrame(s4_rows)
    s4_df.to_csv(OUT_DIR / "stage4_premium_guard.csv", index=False)
    print(s4_df.to_string(index=False))

    summary = {
        "stage1_synthetic_vs_ledger": s1_rows,
        "stage1_phase_detail": phase_detail,
        "stage2_defense_compare": s2_rows,
        "win_511260_vs_511010": f"{win_511260}/5",
        "stage3_ablation_split_half": s3_rows,
        "stage4_premium_guard": s4_rows,
        "stage4_prem_hits_sample": all_prem_hits,
    }
    (OUT_DIR / "audit_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"\n完成！产物已写入 {OUT_DIR}")


if __name__ == "__main__":
    main()
