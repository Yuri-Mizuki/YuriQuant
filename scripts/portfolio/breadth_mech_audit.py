"""breadth rev5 机制证伪审计（A/B/C/D/E 阶段）。

A：慢信号融合权重 λ ∈ {0, .25, .5, .75, 1}，宽度 15%、2W、无 overlay，21 相位。
B：宽度 ∈ {5, 8, 10, 15, 20}% × 频率 ∈ {M, 2W, W}，λ=.5、无 overlay，21 相位。
C：候选臂加阶梯 overlay（topping-guard），21 相位。
D：稳健性门 —— 子区间（2019-23 / 2024-26）、成本 36/45bp、native 2e6 整手、容量。
E：缓冲带 exit ∈ {0.25, 0.30, 0.40, 0.50} 复核（8% W 为主，15% W 补 0.30）。
H：权重方案体检 —— 等权 vs 三种温和倾斜（rank / inv_vol / softmax）。（2026-12-12）

用法：
    python -m scripts.portfolio.breadth_mech_audit --stage a|b|c|d|e|h

产物只落 reports/breadth_mech_audit/。口径：production（27bp 时变 / T+1 open / 1e6 无整手）。
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backtest.metrics import annual_return, max_drawdown  # noqa: E402
from evaluation import caliber as cal  # noqa: E402
from research.topping_overlay import overlay_plan, wrap  # noqa: E402
from strategy.cross_section import BufferedTopFracLongOnly  # noqa: E402

OUT = ROOT / "reports" / "breadth_mech_audit"
PRED = ROOT / "reports" / "alla_rolling_p2_online" / "pred"
CAP = 1.0e6
NATIVE_CAP = 2.0e6
LOT = 100
END = 20261130
EXIT = 0.40
PHASES = 21
#: 子区间切点（2024 起 = 微盘崩 + 微盘占优的分水岭）
SPLIT = "2024-01-01"


def _blend(fast: pd.DataFrame, slow: pd.DataFrame, lam: float) -> pd.DataFrame:
    """与生产 p2_defv 同语义：λ=0/1 退化为单腿，0<λ<1 为秩加权和。"""
    if lam <= 0:
        return fast.rank(axis=1, pct=True)
    if lam >= 1:
        return slow.rank(axis=1, pct=True)
    return (1.0 - lam) * fast.rank(axis=1, pct=True) + lam * slow.rank(axis=1, pct=True)


def _load_base() -> tuple[cal.CaliberContext, object, pd.DataFrame, pd.DataFrame]:
    p = cal.get_profile("production")
    cost = cal.cost_profile(p.cost)
    ctx = cal.load_context(signal="p2_defv", window="prod", end=END, execution="open")
    fast = pd.read_parquet(PRED / "p2_g80r20__h1.parquet")
    slow = pd.read_parquet(PRED / "p2_slow_neu__h1.parquet")
    slow = slow.reindex(index=fast.index, columns=fast.columns)
    return ctx, cost, fast, slow


def _ctx_with(ctx: cal.CaliberContext, panel: pd.DataFrame, name: str) -> cal.CaliberContext:
    panel = panel.reindex(index=ctx.pred.index, columns=ctx.pred.columns)
    return dataclasses.replace(ctx, pred=panel, signal=name,
                               fingerprint=cal.fingerprint_panel(panel))


class TiltBufferedTopFrac(BufferedTopFracLongOnly):
    """等权缓冲带 + 权重倾斜（研究用，不参与生产）。

    持仓**集合**完全由父类决定（缓冲带只吃排名，不看权重），本类只把
    ``1/n`` 换成倾斜分布 ⇒ 与等权臂的差异是干净的"仅权重"对照。
    ``equal`` 走原路径，保证自检时与生产逐位一致。

    三种倾斜都刻意做**温和**：focus 档实测过把权重压给头部（softmax 给第一名
    40%）会亏 2.7~14.9pp，这里测的是"轻微偏心"有没有用，而不是再验一次极端集中。
    """

    def __init__(self, frac_entry: float, frac_exit: float, scheme: str,
                 vol60: pd.DataFrame | None = None):
        super().__init__(frac_entry, frac_exit)
        self.scheme = scheme
        self.vol60 = vol60
        self.name = f"buffered_{frac_entry:.2f}_{frac_exit:.2f}_{scheme}"

    def get_weights_at(self, date: pd.Timestamp, factor_values: pd.Series) -> pd.Series:
        eq = super().get_weights_at(date, factor_values)   # 维护 _prev + 等权
        if eq.empty or self.scheme == "equal":
            return eq
        codes = eq.index
        vals = factor_values.reindex(codes).astype(float)

        if self.scheme == "rank_tilt":
            # 组合内排名线性倾斜：最好 1.25×、最差 0.75×（幅度 ±25%）
            pct = vals.rank(pct=True, method="first")
            raw = 0.75 + 0.5 * (pct - 0.5) * 2.0
        elif self.scheme == "inv_vol":
            # 1/60日波动，权重夹在中位数 ±60% 内，防单票波动异常被放大
            v = (self.vol60.loc[date].reindex(codes) if (
                self.vol60 is not None and date in self.vol60.index)
                else pd.Series(np.nan, index=codes))
            v = v.astype(float).replace(0.0, np.nan)
            v = v.fillna(v.median())
            raw = 1.0 / v
            med = raw.median()
            raw = raw.clip(med * 0.6, med * 1.6)
        elif self.scheme == "softmax_mild":
            # 温和提权头部：exp(0.25·z)，z 截断 ±3，权重夹在均值 0.5~1.8 倍
            z = (vals - vals.mean()) / (vals.std(ddof=0) or 1.0)
            raw = np.exp(0.25 * z.clip(-3.0, 3.0))
            m = float(raw.mean())
            raw = raw.clip(m * 0.5, m * 1.8)
        else:
            raise ValueError(f"未知倾斜方案 {self.scheme!r}")

        raw = raw.replace([np.inf, -np.inf], np.nan).fillna(1.0)
        if not np.isfinite(raw.sum()) or raw.sum() <= 0:
            return eq
        return raw / raw.sum()


def _concentration(res, ctx, freq: str) -> dict:
    """调仓日的单票最大权重与有效只数（1/Σw²），用来看倾斜到底改变了多少集中度。"""
    wh = res.weights_history
    if wh is None or wh.empty:
        return {"w_max": float("nan"), "n_eff": float("nan")}
    reb = set(cal.next_day_rebalance(ctx.pred.index, freq=freq))
    whr = wh.loc[[d for d in wh.index if d in reb]]
    if whr.empty:
        return {"w_max": float("nan"), "n_eff": float("nan")}
    mat = whr.to_numpy(dtype=float)
    mat = mat[mat.sum(axis=1) > 0]
    if mat.size == 0:
        return {"w_max": float("nan"), "n_eff": float("nan")}
    # overlay 会把整体仓位缩到 0.8/0.6，Σw<1 时 1/Σw² 会把有效只数虚增，
    # 先归一成"股票内部的相对权重"再算集中度。
    mat = mat / mat.sum(axis=1, keepdims=True)
    return {"w_max": float(mat.max(axis=1).mean()),
            "n_eff": float((1.0 / np.square(mat).sum(axis=1)).mean())}


def _run_arm_tilt(ctx, cost, frac: float, freq: str, phase: int, scheme: str,
                  vol60: pd.DataFrame | None) -> tuple[dict, object]:
    signal_days, inner_exec = overlay_plan(
        ctx.pred.index, freq=freq, overlay_id="topping-guard",
        execution="open", phase=phase)
    strat = wrap(TiltBufferedTopFrac(frac, EXIT, scheme, vol60), "topping-guard",
                 inner_dates=inner_exec)
    bt = cal.VectorBacktest(strategy=strat, rebalance_freq=freq,
                            initial_capital=CAP, costs=cost)
    res = cal.run_once(bt, ctx, "open", price_panel=None, lot_size=None,
                       freq=freq, phase=phase, signal_days=signal_days)
    m = cal.metrics_row(res, CAP)
    row = {
        "ann": m["ann"], "sharpe": m["sharpe"], "sharpe_arith": m["sharpe_arith"],
        "t_stat": m["sharpe_t_stat"], "max_dd": m["max_dd"],
        "turnover": m["turnover"], "cost_bp": m["cost_bp"],
        "n_active": m["n_active"],
    }
    row.update(_concentration(res, ctx, freq))
    return row, res


def _run_arm(ctx, cost, frac: float, freq: str, phase: int) -> dict:
    strat = BufferedTopFracLongOnly(frac, EXIT)
    bt = cal.VectorBacktest(strategy=strat, rebalance_freq=freq,
                            initial_capital=CAP, costs=cost)
    res = cal.run_once(bt, ctx, "open", price_panel=None, lot_size=None,
                       freq=freq, phase=phase)
    m = cal.metrics_row(res, CAP)
    return {
        "ann": m["ann"], "sharpe": m["sharpe"], "sharpe_arith": m["sharpe_arith"],
        "t_stat": m["sharpe_t_stat"], "max_dd": m["max_dd"],
        "turnover": m["turnover"], "cost_bp": m["cost_bp"],
        "n_active": m["n_active"],
    }


def _summarize(df: pd.DataFrame, base_arm: str) -> pd.DataFrame:
    g = df.groupby("arm", sort=False)
    s = g.agg(ann=("ann", "mean"), sharpe=("sharpe", "mean"),
              max_dd=("max_dd", "mean"), turnover=("turnover", "mean"),
              cost_bp=("cost_bp", "mean")).reset_index()
    b = df[df.arm == base_arm].set_index("phase")
    rows = []
    for arm, sub in g:
        a = sub.set_index("phase")
        d_ann = a["ann"] - b["ann"]
        d_sr = a["sharpe"] - b["sharpe"]
        t_ann = d_ann.mean() / (d_ann.std(ddof=1) / np.sqrt(len(d_ann)))
        t_sr = d_sr.mean() / (d_sr.std(ddof=1) / np.sqrt(len(d_sr)))
        row = s[s.arm == arm].iloc[0].to_dict()
        row.update({
            "base": base_arm,
            "d_ann_pp": d_ann.mean() * 100,
            "t_ann": t_ann,
            "win_ann": int((d_ann > 0).sum()),
            "d_sr": d_sr.mean(),
            "t_sr": t_sr,
            "win_sr": int((d_sr > 0).sum()),
        })
        rows.append(row)
    return pd.DataFrame(rows)


def stage_a(ctx, cost, fast, slow) -> None:
    arms: list[tuple[str, float, pd.DataFrame]] = []
    for lam in (0.0, 0.25, 0.5, 0.75, 1.0):
        if lam == 0.5:
            panel = ctx.pred  # 登记 p2_defv，逐位复现
            name = "lam_0.50_registered"
        else:
            panel = _blend(fast, slow, lam)
            name = f"lam_{lam:.2f}"
        arms.append((name, lam, panel))

    rows = []
    for name, lam, panel in arms:
        c = _ctx_with(ctx, panel, name)
        t0 = time.time()
        for phase in range(PHASES):
            r = _run_arm(c, cost, 0.15, "2W", phase)
            r.update({"arm": name, "lam": lam, "frac": 0.15, "freq": "2W",
                      "phase": phase})
            rows.append(r)
        print(json.dumps({"stage": "a", "arm": name,
                          "sec": round(time.time() - t0, 1)}, ensure_ascii=False),
              flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "stage_a_phase21.csv", index=False)
    s = _summarize(df, "lam_0.50_registered")
    s.to_csv(OUT / "stage_a_summary.csv", index=False)
    print(s.to_string(index=False, float_format=lambda v: f"{v:.4f}"), flush=True)


def _run_arm_overlay(ctx, cost, frac: float, freq: str, phase: int,
                     exit_frac: float = EXIT, capital: float = CAP,
                     lot: int | None = None, px: pd.DataFrame | None = None) -> dict:
    signal_days, inner_exec = overlay_plan(
        ctx.pred.index, freq=freq, overlay_id="topping-guard",
        execution="open", phase=phase)
    strat = wrap(BufferedTopFracLongOnly(frac, exit_frac), "topping-guard",
                 inner_dates=inner_exec)
    bt = cal.VectorBacktest(strategy=strat, rebalance_freq=freq,
                            initial_capital=float(capital), costs=cost)
    res = cal.run_once(bt, ctx, "open", price_panel=px, lot_size=lot,
                       freq=freq, phase=phase, signal_days=signal_days)
    m = cal.metrics_row(res, capital)
    row = {
        "ann": m["ann"], "sharpe": m["sharpe"], "sharpe_arith": m["sharpe_arith"],
        "t_stat": m["sharpe_t_stat"], "max_dd": m["max_dd"],
        "turnover": m["turnover"], "cost_bp": m["cost_bp"],
        "n_active": m["n_active"],
    }
    return row, res


def stage_c(ctx, cost) -> None:
    arms = ((0.08, "W"), (0.15, "W"), (0.15, "2W"))
    rows = []
    for frac, freq in arms:
        name = f"w{int(frac*100):02d}_{freq}_ov"
        t0 = time.time()
        for phase in range(PHASES):
            r, _ = _run_arm_overlay(ctx, cost, frac, freq, phase)
            r.update({"arm": name, "lam": 0.5, "frac": frac, "freq": freq,
                      "overlay": "topping-guard", "phase": phase})
            rows.append(r)
        print(json.dumps({"stage": "c", "arm": name,
                          "sec": round(time.time() - t0, 1)}, ensure_ascii=False),
              flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "stage_c_phase21.csv", index=False)
    s = _summarize(df, "w15_2W_ov")
    s.to_csv(OUT / "stage_c_summary.csv", index=False)
    print(s.to_string(index=False, float_format=lambda v: f"{v:.4f}"), flush=True)


def stage_b(ctx, cost) -> None:
    fracs = (0.05, 0.08, 0.10, 0.15, 0.20)
    freqs = ("M", "2W", "W")
    rows = []
    for frac in fracs:
        for freq in freqs:
            name = f"w{int(frac*100):02d}_{freq}"
            t0 = time.time()
            for phase in range(PHASES):
                r = _run_arm(ctx, cost, frac, freq, phase)
                r.update({"arm": name, "lam": 0.5, "frac": frac, "freq": freq,
                          "phase": phase})
                rows.append(r)
            print(json.dumps({"stage": "b", "arm": name,
                              "sec": round(time.time() - t0, 1)}, ensure_ascii=False),
                  flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "stage_b_phase21.csv", index=False)
    s = _summarize(df, "w15_2W")
    s.to_csv(OUT / "stage_b_summary.csv", index=False)
    print(s.to_string(index=False, float_format=lambda v: f"{v:.4f}"), flush=True)


def _price_panel(ctx: cal.CaliberContext) -> pd.DataFrame:
    """无前视成交价面板：执行日 E 用信号日 T 收盘（与 yqcore_report 同实现）。"""
    raw = pd.read_parquet(cal.BASE_DIR / "close_raw.parquet")
    return (raw.reindex(index=ctx.pred.index, columns=ctx.pred.columns)
            .ffill().shift(1))


def _window_stats(dr: pd.Series) -> dict:
    dr = dr.dropna()
    return {"ann": float(annual_return(dr)),
            "sharpe": float(cal.sharpe_pair(dr)["sharpe"]),
            "max_dd": float(max_drawdown(dr))}


def _capacity(res, ctx: cal.CaliberContext, freq: str, participation: float = 0.10) -> dict:
    """单票权重 × ADV 推容量上限（与 yqcore_report.run_capacity 同口径）。"""
    wh = res.weights_history
    reb = set(cal.next_day_rebalance(ctx.pred.index, freq=freq))
    whr = wh.loc[[d for d in wh.index if d in reb]]
    advs, wts = [], []
    for d, row in whr.iterrows():
        if d not in ctx.amt.index:
            continue
        codes = row.index[row.to_numpy() > 1e-9]
        a = ctx.amt.loc[d].reindex(codes).dropna()
        advs.extend(a.to_numpy())
        wts.extend(row.reindex(a.index).to_numpy())
    adv = pd.Series(advs, dtype=float).dropna()
    wt = pd.Series(wts, dtype=float)
    cap_est = participation * adv.to_numpy() / wt.to_numpy()
    return {"n_hold": float(len(wt) / max(len(whr), 1)),
            "weight_median": float(wt.median()),
            "weight_p90": float(wt.quantile(0.90)),
            "adv_median": float(adv.median()),
            "adv_p10": float(adv.quantile(0.10)),
            "capacity_median": float(np.median(cap_est)),
            "capacity_p10": float(np.quantile(cap_est, 0.10))}


#: 候选臂（C 阶段结论）：现行 / 15%+W / 8%+W
D_ARMS = ((0.15, "2W"), (0.15, "W"), (0.08, "W"))


def _existing(path: Path) -> list[dict]:
    """已落盘的行（支持中断后断点续跑）。"""
    if not path.exists():
        return []
    return pd.read_csv(path).to_dict("records")


def _flush(rows: list[dict], path: Path) -> None:
    pd.DataFrame(rows).to_csv(path, index=False)


def _d_subperiod(ctx, cost, phases: int = PHASES) -> None:
    """D1：全窗 + 子区间（27bp、1e6、无整手）。"""
    path = OUT / "stage_d_subperiod.csv"
    rows = _existing(path)
    done = {str(r["arm"]) for r in rows}
    for frac, freq in D_ARMS:
        name = f"w{int(frac*100):02d}_{freq}_ov"
        if name in done:
            print(json.dumps({"stage": "d1", "arm": name, "skip": True},
                             ensure_ascii=False), flush=True)
            continue
        t0 = time.time()
        for phase in range(phases):
            r, res = _run_arm_overlay(ctx, cost, frac, freq, phase)
            dr = res.daily_returns
            r.update({"arm": name, "frac": frac, "freq": freq, "phase": phase,
                      "cost_bp_assumed": 27.0, "capital": CAP, "lot": 0})
            r.update({f"p1_{k}": v for k, v in
                      _window_stats(dr.loc[:"2023-12-31"]).items()})
            r.update({f"p2_{k}": v for k, v in
                      _window_stats(dr.loc[SPLIT:]).items()})
            rows.append(r)
        _flush(rows, path)
        print(json.dumps({"stage": "d1", "arm": name,
                          "sec": round(time.time() - t0, 1)}, ensure_ascii=False),
              flush=True)


def _d_cost(ctx, phases: int = PHASES) -> None:
    """D2：成本压力 36 / 45bp（在 27bp 基准的滑点上等额加大，回合同比例放大）。"""
    path = OUT / "stage_d_cost.csv"
    rows = _existing(path)
    done = {(str(r["arm"]), float(r["cost_bp_assumed"])) for r in rows}
    for frac, freq in ((0.15, "W"), (0.08, "W")):
        name = f"w{int(frac*100):02d}_{freq}_ov"
        for total_bp in (36.0, 45.0):
            if (name, total_bp) in done:
                print(json.dumps({"stage": "d2", "arm": name, "cost_bp": total_bp,
                                  "skip": True}, ensure_ascii=False), flush=True)
                continue
            slip = 10.0 + (total_bp - 27.0) / 2.0
            c = cal.cost_profile("flat", slippage_bp=slip)
            t0 = time.time()
            for phase in range(phases):
                r, _ = _run_arm_overlay(ctx, c, frac, freq, phase)
                r.update({"arm": name, "frac": frac, "freq": freq, "phase": phase,
                          "cost_bp_assumed": total_bp, "slippage_bp": slip})
                rows.append(r)
            _flush(rows, path)
            print(json.dumps({"stage": "d2", "arm": name, "cost_bp": total_bp,
                              "sec": round(time.time() - t0, 1)}, ensure_ascii=False),
                  flush=True)


def _d_native(ctx, cost, phases: int = PHASES) -> None:
    """D3：native 2e6 + 整手 100 股。"""
    path = OUT / "stage_d_native.csv"
    rows = _existing(path)
    done = {str(r["arm"]) for r in rows}
    px = _price_panel(ctx)
    for frac, freq in D_ARMS:
        name = f"w{int(frac*100):02d}_{freq}_ov"
        if name in done:
            print(json.dumps({"stage": "d3", "arm": name, "skip": True},
                             ensure_ascii=False), flush=True)
            continue
        t0 = time.time()
        for phase in range(phases):
            r, _ = _run_arm_overlay(ctx, cost, frac, freq, phase,
                                    capital=NATIVE_CAP, lot=LOT, px=px)
            r.update({"arm": name, "frac": frac, "freq": freq, "phase": phase,
                      "capital": NATIVE_CAP, "lot": LOT, "n_phases": phases})
            rows.append(r)
        _flush(rows, path)
        print(json.dumps({"stage": "d3", "arm": name,
                          "sec": round(time.time() - t0, 1)}, ensure_ascii=False),
              flush=True)


def _d_capacity(ctx, cost) -> None:
    """D4：容量（phase 0，native 资金下的单票权重 × ADV）。"""
    path = OUT / "stage_d_capacity.csv"
    rows = _existing(path)
    done = {str(r["arm"]) for r in rows}
    px = _price_panel(ctx)
    for frac, freq in D_ARMS:
        name = f"w{int(frac*100):02d}_{freq}_ov"
        if name in done:
            print(json.dumps({"stage": "d4", "arm": name, "skip": True},
                             ensure_ascii=False), flush=True)
            continue
        _, res = _run_arm_overlay(ctx, cost, frac, freq, 0,
                                  capital=NATIVE_CAP, lot=LOT, px=px)
        row = {"arm": name, "frac": frac, "freq": freq, "phase": 0,
               "capital": NATIVE_CAP}
        row.update(_capacity(res, ctx, freq))
        rows.append(row)
        _flush(rows, path)
        print(json.dumps({"stage": "d4", "arm": name}, ensure_ascii=False), flush=True)


def _d_summaries() -> None:
    d1 = pd.read_csv(OUT / "stage_d_subperiod.csv")
    print("\n## subperiod\n" + _summarize(d1, "w15_2W_ov").to_string(
        index=False, float_format=lambda v: f"{v:.4f}"), flush=True)
    _summarize(d1, "w15_2W_ov").to_csv(OUT / "stage_d_subperiod_summary.csv",
                                       index=False)
    # 子区间直接对照：同臂两段年化
    t = d1.groupby("arm").agg(p1_ann=("p1_ann", "mean"), p2_ann=("p2_ann", "mean"),
                              p1_sr=("p1_sharpe", "mean"), p2_sr=("p2_sharpe", "mean"),
                              p1_dd=("p1_max_dd", "mean"), p2_dd=("p2_max_dd", "mean"))
    print("\n## subperiod split\n" + t.to_string(float_format=lambda v: f"{v:.4f}"),
          flush=True)

    cpath = OUT / "stage_d_cost.csv"
    if cpath.exists():
        d2 = pd.read_csv(cpath)
        rows = []
        for (arm, cbp), sub in d2.groupby(["arm", "cost_bp_assumed"], sort=False):
            b = d1[d1.arm == arm].set_index("phase")
            a = sub.set_index("phase")
            rows.append({"arm": arm, "cost_bp": cbp,
                         "ann": a["ann"].mean(), "sharpe": a["sharpe"].mean(),
                         "max_dd": a["max_dd"].mean(),
                         "turnover": a["turnover"].mean(),
                         "d_ann_pp": (a["ann"] - b["ann"]).mean() * 100,
                         "win_ann": int((a["ann"] > b["ann"]).sum())})
        cs = pd.DataFrame(rows)
        cs.to_csv(OUT / "stage_d_cost_summary.csv", index=False)
        print("\n## cost\n" + cs.to_string(index=False,
                                           float_format=lambda v: f"{v:.4f}"),
              flush=True)

    npath = OUT / "stage_d_native.csv"
    if npath.exists():
        d3 = pd.read_csv(npath)
        _summarize(d3, "w15_2W_ov").to_csv(OUT / "stage_d_native_summary.csv",
                                           index=False)
        print("\n## native\n" + _summarize(d3, "w15_2W_ov").to_string(
            index=False, float_format=lambda v: f"{v:.4f}"), flush=True)

    ppath = OUT / "stage_d_capacity.csv"
    if ppath.exists():
        print("\n## capacity\n" + pd.read_csv(ppath).to_string(
            index=False, float_format=lambda v: f"{v:.4f}"), flush=True)


def stage_d(ctx, cost, part: str = "all", phases: int = PHASES) -> None:
    """稳健性四道门（可分段续跑）：subperiod / cost / native / capacity。"""
    if part in ("all", "subperiod"):
        _d_subperiod(ctx, cost, phases)
    if part in ("all", "cost"):
        _d_cost(ctx, phases)
    if part in ("all", "native"):
        _d_native(ctx, cost, phases)
    if part in ("all", "capacity"):
        _d_capacity(ctx, cost)
    _d_summaries()


def stage_e(ctx, cost) -> None:
    """缓冲带 exit 复核（8%+W 主检，15%+W 补 0.30 对照）。"""
    arms = ((0.08, "W", 0.25), (0.08, "W", 0.30), (0.08, "W", 0.50),
            (0.15, "W", 0.30))
    rows = []
    for frac, freq, ex in arms:
        name = f"w{int(frac*100):02d}_{freq}_ov_ex{int(ex*100):02d}"
        t0 = time.time()
        for phase in range(PHASES):
            r, _ = _run_arm_overlay(ctx, cost, frac, freq, phase, exit_frac=ex)
            r.update({"arm": name, "frac": frac, "freq": freq, "exit": ex,
                      "phase": phase})
            rows.append(r)
        print(json.dumps({"stage": "e", "arm": name,
                          "sec": round(time.time() - t0, 1)}, ensure_ascii=False),
              flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "stage_e_phase21.csv", index=False)
    s = _summarize(df, "w08_W_ov_ex30")
    s.to_csv(OUT / "stage_e_summary.csv", index=False)
    print(s.to_string(index=False, float_format=lambda v: f"{v:.4f}"), flush=True)


def stage_f(ctx, cost, fast, slow) -> None:
    """λ_slow × 周频 交互：检验「慢信号是不是周频的前提」。

    15% 宽度、无 overlay、W 频；λ ∈ {0, .25, .5, 1}。
    对照：同 λ 的 2W 结果在 stage_a（仅 λ=.5 在 stage_b）。
    """
    rows = []
    for lam in (0.0, 0.25, 0.5, 1.0):
        if lam == 0.5:
            panel = ctx.pred
            name = "lam_0.50_registered_W"
        else:
            panel = _blend(fast, slow, lam)
            name = f"lam_{lam:.2f}_W"
        c = _ctx_with(ctx, panel, name)
        t0 = time.time()
        for phase in range(PHASES):
            r = _run_arm(c, cost, 0.15, "W", phase)
            r.update({"arm": name, "lam": lam, "frac": 0.15, "freq": "W",
                      "phase": phase})
            rows.append(r)
        print(json.dumps({"stage": "f", "arm": name,
                          "sec": round(time.time() - t0, 1)}, ensure_ascii=False),
              flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "stage_f_phase21.csv", index=False)
    s = _summarize(df, "lam_0.50_registered_W")
    s.to_csv(OUT / "stage_f_summary.csv", index=False)
    print(s.to_string(index=False, float_format=lambda v: f"{v:.4f}"), flush=True)


def period_turnover(df: pd.DataFrame, per_year: dict[str, float]) -> pd.DataFrame:
    """把「每期换手」折算成年化单边换手（乘年调仓次数）。"""
    out = df[["arm", "freq", "turnover", "cost_bp"]].copy()
    out["turnover_annual"] = [r.turnover * per_year[r.freq] for r in out.itertuples()]
    return out


def _variant_plan(idx: pd.DatetimeIndex, freq: str, w: pd.Series,
                  phase: int) -> tuple[pd.DatetimeIndex, set]:
    """按自定义周频倍率序列生成 (signal_days, inner_exec)，与 overlay_plan 同逻辑。

    仅因 overlay 变体参数不在登记表（研究用），故复制其计划逻辑；
    ladder 变体会与生产 ``overlay_plan`` 逐位对照（stage G 首行自检）。
    """
    from research.style_returns import week_last

    msig = pd.DatetimeIndex(cal.rebalance_dates(idx, freq, phase))
    pos = {d: i for i, d in enumerate(idx)}
    inner = {idx[pos[t] + 1] for t in msig if pos[t] + 1 < len(idx)}
    chg = w[w.ne(w.shift(1))].index
    wl = week_last(idx).sort_index()
    extra = pd.DatetimeIndex(wl.reindex(chg - 1, method="ffill").dropna().to_numpy())
    extra = extra[(extra >= idx[0]) & (extra <= idx[-1])]
    return pd.DatetimeIndex(sorted(set(msig) | set(extra))), inner


def _variant_weekly(spec: dict) -> pd.Series:
    """由 spec（登记表参数的副本，可能删掉 extreme_*）算周频倍率。"""
    from research.style_returns import style_weekly
    from research.topping_overlay import weights_from_styles

    styles = style_weekly()
    look = int(round(float(spec.get("lookback_months", 12)) * 52 / 12))
    minp = int(round(float(spec.get("min_periods", 24)) * 52 / 12))
    w = weights_from_styles(styles, spec, look, minp)
    w.index = w.index.to_period("W-FRI")
    return w


def _run_arm_variant(ctx, cost, frac: float, freq: str, phase: int, w: pd.Series,
                     label: str, exit_frac: float = EXIT) -> dict:
    from strategy.overlay import WeightScaleOverlay

    signal_days, inner_exec = _variant_plan(ctx.pred.index, freq, w, phase)
    strat = WeightScaleOverlay(BufferedTopFracLongOnly(frac, exit_frac), w,
                               name=label, inner_dates=inner_exec)
    bt = cal.VectorBacktest(strategy=strat, rebalance_freq=freq,
                            initial_capital=CAP, costs=cost)
    res = cal.run_once(bt, ctx, "open", price_panel=None, lot_size=None,
                       freq=freq, phase=phase, signal_days=signal_days)
    m = cal.metrics_row(res, CAP)
    return {"ann": m["ann"], "sharpe": m["sharpe"], "sharpe_arith": m["sharpe_arith"],
            "t_stat": m["sharpe_t_stat"], "max_dd": m["max_dd"],
            "turnover": m["turnover"], "cost_bp": m["cost_bp"],
            "n_active": m["n_active"]}


def stage_g(ctx, cost) -> None:
    """overlay 倍率变体：阶梯 0.80/0.60（现行）vs 二值 0.80，8% + W。

    阶梯臂直接复用 stage C 的 ``w08_W_ov``（同一实现，本期已自检计划逐位一致），
    只新跑二值臂，省一半机时。
    """
    from research.topping_overlay import overlay_spec

    base = dict(overlay_spec("topping-guard"))
    binary = {k: v for k, v in base.items() if not str(k).startswith("extreme")}

    # 自检：变体计划与生产 overlay_plan 逐位一致
    idx = ctx.pred.index
    sd_ref, inner_ref = overlay_plan(idx, freq="W", overlay_id="topping-guard",
                                     execution="open", phase=0)
    sd_new, inner_new = _variant_plan(idx, "W", _variant_weekly(base), 0)
    ok = (sd_ref.equals(sd_new)) and (inner_ref == inner_new)
    print(json.dumps({"stage": "g", "selfcheck_plan_equal": bool(ok),
                      "n_signal_days": len(sd_new)}, ensure_ascii=False), flush=True)

    w = _variant_weekly(binary)
    rows = []
    t0 = time.time()
    for phase in range(PHASES):
        r = _run_arm_variant(ctx, cost, 0.08, "W", phase, w, "ov_bin80")
        r.update({"arm": "ov_bin80", "frac": 0.08, "freq": "W", "phase": phase})
        rows.append(r)
    print(json.dumps({"stage": "g", "arm": "ov_bin80",
                      "sec": round(time.time() - t0, 1)}, ensure_ascii=False),
          flush=True)
    df = pd.DataFrame(rows)

    src = OUT / "stage_c_phase21.csv"
    if src.exists():
        c = pd.read_csv(src)
        c = c[c.arm == "w08_W_ov"].copy()
        c["arm"] = "ov_ladder"
        df = pd.concat([c, df], ignore_index=True)
    df.to_csv(OUT / "stage_g_phase21.csv", index=False)
    s = _summarize(df, "ov_ladder")
    s.to_csv(OUT / "stage_g_summary.csv", index=False)
    print(s.to_string(index=False, float_format=lambda v: f"{v:.4f}"), flush=True)


def stage_h(ctx, cost, phases: int = 3) -> None:
    """权重方案体检：等权 vs rank_tilt / inv_vol / softmax_mild（8% W + 阶梯 overlay）。

    只跑前 ``phases`` 个相位做**低成本筛查**：同向再上 21 相位，反向即止。
    判据与其余阶段一致 —— 看配对 Δ 的跨相位一致性，不取单格最大值。
    """
    arms = ("equal", "rank_tilt", "inv_vol", "softmax_mild")
    rows = []
    for scheme in arms:
        t0 = time.time()
        for phase in range(phases):
            r, _ = _run_arm_tilt(ctx, cost, 0.08, "W", phase, scheme, ctx.vol60)
            r.update({"arm": scheme, "frac": 0.08, "freq": "W", "phase": phase})
            rows.append(r)
        print(json.dumps({"stage": "h", "arm": scheme,
                          "sec": round(time.time() - t0, 1)}, ensure_ascii=False),
              flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "stage_h_phase.csv", index=False)
    s = _summarize(df, "equal")
    s.to_csv(OUT / "stage_h_summary.csv", index=False)
    print(s.to_string(index=False, float_format=lambda v: f"{v:.4f}"), flush=True)
    c = df.groupby("arm", sort=False).agg(w_max=("w_max", "mean"),
                                          n_eff=("n_eff", "mean")).reset_index()
    c.to_csv(OUT / "stage_h_concentration.csv", index=False)
    print(c.to_string(index=False, float_format=lambda v: f"{v:.4f}"), flush=True)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["a", "b", "c", "d", "e", "f", "g", "h"],
                    required=True)
    ap.add_argument("--phases", type=int, default=None,
                    help="相位个数（默认 a~g 全 21；h 阶段默认只跑 3 个做筛查）")
    ap.add_argument("--part", default="all",
                    choices=["all", "subperiod", "cost", "native", "capacity"],
                    help="d 阶段的分段（中断后可续跑，已完成的臂自动跳过）")
    args = ap.parse_args(argv)
    n_phases = args.phases if args.phases is not None else (3 if args.stage == "h" else PHASES)
    OUT.mkdir(parents=True, exist_ok=True)
    ctx, cost, fast, slow = _load_base()
    print(f"# {ctx.pred.index.min().date()}..{ctx.pred.index.max().date()} "
          f"n_days={ctx.n_days} fingerprint={ctx.fingerprint}", flush=True)
    if args.stage == "a":
        stage_a(ctx, cost, fast, slow)
    elif args.stage == "b":
        stage_b(ctx, cost)
    elif args.stage == "c":
        stage_c(ctx, cost)
    elif args.stage == "d":
        stage_d(ctx, cost, part=args.part, phases=n_phases)
    elif args.stage == "e":
        stage_e(ctx, cost)
    elif args.stage == "f":
        stage_f(ctx, cost, fast, slow)
    elif args.stage == "g":
        stage_g(ctx, cost)
    else:
        stage_h(ctx, cost, phases=n_phases)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
