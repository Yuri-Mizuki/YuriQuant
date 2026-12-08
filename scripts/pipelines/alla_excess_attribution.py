"""yqcore 三档超额收益归因：α/β 分解 + Brinson 行业归因（输出 JSON 供 web/ 展示）。

复跑三档生产口径回测（与 ``yqcore_report`` native 视图同源：推荐资金 + 整手 +
topping-guard overlay）拿到每日权重，回答两个问题：
  1. 超额收益有多少来自选股 α、多少只是市场敞口 β？
     —— ``alpha_beta()`` 对上证指数与全A等权各回归一次，α 带 Newey-West t 检验；
  2. 超额在行业内部（选股）还是行业之间（配置）？
     —— ``brinson_attribution()`` vs 全A等权、按申万一级行业分组（Carino 链接）。

输出 ``reports/excess_attribution/attribution.json``（由 ``export_site_data`` 收进前端）。

用法::

    python -m scripts.pipelines.alla_excess_attribution
    python -m scripts.pipelines.alla_excess_attribution --tiers yqcore-focus-k8
"""
from __future__ import annotations

import argparse
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from data.atomic_io import write_json_atomic
from scripts.common.cli_common import setup_logging

log = setup_logging("alla_excess_attribution")

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "reports" / "excess_attribution"
OVERLAY = "topping-guard"


# ---------------------------------------------------------------------------
# 基准权重与行业映射
# ---------------------------------------------------------------------------
def equal_weight_bench(returns_panel: pd.DataFrame) -> pd.DataFrame:
    """全A等权基准的期初权重矩阵：当日有收益的股票各 1/N。

    与 bench_eqw（close.pct_change().mean(axis=1)，NaN 自动跳过）口径一致。
    """
    held = returns_panel.notna()
    return held.div(held.sum(axis=1).replace(0, np.nan), axis=0).fillna(0.0)


def industry_mapping(cov_industry: pd.DataFrame) -> pd.Series:
    """date×code 行业面板 → code → 行业映射（取每只股票最近非空值）。"""
    last = cov_industry.ffill().iloc[-1].dropna()
    if last.empty:  # 面板可能只有历史段，回退取全期首个非空
        last = cov_industry.bfill().iloc[-1].dropna()
    return last


# ---------------------------------------------------------------------------
# 归因主计算（可测：输入全部为内存面板）
# ---------------------------------------------------------------------------
def compute_attribution(dr: pd.Series, weights: pd.DataFrame,
                        base: dict, oos_days: pd.Index) -> dict:
    """α/β（vs 指数 + vs 全A等权）与 Brinson（vs 等权、行业分组）一次性计算。

    Args:
        dr: 组合日收益（已 dropna）。
        weights: 引擎输出的每日权重（res.weights_history）。
        base: load_base() 的 dict（close/cov/bench_index/bench_eqw）。
        oos_days: 回测交易日。

    Returns:
        dict: ab_df（DataFrame，index=基准名）、br_df / br_summary（Brinson）、
              cmp_summary（vs 指数对照指标）。
    """
    from research.attribution import alpha_beta, brinson_attribution
    from research.benchmarks import compare_to_benchmark

    close = base["close"]
    bench_idx = base["bench_index"].reindex(dr.index).dropna()
    bench_eqw = base["bench_eqw"].reindex(dr.index).dropna()

    ab_rows = {}
    for bname, bench in (("vs_上证指数", bench_idx), ("vs_全A等权", bench_eqw)):
        ab = alpha_beta(dr.reindex(bench.index), bench)
        ab_rows[bname] = {
            "alpha_annual": ab["alpha_annual"], "alpha_t_nw": ab["alpha_t_nw"],
            "alpha_p_nw": ab["alpha_p_nw"], "beta": ab["beta"],
            "beta_t_nw": ab["beta_t_nw"], "r2": ab["r2"], "n": ab["n"],
        }
    ab_df = pd.DataFrame(ab_rows).T

    rets_panel = close.pct_change(fill_method=None).loc[oos_days]
    port_w = weights.reindex(index=oos_days, columns=close.columns).fillna(0.0)
    bench_w = equal_weight_bench(rets_panel)
    category = industry_mapping(base["cov"]["industry"])
    br_df, br_summary = brinson_attribution(
        rets_panel, port_w, bench_w, category.to_dict(), freq="M")

    cmp_idx = compare_to_benchmark(dr.reindex(bench_idx.index), bench_idx)
    cmp_summary = {
        "excess_idx": cmp_idx.get("excess_annual", np.nan),
        "te_idx": cmp_idx.get("tracking_error", np.nan),
        "corr_idx": cmp_idx.get("correlation", np.nan),
        "beta_idx": cmp_idx.get("beta", np.nan),
    }
    return {"ab_df": ab_df, "br_df": br_df, "br_summary": br_summary,
            "cmp_summary": cmp_summary}


def excess_series(dr: pd.Series, bench: pd.Series) -> tuple[pd.Series, dict]:
    """相对基准的累计超额净值（周频降采样）+ 逐年超额（复利口径）。"""
    j = pd.concat([dr.rename("p"), bench.rename("b")], axis=1, sort=True).dropna()
    rel = (1 + j["p"]).cumprod() / (1 + j["b"]).cumprod()
    yearly = {}
    for y, sub in j.groupby(j.index.year):
        p = float((1 + sub["p"]).prod() - 1)
        b = float((1 + sub["b"]).prod() - 1)
        yearly[str(int(y))] = {"port": p, "bench": b, "excess": p - b}
    return rel.resample("W-FRI").last().dropna(), yearly


def tier_payload(out: dict, dr: pd.Series, base: dict) -> dict:
    """单档归因结果 → JSON 友好结构。"""
    ab = [{"bench": k.replace("vs_", ""), **{c: float(v) for c, v in r.items()}}
          for k, r in out["ab_df"].iterrows()]
    br = out["br_df"]
    industries = [{"industry": str(k), **{c: float(br.loc[k, c]) for c in br.columns}}
                  for k in br.index if k != "TOTAL"]
    rel, yearly = excess_series(dr, base["bench_eqw"])
    return {
        "alpha_beta": ab,
        "brinson_summary": {k: float(v) for k, v in out["br_summary"].items()},
        "brinson_industry": industries,
        "vs_index": {k: float(v) for k, v in out["cmp_summary"].items()},
        "excess_curve": {"dates": rel.index.strftime("%Y-%m-%d").tolist(),
                         "values": [round(float(v), 4) for v in rel]},
        "excess_yearly": yearly,
    }


# ---------------------------------------------------------------------------
# 主流程
# ---------------------------------------------------------------------------
def main(argv: list[str] | None = None) -> int:
    t0 = time.time()
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--tiers", default="", help="逗号分隔档位；空=三档全部")
    args = ap.parse_args(argv)

    from evaluation import caliber as cal
    from research.alla_common import load_base
    from scripts.reporting.yqcore_report import (
        END_ALIGN,
        LOT,
        NATIVE_CAPITAL,
        PROFILE,
        run_tier_backtest,
    )
    from strategy.registry import TIERS

    names = [x.strip() for x in args.tiers.split(",") if x.strip()] or list(TIERS)
    base = load_base()
    cost = cal.cost_profile(PROFILE)
    tiers: dict[str, dict] = {}
    for name in names:
        res, _ctx, _spec = run_tier_backtest(name, cost, NATIVE_CAPITAL[name], LOT,
                                             overlay=OVERLAY, end_align=END_ALIGN)
        dr = res.daily_returns.dropna()
        out = compute_attribution(dr, res.weights_history, base, dr.index)
        tiers[name] = tier_payload(out, dr, base)
        ab = out["ab_df"].loc["vs_全A等权"]
        bs = out["br_summary"]
        log.info("%s  α(等权) %+.2f%% t %.2f β %.2f | Brinson 配置 %+.2f%% 选择 %+.2f%%",
                 name, ab["alpha_annual"] * 100, ab["alpha_t_nw"], ab["beta"],
                 bs.get("allocation", np.nan) * 100, bs.get("selection", np.nan) * 100)

    payload = {
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M"),
        "end_align": END_ALIGN,
        "overlay": OVERLAY,
        "view": "native",
        "bench_brinson": "全A等权",
        "tiers": tiers,
    }
    OUT.mkdir(parents=True, exist_ok=True)
    write_json_atomic(payload, OUT / "attribution.json")
    log.info("产物 %s（%.0fs）", OUT / "attribution.json", time.time() - t0)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
