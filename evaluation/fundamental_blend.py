"""E3 基本面慢信号 ⊕ 快信号双层融合（信达式分域建模 + 预测层 λ 加权）。

背景（基本面诊断）：基本面弱因期限错配——它对 h20 的 |IC|
弹性 +14% 而量价族为负，且基本面信息偏线性（信达《深度学习揭秘之一：量价与
基本面结合》的结论）。本实验把基本面族（B 族财报 + A 族股东，与保留席位同族）
做成**滚动 ICIR 加权的线性慢信号**（月频更新、 PIT 安全：权重只用 embargo 后
的月末 IC），与既有 gbdt h1/h5 快信号在预测层秩空间加权融合，λ 扫描。

慢信号构造：
  - 因子集 = FUNDAMENTAL_FAMILY_SETS（56 B 族 + 7 A 族，panels_neu 口径）
  - IC 采样 = 月末交易日，spearman(z_i, fwd20)（慢信号配长视野标签）
  - 权重 = trailing {ic_months} 月 ICIR（clip [0,3]，负 ICIR 出局），embargo
    {embargo_months} 个月末；历史不足 {min_months} 个月时退化为等权
  - 合成 = 月初首个交易日的截面加权 nanmean；日频面板 ffill 展开

用法：
    python -m evaluation.fundamental_blend \
        --pred-dir reports/alla_rolling_ortho --out reports/fundamental_blend
"""
import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd

from backtest import calendar as CAL
from backtest.costs import default_costs
from backtest.engine import VectorBacktest, build_execution_split
from research import alla_common as AC
from research.slow_signal import build_slow_panel, load_family_slices, month_lasts  # noqa: F401
from strategy.cross_section import TopFracLongOnly


def main():
    ap = argparse.ArgumentParser(description="E3 基本面慢信号⊕快信号双层融合")
    ap.add_argument("--pred-dir", default="reports/alla_rolling_ortho")
    ap.add_argument("--out", default="reports/fundamental_blend")
    ap.add_argument("--frac", type=float, default=0.10)
    ap.add_argument("--execution", default="open", choices=["close", "open", "vwap"],
                    help="成交价口径（默认 open=T+1 可执行定版；close=乐观上限对照）")
    ap.add_argument("--lambdas", default="0.3,0.5,0.7",
                    help="快信号上叠加慢信号的权重扫描")
    ap.add_argument("--ic-months", type=int, default=24)
    ap.add_argument("--embargo-months", type=int, default=2)
    ap.add_argument("--min-cov", type=float, default=0.5)
    ap.add_argument("--min-months", type=int, default=12)
    ap.add_argument("--panels-subdir", default="panels_neu",
                    help="慢信号因子面板子目录（E5 交叉用 panels_neu_fundind）")
    ap.add_argument("--include-alt-news", action="store_true",
                    help="快讯另类族并入慢信号家族（alt_news_*，2026-10-08）")
    ap.add_argument("--include-holder-dyn", action="store_true",
                    help="慢信号家族并入 holder_dyn 增减持/高管持股 9 因子"
                         "（P5 盘点：mgmt_netbuy 系 h20 IC 0.012~0.013）")
    args = ap.parse_args()
    pred_dir, dest = Path(args.pred_dir), Path(args.out)
    dest.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    h1 = pd.read_parquet(pred_dir / "pred" / "gbdt__h1.parquet")
    h5 = pd.read_parquet(pred_dir / "pred" / "gbdt__h5.parquet")
    h10 = pd.read_parquet(pred_dir / "pred" / "gbdt__h10.parquet")
    h20 = pd.read_parquet(pred_dir / "pred" / "gbdt__h20.parquet")
    print(f"[load] 预测面板就绪 {time.time() - t0:.0f}s", flush=True)

    base = AC.load_base()
    close = base["close"]
    costs = default_costs()
    oos_days = h1.index
    fwd = close.pct_change(fill_method=None).reindex(close.index).loc[oos_days]
    buy_same, sell_same = AC.load_same_day_masks()
    buy_oos = buy_same.reindex(index=oos_days, columns=close.columns).fillna(True)
    sell_oos = sell_same.reindex(index=oos_days, columns=close.columns).fillna(True)
    bench_idx = base["bench_index"].reindex(oos_days).fillna(0.0)
    bench_eqw = base["bench_eqw"].reindex(oos_days).fillna(0.0)

    hold_dyn = {
        "ctrl_change_cnt_60d", "ctrl_hold_ratio", "inner_netbuy_20d",
        "inner_netbuy_60d", "inner_netbuy_cnt_60d", "mgmt_netbuy_20d",
        "mgmt_netbuy_60d", "mgmt_netbuy_cnt_20d", "mgmt_sell_ratio_60d",
    }
    slow, slow_max, weights = build_slow_panel(
        base, oos_days, args.ic_months, args.embargo_months,
        args.min_cov, args.min_months,
        extra_family=(hold_dyn if args.include_holder_dyn else None)
        or ({n for n in pd.read_parquet(AC.ds_root() / "ic_h1.parquet").columns
             if n.startswith("alt_news_")} if args.include_alt_news else None),
        panels_subdir=args.panels_subdir)
    weights.to_csv(dest / "slow_weights.csv", index=False, encoding="utf-8-sig")

    fast = AC.rank_average([h1, h5]).reindex(index=oos_days,
                                              columns=close.columns)
    fast1020 = AC.rank_average([h1, h5, h10, h20]).reindex(index=oos_days,
                                                            columns=close.columns)
    fast_r, fast1020_r = fast.rank(axis=1, pct=True), fast1020.rank(axis=1, pct=True)
    slow_r, slow_max_r = slow.rank(axis=1, pct=True), slow_max.rank(axis=1, pct=True)

    variants = {"baseline_ens_h1h5": fast_r, "slow_only": slow_r,
                "slow_only_max": slow_max_r, "h1020_baseline": fast1020_r}
    for lam in [float(x) for x in args.lambdas.split(",")]:
        variants[f"blend_s{lam:.1f}"] = (1 - lam) * fast_r + lam * slow_r
        variants[f"blendmax_s{lam:.1f}"] = (1 - lam) * fast_r + lam * slow_max_r
    variants[f"h1020_s{float(args.lambdas.split(',')[1]):.1f}"] = (
        0.5 * fast1020_r + float(args.lambdas.split(",")[1]) * slow_r)

    exec_split, rb_exec = None, None
    if args.execution != "close":
        fp = pred_dir / "_base" / f"{args.execution}_adj.parquet"
        if not fp.exists():
            raise SystemExit(f"{fp} 缺失：先跑 scripts.pipelines.base_prep")
        fill = pd.read_parquet(fp)
        firsts = CAL.month_firsts(oos_days)
        pos_ = {d: i for i, d in enumerate(oos_days)}
        rb_signal = {t for t in firsts if pos_[t] + 1 < len(oos_days)}
        rb_exec = {oos_days[pos_[t] + 1] for t in rb_signal}
        # build 收信号日 T，run 收执行日 E=T+1（2026-10-19 口径修复）
        exec_split = build_execution_split(fill, close, rb_signal)
        print(f"[exec] 执行价口径: {args.execution}（fill={fp.name}，{len(rb_exec)} 个）",
              flush=True)

    sfx = {"close": "_close", "open": ""}.get(args.execution, f"_{args.execution}")
    rows_overall, rows_yearly = [], []
    for name, sig in variants.items():
        strat = TopFracLongOnly(frac=args.frac, weight_mode="equal")
        bt = VectorBacktest(strategy=strat, rebalance_freq="M",
                            initial_capital=1_000_000.0, costs=costs)
        if exec_split is not None:
            # 信号只 shift(1)；可交易性交给引擎按方向掩码单边约束
            res = bt.run(sig.shift(1), fwd, horizon=1,
                         buyable_mask=buy_oos, sellable_mask=sell_oos,
                         rebalance_days=rb_exec, execution_split=exec_split)
        else:
            res = bt.run(sig, fwd, horizon=1,
                         buyable_mask=buy_oos, sellable_mask=sell_oos,
                         rebalance_days=None)
        dr = res.daily_returns
        m = AC.res_metrics(dr, bench_idx, res.turnover_series)
        row = {"run_id": name, "annual": m["annual"], "excess_idx": m["excess"],
               "excess_eqw": m["annual"] - AC.ann(bench_eqw),
               "sharpe": m["sharpe"], "max_dd": m["max_dd"],
               "turnover": m["turnover"], "n_days": len(dr.dropna())}
        rows_overall.append(row)
        rows_yearly.extend(AC.yearly_rows(row, dr, bench_idx, res.turnover_series))
        print(f"[{name}] 年化={row['annual'] * 100:.2f}% "
              f"超额(指)={row['excess_idx'] * 100:+.2f}pp "
              f"超额(等权)={row['excess_eqw'] * 100:+.2f}pp "
              f"Sharpe={row['sharpe']:.2f} 回撤={row['max_dd'] * 100:.1f}% "
              f"换手={row['turnover'] * 100:.1f}%", flush=True)

    pd.DataFrame(rows_overall).to_csv(dest / f"metrics_fundamental_blend{sfx}.csv",
                                      index=False, encoding="utf-8-sig")
    pd.DataFrame(rows_yearly).to_csv(dest / f"metrics_yearly{sfx}.csv",
                                     index=False, encoding="utf-8-sig")
    print(f"完成 {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
