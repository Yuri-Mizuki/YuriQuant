"""批次 1.4：定版信号（h1020）的 buffer(20/30) 臂 vs naive top20。

TODO_ARCHIVE 册Ⅲ 批次 1.4：对 1.3 胜出信号加 ``BufferedTopFracLongOnly``
(entry 0.20 / exit 0.30) 对照（882 口径实测 buffer 年化 25.32%/换手 53.9% 优于
naive 24.50%/66.1%）。信号构造与执行口径逐行对齐 ``horizon_mix.py``
（ens_h1h5h10h20 秩平均、T+1 open 可执行、mask 预掩码）。

用法:
    python -m evaluation.signal_ensemble --pred-dir reports/alla_rolling_ortho920tl \
        --out reports/signal_ensemble
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from backtest import calendar as CAL  # noqa: E402
from config.log import setup_logging  # noqa: E402
from data.atomic_io import write_parquet_atomic  # noqa: E402

log = setup_logging("signal_ensemble")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--pred-dir", default="reports/alla_rolling_ortho920tl")
    ap.add_argument("--out", default="reports/signal_ensemble")
    ap.add_argument("--entry", type=float, default=0.20)
    ap.add_argument("--exit", dest="exit_frac", type=float, default=0.30)
    ap.add_argument("--execution", default="open", choices=["close", "open", "vwap"])
    ap.add_argument("--freq", default="M", choices=["M", "W"],
                    help="调仓频率（P2 扫描用）")
    ap.add_argument("--variant", default="h1020", choices=["h1020", "defv", "h1h5"],
                    help="h1020=四 horizon 秩平均；defv=定版 h1020⊕s0.5"
                         "（0.5·rank(h1020)+0.5·rank(slow)，E3 口径复刻）；"
                         "h1h5=gbdt h1+h5 等权秩平均（ens_h1h5 同构造，"
                         "单模型 A/B 臂只训 h1/h5 时用，2026-11-29 加）")
    ap.add_argument("--save-sig", default="",
                    help="把构造出的信号面板落盘（caliber 的 SIGNALS 路径用）。"
                         "慢信号随 panels_neu 重建而变 ⇒ 重建后必须重构造，"
                         "否则 caliber 读到的是旧数据态的定版信号")
    ap.add_argument("--sig-only", action="store_true",
                    help="只构造并落盘信号，不跑回测（省掉两个臂的等待）")
    args = ap.parse_args(argv)

    from backtest.costs import default_costs
    from backtest.engine import VectorBacktest, build_execution_split
    from data.tradability import apply_execution_mask
    from evaluation.horizon_mix import load
    from research import alla_common as AC
    from strategy.cross_section import BufferedTopFracLongOnly, TopFracLongOnly

    pred_dir, dest = Path(args.pred_dir), Path(args.out)
    dest.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    h1, h5 = load(pred_dir, "gbdt__h1"), load(pred_dir, "gbdt__h5")
    if args.variant == "h1h5":
        # ens_h1h5 同口径（rolling_grid_alla stage_ensemble L1500）：gbdt h1+h5
        # 等权秩平均。单模型 A/B 臂（--models gbdt --horizons 1,5）没有
        # ridge/ranker，走不了 --stage ensemble ⇒ 在此复刻同一构造。
        sig = AC.rank_average([h1, h5])
    else:
        h10, h20 = load(pred_dir, "gbdt__h10"), load(pred_dir, "gbdt__h20")
        sig = AC.rank_average([h1, h5, h10, h20])

    base = AC.load_base()
    if args.variant == "defv":
        # 定版 h1020⊕s0.5：0.5·rank(h1020) + 0.5·rank(slow)（fundamental_blend 同口径：
        # trailing 24 月 ICIR、embargo 2 月末、min_cov 0.5、min_months 12）
        from evaluation.fundamental_blend import build_slow_panel
        slow, _slow_max, _w = build_slow_panel(
            base, sig.index, 24, 2, 0.5, 12, log=print)
        sig = 0.5 * sig.rank(axis=1, pct=True) + 0.5 * slow.rank(axis=1, pct=True)
        log.info("定版变体：h1020⊕s0.5 构造完成（slow 面板 %d 日）", slow.shape[0])

    if args.save_sig:
        # 落盘的是**未 shift 的信号**（date × code，收日收盘可得）——与 caliber
        # 的 ``ctx.pred`` 语义一致：T+1 口径由 ``run_once`` 内部 shift(1) 实现。
        # 如在这里就 shift，caliber 会再 shift 一次，等于 T+2 成交。
        p = ROOT / args.save_sig
        p.parent.mkdir(parents=True, exist_ok=True)
        write_parquet_atomic(sig, p)
        log.info("信号已落盘：%s  (%d 日 × %d 股)", p, sig.shape[0], sig.shape[1])
    if args.sig_only:
        log.info("--sig-only：跳过回测（%.1fs）", time.time() - t0)
        return

    close = base["close"]
    mask = base["mask"].astype(bool)
    costs = default_costs()
    fwd = close.pct_change(fill_method=None).reindex(close.index)
    oos_days = sig.index
    fwd = fwd.loc[oos_days]
    mask_oos = mask.reindex(index=oos_days, columns=close.columns).fillna(True)
    bench_idx = base["bench_index"].reindex(oos_days).fillna(0.0)
    bench_eqw = base["bench_eqw"].reindex(oos_days).fillna(0.0)

    exec_split, rb_exec = None, None
    if args.execution != "close":
        fp = pred_dir / "_base" / f"{args.execution}_adj.parquet"
        if not fp.exists():
            raise SystemExit(f"{fp} 缺失：先跑 rolling_grid_alla --stage prep")
        fill = pd.read_parquet(fp)
        firsts = CAL.month_firsts(oos_days)
        pos_ = {d: i for i, d in enumerate(oos_days)}
        rb_signal = {t for t in firsts if pos_[t] + 1 < len(oos_days)}
        rb_exec = {oos_days[pos_[t] + 1] for t in rb_signal}
        # build 收信号日 T，run 收执行日 E=T+1（2026-10-19 口径修复）
        exec_split = build_execution_split(fill, close, rb_signal)

    sig_in = sig.reindex(index=oos_days, columns=close.columns)
    variants = [
        ("naive_top20", lambda: TopFracLongOnly(frac=args.entry, weight_mode="equal")),
        (f"buffer_{int(args.entry * 100)}_{int(args.exit_frac * 100)}",
         lambda: BufferedTopFracLongOnly(args.entry, args.exit_frac)),
    ]
    rows = []
    for name, make_strat in variants:
        bt = VectorBacktest(strategy=make_strat(), rebalance_freq=args.freq,
                            initial_capital=1_000_000.0, costs=costs)
        if exec_split is not None:
            # mask[T] 已含「信号日 T + 执行日 T+1」两天状态 ⇒ 先掩码再位移。
            res = bt.run(apply_execution_mask(sig_in, mask_oos), fwd, horizon=1,
                         rebalance_days=rb_exec, execution_split=exec_split)
        else:
            # T 日收盘成交 ⇒ 用**同日**掩码（mask[T] 只判 T 日）；用 T+1 口径的
            # ``mask_oos`` 会拿未来状态剔股。
            same_day = AC.load_same_day_mask().reindex(
                index=oos_days, columns=close.columns).fillna(True)
            res = bt.run(sig_in, fwd, executable_mask=same_day, horizon=1,
                         rebalance_days=None)
        m = AC.res_metrics(res.daily_returns, bench_idx, res.turnover_series)
        rows.append({"variant": name, "annual": m["annual"],
                     "excess_idx": m["excess"],
                     "excess_eqw": m["annual"] - AC.ann(bench_eqw),
                     "sharpe": m["sharpe"], "ir": m["ir"], "max_dd": m["max_dd"],
                     "turnover": m["turnover"], "n_days": len(res.daily_returns.dropna())})
        log.info("%s | 年化=%.2f%% 超额(指)=%+.2fpp 换手=%.1f%%",
                 name, m["annual"] * 100, m["excess"] * 100, m["turnover"] * 100)

    table = pd.DataFrame(rows)
    table.to_csv(dest / "buffer_arm.csv", index=False, encoding="utf-8-sig")
    print(table.to_string(index=False))
    print(f"完成 {time.time() - t0:.0f}s → {dest}")


if __name__ == "__main__":
    main()
