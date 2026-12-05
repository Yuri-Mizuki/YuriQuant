"""
因子挖掘 CLI（候选枚举）
========================

跑通「算子空间 + 候选生成 + 批量 IC 检验 + 显著性筛选」闭环。

用法:
    python scripts/factors/mine_factors.py                         # mock 数据（自带信号注入）
    python scripts/factors/mine_factors.py --real                  # 真实数据（需 SDK + 先 update_data）
    python scripts/factors/mine_factors.py --depth 1 --windows 5,10,20
    python scripts/factors/mine_factors.py --top 30 --out reports/mining.csv

GP / NSGA-II 族已判定为支线，其 CLI 在 ``sideline/runners/run_gp_mining.py``
（含华泰 / 国君复现预设）；本入口只做枚举挖掘，不 import ``sideline``。
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from scripts.common.cli_common import add_real_mock_args, setup_logging  # noqa: E402
from scripts.factors.mining_io import (  # noqa: E402
    derive_dataset,
    load_panel,
    merge_library_features,
    record_run,
    save_to_library,
    write_result,
)

log = setup_logging("mine_factors")


def _build_parser() -> argparse.Namespace:
    """构建枚举挖掘 CLI（候选生成 / 三段或滚动复核 / 因子库集成）。"""
    parser = argparse.ArgumentParser(description="YuriQuant 因子挖掘（候选枚举）")
    add_real_mock_args(parser, offline=True, real_help="使用真实数据（默认 mock）")
    parser.add_argument("--begin", type=int, default=None)
    parser.add_argument("--end", type=int, default=None)
    parser.add_argument("--universe", default=None,
                        choices=["hs300", "zz500", "zz1000", "all_a"],
                        help="覆盖 config.universe.default 股票池（不改全局配置，仅影响本次运行）")
    parser.add_argument("--windows", default=None, help="窗口候选，逗号分隔（默认 5,10,20,60）")
    parser.add_argument("--depth", type=int, default=2, choices=[1, 2], help="候选生成深度")
    parser.add_argument("--method", default="spearman", choices=["spearman", "pearson"])
    parser.add_argument("--fdr-q", type=float, default=0.05, help="BH-FDR 显著性水平")
    parser.add_argument("--three-period", action="store_true",
                        help="三段式纪律：train 段算 IC 排序 → valid 段重新算 IC 验证 → "
                             "只保留 valid 段显著的因子（防泄漏，与 GP/ML 同纪律）。"
                             "默认日期 train 22-23 / valid 24 / test 25（真实数据时生效）")
    parser.add_argument("--rolling", type=int, default=None, metavar="N_SPLITS",
                        help="滚动复核挖因子（walk-forward mining）：用 forward_folds 切 "
                             "expanding 前推折，每折 train 段评估候选 → test 段复核 top 候选，"
                             "要求跨折 IC 方向一致且 test 段显著占比达标才标 rolling_significant。"
                             "N_SPLITS>=2（实际折数 N_SPLITS-1）。与 --three-period 互斥。"
                             "可用 --rolling-top-train/--rolling-min-consistent/--rolling-min-sig 微调")
    parser.add_argument("--rolling-top-train", type=int, default=50,
                        help="滚动复核：每折 train 段取 top N 候选进入 test 复核（默认50）")
    parser.add_argument("--rolling-min-consistent", type=float, default=0.6,
                        help="滚动复核：跨折 IC 方向一致率下限（默认0.6）")
    parser.add_argument("--rolling-min-sig", type=float, default=0.3,
                        help="滚动复核：跨折 test 段显著折占比下限（默认0.3）")
    parser.add_argument("--rolling-min-folds", type=int, default=2,
                        help="滚动复核：有效折数下限（默认2）")
    parser.add_argument("--top", type=int, default=20, help="打印前 N 个因子")
    parser.add_argument("--detail-n", type=int, default=50,
                        help="计算 IC衰减/自相关(turnover代理)的 top-N 因子数（默认50）")
    parser.add_argument("--jobs", type=int, default=0,
                        help="并行评估进程数（默认0=CPU核数；1=串行）")
    parser.add_argument("--out", default=None, help="结果 CSV 输出路径")
    # 因子库集成
    parser.add_argument("--save-library", action="store_true", help="把 top-K 候选因子入库（预计算 IC + 回测）")
    parser.add_argument("--use-library", action="store_true", help="把因子库已存因子作为特征，参与本轮挖掘（迭代）")
    parser.add_argument("--library-dataset", default=None,
                        help="因子库数据集名（按数据集分库根）。不填自动推导：真实→<指数>_<年>，mock→mock")
    parser.add_argument("--lib-top", type=int, default=20, help="--save-library 入库的因子数")
    return parser.parse_args()


def main():
    args = _build_parser()

    windows = tuple(int(x) for x in (args.windows or "5,10,20,60").split(",") if x.strip())
    panel, returns_panel = load_panel(args)

    lib_dataset = args.library_dataset
    if lib_dataset is None and (args.save_library or args.use_library):
        lib_dataset = derive_dataset(args)
        log.info("因子库数据集(自动推导): %s", lib_dataset)

    if args.use_library:
        panel = merge_library_features(panel, dataset=lib_dataset)

    features = list(panel.keys())
    log.info("特征: %s", features)

    from factor.mining import dedup_by_formula, evaluate_candidates, generate_candidates
    cands = dedup_by_formula(generate_candidates(features=features, windows=windows, depth=args.depth))
    log.info("生成候选因子数: %d", len(cands))

    n_jobs = args.jobs if args.jobs > 0 else (os.cpu_count() or 1)
    log.info("候选评估并行进程数: %d", n_jobs if n_jobs > 1 else 1)

    if args.three_period and args.real:
        # 三段式纪律：train 段评估 → valid 段验证 → 只保留 valid 显著的
        from factor.cv import split_three_periods
        tr_days, va_days, te_days = split_three_periods(returns_panel.index)
        log.info("三段式：train %d 日 / valid %d 日 / test %d 日",
                 len(tr_days), len(va_days), len(te_days))
        train_panel = {k: v.loc[tr_days] for k, v in panel.items()}
        train_returns = returns_panel.loc[tr_days]
        valid_panel = {k: v.loc[va_days] for k, v in panel.items()}
        valid_returns = returns_panel.loc[va_days]

        # 1. train 段全量评估 + 排序
        log.info("train 段评估候选因子 ...")
        result_train = evaluate_candidates(
            cands, train_panel, train_returns,
            method=args.method, fdr_q=args.fdr_q, verbose=True,
            detail_n=args.detail_n, n_jobs=n_jobs,
        )
        if len(result_train) == 0:
            log.warning("train 段无有效因子")
            result = result_train
        else:
            # 取 train 段 top 3*top（宽进严出）到 valid 段重新评估
            n_valid = min(args.top * 3, len(result_train))
            top_names = result_train.head(n_valid)["name"].tolist()
            cands_valid = [c for c in cands if c.name in set(top_names)]
            log.info("valid 段重新评估 %d 个候选 ...", len(cands_valid))
            result = evaluate_candidates(
                cands_valid, valid_panel, valid_returns,
                method=args.method, fdr_q=args.fdr_q, verbose=True,
                detail_n=args.detail_n, n_jobs=n_jobs,
            )
            # 标注 valid 段是否显著
            if len(result):
                result["ic_train"] = result_train.set_index("name")["ic_mean"] \
                    .reindex(result["name"]).values
                result["t_train"] = result_train.set_index("name")["t_stat"] \
                    .reindex(result["name"]).values
                n_sig = int(result["significant"].sum()) if "significant" in result else 0
                log.info("三段式完成：valid 段显著因子 %d/%d", n_sig, len(result))
    elif args.rolling:
        # 滚动复核挖因子：forward_folds 前推折，每折 train 评估 → test 复核，
        # 跨折 IC 方向一致 + test 显著占比达标才标 rolling_significant
        from factor.mining import rolling_evaluate_candidates
        log.info("滚动复核：n_splits=%d, embargo=5, top_train=%d, "
                 "min_consistent=%.2f, min_sig=%.2f, min_folds=%d",
                 args.rolling, args.rolling_top_train, args.rolling_min_consistent,
                 args.rolling_min_sig, args.rolling_min_folds)
        result = rolling_evaluate_candidates(
            cands, panel, returns_panel,
            n_splits=args.rolling, embargo_days=5,
            method=args.method, fdr_q=args.fdr_q,
            n_jobs=n_jobs, top_train=args.rolling_top_train,
            min_consistent_frac=args.rolling_min_consistent,
            min_sig_frac=args.rolling_min_sig,
            min_folds=args.rolling_min_folds,
            verbose=True,
        )
    else:
        result = evaluate_candidates(
            cands, panel, returns_panel,
            method=args.method, fdr_q=args.fdr_q, verbose=True,
            detail_n=args.detail_n, n_jobs=n_jobs,
        )

    if args.rolling:
        log.info("滚动复核因子数: %d，rolling_significant %d", len(result),
                 int(result["rolling_significant"].sum()) if len(result) else 0)
    else:
        log.info("有效评估因子数: %d，显著因子数(FDR q=%.2f): %d",
                 len(result), args.fdr_q,
                 int(result["significant"].sum()) if len(result) else 0)

    if len(result):
        top = result.head(args.top)
        if args.rolling:
            cols = ["name", "ir_fold", "ic_mean", "n_folds", "consistent_frac",
                    "significant_frac", "direction", "rolling_significant"]
            print("\n===== Top {} 滚动复核因子（按 |IR_fold| 排序，跨折一致）=====".format(args.top))
        else:
            cols = ["name", "ir", "ic_mean", "ic_std", "ic_win_rate",
                    "ic_decay5", "ic_decay10", "autocorr",
                    "t_stat", "p_value", "significant", "n"]
            if args.three_period and args.real and "ic_train" in result.columns:
                cols = ["name", "ic_train", "ic_mean", "t_train", "t_stat",
                        "ir", "ic_win_rate", "significant", "n"]
            print("\n===== Top {} 候选因子（按 |IR| 排序，Alphalens 式标准摘要）=====".format(args.top))
        with pd.option_context("display.max_rows", None, "display.width", 220,
                               "display.float_format", lambda v: f"{v:.4f}"):
            print(top[cols].to_string(index=False))

    if args.save_library:
        save_to_library(result, panel, returns_panel, lib_top=args.lib_top,
                        is_gp=False, dataset=lib_dataset,
                        windows=",".join(str(w) for w in windows), depth=args.depth)

    out_path = write_result(result, args.out, "mining")
    record_run(
        kind="mining",
        result=result,
        params={"real": args.real, "windows": list(windows), "depth": args.depth,
                "three_period": args.three_period, "rolling": args.rolling,
                "jobs": args.jobs},
        out_path=out_path,
    )


if __name__ == "__main__":
    main()
