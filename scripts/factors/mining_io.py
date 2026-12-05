"""因子挖掘脚本的共享 IO：面板装载 / 因子库集成 / 结果落盘 / 实验登记。

两个挖掘入口共用本模块：``scripts.factors.mine_factors``（候选枚举，主线）与
``sideline.runners.run_gp_mining``（GP 族，已支线）。方向只有「支线 → 入口层」，
入口层不得回指 ``sideline``。
"""
from __future__ import annotations

import sys
from datetime import datetime
from pathlib import Path

import pandas as pd

from scripts.common.cli_common import setup_logging

log = setup_logging("factor_mining")


def load_panel(args) -> tuple[dict[str, pd.DataFrame], pd.DataFrame]:
    """按 CLI 开关装载特征面板与次日收益（真实数据 / mock 注入 AR(1) 信号）。"""
    if getattr(args, "real", False):
        from config import Config
        from data.cache_helpers import build_real_panel

        cfg = Config.get()
        if getattr(args, "universe", None):
            cfg["universe"]["default"] = args.universe
            log.info("股票池覆盖: %s（仅本次运行）", args.universe)
        begin = args.begin or cfg["fetch"]["begin_date"]
        end = args.end or cfg.get("end_date")
        return build_real_panel(cfg, begin, end, offline=getattr(args, "offline", False))

    from data.mock import gen_mock_panel_with_signal

    log.info("使用 Mock 数据（注入 AR(1) 动量信号）...")
    panel = gen_mock_panel_with_signal()
    return panel, panel["close"].pct_change().shift(-1)


def derive_dataset(args) -> str:
    """不显式给 ``--library-dataset`` 时按数据来源推导数据集名（按数据集分库根）。"""
    if getattr(args, "real", False):
        from config import Config

        cfg = Config.get()
        idx = cfg["universe"]["index_code"].split(".")[0]  # 000300
        begin = args.begin or cfg["fetch"]["begin_date"]
        end = args.end or cfg.get("end_date") or begin
        yr_b, yr_e = str(begin)[:4], str(end)[:4]
        return f"{idx}_{yr_b}" if yr_b == yr_e else f"{idx}_{yr_b}_{yr_e}"
    return "mock"


def merge_library_features(panel: dict[str, pd.DataFrame],
                           dataset: str | None = None) -> dict[str, pd.DataFrame]:
    """把因子库里已存的因子面板作为新特征并入当前面板（复合因子参与下一轮迭代）。"""
    from research.factor_library import FactorLibrary

    feats = FactorLibrary(dataset=dataset).load_library_features()
    if not feats:
        log.warning("因子库为空，--use-library 跳过")
        return panel
    base_idx = panel["close"].index
    base_cols = panel["close"].columns
    n_add = 0
    for name, fp in feats.items():
        if name in panel:
            continue
        merged = fp.reindex(index=base_idx, columns=base_cols).ffill().bfill()
        if merged.notna().any().any():
            panel[name] = merged
            n_add += 1
    log.info("注入因子库特征 %d 个，参与下一轮挖掘", n_add)
    return panel


def save_to_library(result: pd.DataFrame, panel: dict[str, pd.DataFrame],
                    returns_panel: pd.DataFrame, *, lib_top: int, is_gp: bool,
                    dataset: str | None = None, windows: str = "5,10,20,60",
                    depth: int = 2) -> int:
    """把 top-K 候选因子入库（预计算 IC + 多套回测）。返回入库数量。"""
    from research.factor_library import FactorLibrary

    lib = FactorLibrary(dataset=dataset)
    topk = result.head(lib_top)
    saved = 0
    if is_gp:
        # 统一公式解析器还原（支持 GP 窗口编名语法，不依赖 deap pset / 模块级 prim_map）
        from factor.formula import formula_builder

        feats = list(panel.keys())
        for _, row in topk.iterrows():
            formula = row.get("formula", row.get("name"))
            if not formula:
                continue
            try:
                fp = formula_builder(formula, features=feats)(panel)
            except Exception as e:  # noqa: BLE001 - 单条公式失败不阻断整批入库
                log.warning("GP 因子入库失败 %s: %s", formula, e)
                continue
            if fp is None or fp.empty:
                continue
            lib.register(formula, fp, returns_panel, kind="raw",
                         formula=formula, source="gp:mine_factors")
            saved += 1
    else:
        from factor.synthesis import build_components

        comps = build_components(topk, panel, features=list(panel.keys()),
                                 windows=tuple(int(x) for x in windows.split(",") if x.strip()),
                                 depth=depth)
        for c in comps:
            lib.register(c.name, c.panel, returns_panel, kind="raw",
                         formula=c.name, source="mining:mine_factors")
            saved += 1
    log.info("已入库 %d 个因子", saved)
    return saved


def write_result(result: pd.DataFrame, out: str | None, tag: str) -> Path | None:
    """落盘结果 CSV：显式 ``--out`` 优先，否则写 ``reports/factor_<tag>_<时间>.csv``。"""
    if out:
        path = Path(out)
    elif len(result):
        path = Path("reports") / f"factor_{tag}_{datetime.now():%Y%m%d_%H%M%S}.csv"
    else:
        return None
    path.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(path, index=False)
    log.info("结果已保存: %s", path)
    return path


def record_run(*, kind: str, result: pd.DataFrame, params: dict,
               out_path: Path | None) -> None:
    """实验登记（参数 + 数据指纹 + 指标摘要，统一进 experiments.csv）。"""
    try:
        from data.cache import DataCache
        from data.datasource import create_datasource
        from research.experiments import record_experiment

        fingerprint = DataCache(create_datasource()).get_fingerprint()
        metrics_summary: dict = {}
        if len(result):
            top = result.iloc[0]
            metrics_summary = {
                "n_factors": int(len(result)),
                "top_ic": float(top.get("ic_mean", 0.0) or 0.0),
                "top_t": float(top.get("t_stat", top.get("ir_fold", 0.0)) or 0.0),
                "top_formula": str(top.get("formula", top.get("name", ""))),
            }
        record_experiment(
            kind=kind,
            command=" ".join(sys.argv),
            params=params,
            data_fingerprint=fingerprint,
            result_path=str(out_path or ""),
            metrics=metrics_summary,
        )
    except Exception as e:  # noqa: BLE001 - 实验台账写失败不影响结果
        log.warning("实验记录写入失败（不影响结果）: %s", e)
