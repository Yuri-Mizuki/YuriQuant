"""结构守卫：分层、导入契约、路径、目录与参数一致性。

2026-12-05 合并：一条守卫对应一类破坏，不再按测试域散放（原 5 个文件）。
"""
from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]

_IMPORT_RE = re.compile(r"^\s*(?:from\s+([\w.]+)|import\s+([\w.]+))", re.M)

def _imports_of(path: Path) -> set[str]:
    src = path.read_text(encoding="utf-8")
    roots = set()
    for m in _IMPORT_RE.finditer(src):
        mod = m.group(1) or m.group(2)
        if mod:
            roots.add(mod.split(".")[0])
    return roots

BUSINESS_PKGS = {
    "config", "data", "evaluation", "factor", "model",
    "backtest", "research", "monitoring", "strategy", "scripts",
}

LIBRARY_PKGS = BUSINESS_PKGS - {"scripts"}

def test_library_packages_do_not_import_scripts():
    """库层不得反向依赖入口层（2026-11-29 架构收口）。

    ``evaluation`` 曾从 ``scripts.common.alla_common`` / ``scripts.common.cli_common``
    / ``scripts.portfolio.topping_overlay`` 取件，形成「库 → 入口」倒挂。
    2026-11-29 把这三类共享件晋升到 ``research.alla_common`` /
    ``config.log`` / ``research.topping_overlay``（风格收益同名收敛到
    ``research.style_returns``），本守卫防止回潮。
    """
    offenders = []
    for pkg in LIBRARY_PKGS:
        for f in (ROOT / pkg).rglob("*.py"):
            bad = _imports_of(f) & {"scripts"}
            if bad:
                offenders.append(f"{f.relative_to(ROOT)} -> {sorted(bad)}")
    assert not offenders, "库层反向 import 了入口层 scripts:\n" + "\n".join(offenders)

def test_factor_does_not_import_research():
    """factor 层不得反向依赖 research（IC/NW 统计走 stats）。"""
    offenders = []
    for f in (ROOT / "factor").rglob("*.py"):
        bad = _imports_of(f) & {"research"}
        if bad:
            offenders.append(f"{f.relative_to(ROOT)} -> {sorted(bad)}")
    assert not offenders, "factor -> research 违规:\n" + "\n".join(offenders)

def test_factor_does_not_import_model():
    """factor 层不得反向依赖 model（模型层消费因子层，不能倒挂）。"""
    offenders = []
    for f in (ROOT / "factor").rglob("*.py"):
        bad = _imports_of(f) & {"model"}
        if bad:
            offenders.append(f"{f.relative_to(ROOT)} -> {sorted(bad)}")
    assert not offenders, "factor -> model 违规:\n" + "\n".join(offenders)

def test_mainline_packages_do_not_import_sideline():
    """全主链包（库层 + 入口层）均不得依赖支线 sideline（支线整区可删，主链必须照跑）。"""
    mainline_pkgs = (
        "config", "data", "factor", "model", "backtest",
        "evaluation", "monitoring", "research", "strategy", "stats", "scripts",
    )
    offenders = []
    for pkg in mainline_pkgs:
        p = ROOT / pkg
        if not p.exists():
            continue
        for f in p.rglob("*.py"):
            bad = _imports_of(f) & {"sideline"}
            if bad:
                offenders.append(f"{f.relative_to(ROOT)} -> {sorted(bad)}")
    assert not offenders, "主链反向 import 了支线 sideline:\n" + "\n".join(offenders)

def test_research_does_not_import_evaluation():
    """research 层不得反向依赖 evaluation（evaluation 消费 research，库层保持严格 DAG）。"""
    offenders = []
    for f in (ROOT / "research").rglob("*.py"):
        bad = _imports_of(f) & {"evaluation"}
        if bad:
            offenders.append(f"{f.relative_to(ROOT)} -> {sorted(bad)}")
    assert not offenders, "research -> evaluation 反向循环违规:\n" + "\n".join(offenders)

def test_schedule_tasks_do_not_point_to_sideline():
    """计划任务不得指向支线（支线不参与调度，见 ``sideline/README.md``）。"""
    import yaml

    spec = yaml.safe_load((ROOT / "config" / "schedule.yaml").read_text(encoding="utf-8"))
    offenders = [
        f"{t['key']} -> {t.get('arguments', '')}"
        for t in spec.get("tasks", [])
        if "sideline" in str(t.get("arguments", "")) or "sideline" in str(t.get("command", ""))
    ]
    assert not offenders, "计划任务指向了支线:\n" + "\n".join(offenders)

def test_no_module_level_research_import_in_lower_layers():
    """model / monitoring / sideline 不得在**模块级** import research（守卫 13）。

    research 是实验层：其子模块拖重依赖。上层包（消费方）对其的引用一律**函数级**按需——
    否则 ``import monitoring`` 这类生产入口被连带拖慢，且埋下潜在运行时环。
    AST 区分模块级（col_offset == 0）与函数内 import；子模块直接 import
    （``import research.factor_analysis``）同样算模块级违规。
    """
    import ast

    def _module_level_research(path: Path) -> list[str]:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        hits = []
        for node in ast.walk(tree):
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                if node.col_offset != 0:
                    continue  # 函数/类内的按需引用是合规形态
                if isinstance(node, ast.ImportFrom):
                    root_mod = (node.module or "").split(".")[0]
                else:
                    root_mod = node.names[0].name.split(".")[0] if node.names else ""
                if root_mod == "research":
                    hits.append(f"line {node.lineno}")
        return hits

    offenders = []
    for pkg in ("model", "monitoring", "sideline"):
        for f in sorted((ROOT / pkg).rglob("*.py")):
            hits = _module_level_research(f)
            if hits:
                offenders.append(f"{f.relative_to(ROOT)}: {', '.join(hits)}")
    assert not offenders, (
        "下层包模块级 import research（应降为函数级按需引用）:\n" + "\n".join(offenders))

def test_stats_is_pure():
    """stats/ 只依赖 numpy/pandas/scipy/stdlib，不得 import 任何业务包。"""
    offenders = []
    for f in (ROOT / "stats").rglob("*.py"):
        bad = _imports_of(f) & BUSINESS_PKGS
        if bad:
            offenders.append(f"{f.relative_to(ROOT)} -> {sorted(bad)}")
    assert not offenders, "stats 引入了业务依赖:\n" + "\n".join(offenders)

_HEAVY_DEPS = {"cvxpy", "deap", "lightgbm", "torch", "shap"}

def test_strategy_layer_has_no_upward_or_heavy_deps():
    """strategy/ 是回测引擎的基础件：不得依赖上层包，也不得引入重依赖。"""
    offenders = []
    for f in (ROOT / "strategy").rglob("*.py"):
        bad = _imports_of(f) & ({"sideline", "backtest", "research", "model"} | _HEAVY_DEPS)
        if bad:
            offenders.append(f"{f.relative_to(ROOT)} -> {sorted(bad)}")
    assert not offenders, "strategy 层依赖违规:\n" + "\n".join(offenders)

def test_combination_constraints_live_in_strategy():
    """组合构建约束（无需风险模型）真源在 strategy.constraints，支线不得另立实现。

    行业中性 / 上下限 / 换手投影**不需要协方差**，属"组合构建"而非"组合优化"。
    只有需要 Σ 的 QP / HRP / BL 留在支线（sideline/optimizer，该族已书面关闭）。
    """
    import strategy.constraints as sc

    names = ("build_signal_weights", "neutralize_industry", "apply_bounds",
             "apply_turnover", "apply_constraints")
    for n in names:
        assert hasattr(sc, n), f"strategy.constraints 缺少 {n}"

    # sideline/optimizer 下任何文件都不得重新定义这些算子（防第二实现）
    for f in (ROOT / "sideline" / "optimizer").glob("*.py"):
        src = f.read_text(encoding="utf-8")
        for n in names:
            assert f"def {n}" not in src, (
                f"{f.relative_to(ROOT)} 重新定义了 {n}（真源漂移）")

def test_model_params_live_in_model_layer():
    """模型超参真源在 model.params；scripts 层不得持第二份定义。

    2026-09-11 下沉：原 ``scripts/run_model_portfolio.DEFAULT_MODEL_PARAMS``
    被主实验 ``rolling_grid_alla`` 与生产 ``alla_daily_rank`` **反向 import**
    ——实验入口脚本成了生产链路的依赖库。超参是模型层公共契约，归 ``model/``。
    """
    from model.params import DEFAULT_MODEL_PARAMS

    assert set(DEFAULT_MODEL_PARAMS) == {"gbdt", "ridge", "ranker"}

    offenders = []
    for f in (ROOT / "scripts").rglob("*.py"):
        src = f.read_text(encoding="utf-8")
        if re.search(r"^DEFAULT_MODEL_PARAMS\s*[:=]", src, re.M):
            offenders.append(str(f.relative_to(ROOT)))
    assert not offenders, (
        "scripts 层重新定义了 DEFAULT_MODEL_PARAMS（应 import model.params）:\n"
        + "\n".join(offenders))

def test_experiment_entry_scripts_are_not_imported_by_other_scripts():
    """实验入口脚本不得被其他 scripts 反向 import（防"入口变依赖库"回潮）。

    2026-10-19 架构清理：``rolling_grid_alla`` 原先被 25 个脚本反向 import
    （``load_base`` / ``res_metrics`` / ``FeatureStore`` / ``_rank_average`` …）。
    共享件已下沉 :mod:`research.alla_common`（2026-11-29 由 ``scripts/common``
    晋升库层），本守卫钉住该入口"只进不出"；
    ``run_model_portfolio`` 已随 ``scripts/archive/`` 于 2026-11-18 整体删除（legacy）。
    """
    entry_mods = {"scripts.pipelines.rolling_grid_alla"}
    entry_files = {m.rsplit(".", 1)[-1] + ".py" for m in entry_mods}
    offenders = []
    for f in (ROOT / "scripts").rglob("*.py"):
        if f.name in entry_files:
            continue
        src = f.read_text(encoding="utf-8")
        for mod in entry_mods:
            pkg, leaf = mod.rsplit(".", 1)
            pats = (
                rf"^\s*from\s+{re.escape(mod)}\s+import\b",       # from scripts.pkg.mod import x
                rf"^\s*import\s+{re.escape(mod)}\b",              # import scripts.pkg.mod
                rf"^\s*from\s+{re.escape(pkg)}\s+import\s+[^\n]*\b{re.escape(leaf)}\b",  # from scripts.pkg import mod
            )
            if any(re.search(p, src, re.M) for p in pats):
                offenders.append(f"{f.relative_to(ROOT)} -> {mod}")
    assert not offenders, (
        "实验入口脚本被其他 scripts 反向 import（应改用共享模块）:\n"
        + "\n".join(offenders))

def test_pipelines_do_not_import_builder_clis():
    """生产管线不得直接 import 各个 build_alla_* CLI 脚本（须统一走 scripts.builders.registry）。"""
    pat = re.compile(r"^\s*(?:from|import)\s+scripts\.builders\.build_alla_\w+", re.M)
    offenders = []
    for f in sorted((ROOT / "scripts" / "pipelines").glob("*.py")):
        for m in pat.finditer(f.read_text(encoding="utf-8")):
            offenders.append(f"{f.relative_to(ROOT)}: {m.group(0).strip()}")
    assert not offenders, (
        "pipelines 直接 import 了 builder CLI 脚本（请走 scripts.builders.registry）:\n"
        + "\n".join(offenders))

def test_periods_per_year_single_source():
    """年化常数单一真源：stats 定义，backtest.metrics re-export 同一对象。"""
    import stats
    from backtest import metrics

    assert stats.PERIODS_PER_YEAR == metrics.PERIODS_PER_YEAR == 252

_PRIV_GUARD_PKGS = {"config", "data", "evaluation", "factor", "model", "research",
                    "stats", "strategy", "backtest", "monitoring", "scripts"}

_TESTS_ONLY_PRIVATE: set[tuple[str, str]] = {
    # 私有名前两批收口时保留的"仅测试白盒"用例（仅登记 _PRIV_GUARD_PKGS 主链包）
    ("scripts.pipelines.rolling_grid_alla", "_rebalance_days_validated"),
    ("scripts.pipelines.alla_daily_rank", "_ALPHA_PREFIXES"),
    ("scripts.pipelines.alla_daily_rank", "_CONSTRUCTED_KEYS"),
    ("scripts.pipelines.alla_daily_rank", "_HOLDER_NUM_KEYS"),
    ("scripts.pipelines.alla_daily_rank", "_HOLDER_TOP_KEYS"),
    ("scripts.pipelines.alla_daily_rank", "_PLEDGE_KEYS"),
    # 2026-09-17：单日秩平均（生产集成臂）与实验侧 `_rank_average` 同口径但不可
    # 跨模块 import 私有名，故各写一份；test_alla_daily_rank 逐位比对两者输出。
    ("scripts.pipelines.alla_daily_rank", "_rank_average_single_day"),
    # 2026-09-18 T 扫描/PBO：窗口截断与平均秩是模块内部实现细节，
    # 白盒单测直连验证（防未来函数边界、并列秩取平均）。
    # 2026-11-18：``scripts.evaluation.mf10_t_scan`` 随 HS300 时代下线删除，
    # 该白盒用例同步移除（``stats.pbo._avg_rank`` 仍保留）。
    ("stats.pbo", "_avg_rank"),
    # 2026-09-11 把守卫改为**通用规则**后新暴露的测试白盒用例（生产侧已一并清干净）
    ("backtest.engine", "_apply_tradability_constraints"),
    # 2026-10-13 P1 整手约束：取整函数是引擎内部实现细节，白盒单测直连验证
    # （整手向零取整、不足一手归零、空头方向）。
    ("backtest.engine", "_apply_lot_rounding"),
    ("research.factor_library", "_coerce_date"),
    # 2026-09-12 因子库 schema 统一：列对齐是 registry 序列化的内部实现细节，
    # 生产侧只有 _load_registry/_save_registry 调用；测试需直连它以逐位验证
    # 「补出来的 canonical 列不得被丢弃」这个回归（见 test_factor_library_schema.py）。
    ("research.factor_library", "_align_registry"),
    # 2026-09-15 逐年指标重构：_yearly_rows 是「度量列逐年重算」的唯一实现，
    # 测试直连以验证逐年表不再从整体行继承 excess/ir/turnover。
    ("scripts.pipelines.rolling_grid_alla", "_yearly_rows"),
    # 2026-09-24：altdata / holder_dyn 构建器的白盒回归（另类源字段标准化、
    # PIT 滚动窗口——tests 直连验证实现细节，非跨模块 API 消费）
    ("data.altdata.source_akshare", "_code"),
    ("data.altdata.fetch", "_FILES"),
    ("data.altdata.fetch", "_as_date"),
    ("data.altdata.fetch", "_ts_cst"),
    ("data.altdata.fetch", "_DEDUP_KEYS"),
    ("data.altdata.cninfo_holder", "_to_int_date"),
    # （2026-10-14 清欠：holder_dyn 的 _apply_lag/_rolling_sum_panel 已公开化为
    #  apply_lag/rolling_sum_panel —— 生产跨模块消费，白名单条目随之移除）
    # e2e_backtest 已随 HS300 时代链路于 2026-11-18 下线，白名单条目同步移除
    # 2026-09-24 清欠：以下为守卫在 master 上的存量红灯（各会话白盒用例），
    # 逐条登记而非放行整文件——规则保持"白名单按 (模块, 私有名) 精确放行"
    ("factor.classic", "_rolling_zscore"),
    ("scripts.pipelines.rolling_grid_alla", "_fp"),
    ("scripts.pipelines.rolling_grid_alla", "_fp_match"),
    ("scripts.pipelines.rolling_grid_alla", "_fp_write"),
    ("scripts.pipelines.rolling_grid_alla", "_backtest_fp"),
    # 2026-10-13 清欠（守卫在 master 上的存量红灯，逐条登记而非放行整文件）：
    # 以下均为 **tests 白盒**用例（测试直连内部实现做逐位对拍），非生产跨模块消费。
    ("scripts.pipelines.alla_daily_rank", "_P5_KEYS"),
    ("data.altdata.source_akshare", "_XQ_INNER_TRADE_MAP"),
    ("data.altdata.source_akshare", "_fetch_inner_trade_xq_direct"),
    ("scripts.common.task_scheduler", "_hhmm"),
    ("scripts.common.task_scheduler", "_norm_path"),
    # 2026-10-29 doctor 判据改造：rc 翻人话 + altdata 逐表核对是体检表内部实现，
    # 白盒单测直连喂临时目录做判据对拍（无生产消费者，doctor 只打印）。
    ("scripts.common.task_scheduler", "_rc_hint"),
    ("scripts.common.task_scheduler", "_check_altdata_tables"),
    # 2026-10-26 聚宽看板探针：曾以「无生产消费者」为由放行 4 个名字，但
    # ``scripts/evaluation/top10_sharpe_eval.py`` 一直在 import 它们（生产探针互引），
    # 2026-11-12 已公开化为 cs_ic / rank_panel / resid_ic_np / dup_batch，条目移除。
    # 2026-10-26 登记 master 存量红灯（非本次改动引入）：白盒单测直连
    # （caliber._run_once 已改公开名为 caliber.run_once，条目已移除）。
    # ---- 2026-11-12 存量红灯收口 -------------------------------------------
    # 这一批 13 条全部是 **tests 白盒**：生产侧无跨模块消费者（已逐个 grep 核实，
    # 名字只在「定义模块内部」出现），只有单测直连内部实现做口径对拍。
    # 同批的生产侧 20 个名字已公开化（rank_desc / name_slug / ic_stats /
    # METRIC_COLS / metrics_row / pool_mask / pool_bench / annualized / build_arm /
    # synth_panel / head_excess / weekly_turnover / geo_tstat / long_feature_matrix /
    # monthly_returns / rolling_max_drawdown / run_backtest / run_with_cls /
    # hrp_weights / erc_weights），本字典只保留「确实只给测试看」的那部分。
    # 2026-11-12：`_row_rank_zscore` 已不在本字典 —— 它曾有三份逐字相同的副本
    # （`factor_library` / `dup_audit` / 探针各一），已收敛为公开的
    # `row_rank_zscore`。抄一份实现就让"探针对拍"失去意义，公开化才是正解。
    ("research.factor_library", "_collapse_duplicate_names"),
    ("research.factor_library", "_count_changed"),
    ("research.factor_library", "_family_key"),
    ("scripts.builders.build_alla_alpha_panels", "_upsert_registry"),
    ("scripts.factors.panel_leak_audit", "_staleness"),
    ("scripts.factors.backfill_metadata", "_alpha_formula"),
    ("scripts.factors.backfill_metadata", "_e4_formula"),
    ("scripts.builders.build_alla_event_factors", "_pit_express"),
    ("data.datasource", "_call_with_timeout"),
    ("data.datasource", "_candidate_hosts"),
    ("data.status_guard", "_normalize_date"),
    ("model.predictor", "_stratified_context_sample"),
}

_PRIVATE_IMPORT_EXEMPT_PREFIXES: tuple[str, ...] = ()

def _private_names_from_imports(path: Path) -> set[tuple[str, str]]:
    """提取 ``from <mod> import _x, _y`` 形式的 (mod, 私有名) 对。"""
    import ast

    try:
        tree = ast.parse(path.read_text(encoding="utf-8"))
    except SyntaxError:  # pragma: no cover - 语法错误由别处覆盖
        return set()
    out: set[tuple[str, str]] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module:
            for a in node.names:
                if a.name.startswith("_"):
                    out.add((node.module, a.name))
        elif isinstance(node, ast.Import):
            for a in node.names:
                if a.name.startswith("_"):
                    out.add((a.name.rsplit(".", 1)[0], a.name.rsplit(".", 1)[-1]))
    return out

def test_no_private_names_cross_module():
    """业务包内的私有名不得被**跨模块** import（下划线是"别用"的约定，不是 API）。

    2026-09-11 三轮收口解决了 3 批同类倒挂：
    - P1#3：`data.cache_helpers` 的 2 个 PIT 函数 + `sideline.genetic_mining` 的
      5 个适应度组件（被 10 个 scripts 引用）；
    - 第四批：`scripts` 层生产链 8 处（`rolling_grid_alla.existence_mask` 被生产
      `alla_daily_rank` 用等）；
    - P0+P1：全A 构建管线 7 处（`scripts/builders/*` 内部的
      `add_single_quarter` / `add_ttm_yoy` / `sq_growth_long` / `year_offset` /
      `build_panels` / `pit_holder_num` / `pit_share_holder`）。

    本守卫用**通用 AST 规则**（不再逐个模块列表）自动覆盖新增代码：
    只要不是 tests 白名单、不在豁免前缀内，跨模块 import 私有名即失败。定义模块
    自身内部的私有调用不受影响。
    """
    offenders: list[str] = []
    for f in sorted(ROOT.rglob("*.py")):
        rel = str(f.relative_to(ROOT)).replace("\\", "/")
        if set(f.parts) & {".git", "__pycache__", ".venv", "venv", "node_modules",
                           "_tmp"}:
            continue
        if rel.startswith("reports/") or f.name.startswith("_"):
            continue
        file_mod = rel[:-3].replace("/", ".")
        if file_mod.endswith(".__init__"):
            file_mod = file_mod[: -len(".__init__")]
        is_test = rel.startswith("tests/")
        for mod, name in _private_names_from_imports(f):
            if mod.split(".")[0] not in _PRIV_GUARD_PKGS:
                continue
            if mod == file_mod:                      # 自身模块，非跨模块
                continue
            if mod.startswith(_PRIVATE_IMPORT_EXEMPT_PREFIXES):
                continue
            if is_test and (mod, name) in _TESTS_ONLY_PRIVATE:
                continue
            offenders.append(f"{rel}: from {mod} import {name}")
    assert not offenders, (
        "跨模块 import 了私有名（请公开化后再引用）:\n" + "\n".join(offenders))

def test_frozen_recipe_stays_consistent_across_layers():
    """冻结配方（训练窗/折数/质量窗/最少训练日）在三处声明必须一致。

    `settings.model_portfolio`（生产控制面）与 `rolling_grid_alla`
    （实验真源）各写了一份数字、并在注释里互相声明"必须一致"；`alla_daily_rank`
    同样镜像了一份。这里把耦合**钉死**，避免改一处忘一处导致生产与实验悄悄分叉。
    """
    import importlib

    from config import Config

    rg = importlib.import_module("scripts.pipelines.rolling_grid_alla")
    adr = importlib.import_module("scripts.pipelines.alla_daily_rank")
    mp = Config.get().get("model_portfolio") or {}

    assert int(mp.get("train_window", 500)) == rg.DEFAULT_WINDOW, (
        "settings.model_portfolio.train_window 与 rolling_grid_alla.DEFAULT_WINDOW 分叉")
    assert int(mp.get("n_folds", 4)) == rg.N_FOLDS, (
        "settings.model_portfolio.n_folds 与 rolling_grid_alla.N_FOLDS 分叉")
    assert int(mp.get("quality_window", 500)) == rg.QUALITY_WINDOW, (
        "settings.model_portfolio.quality_window 与 rolling_grid_alla.QUALITY_WINDOW 分叉")
    assert adr.MIN_TRAIN == rg.MIN_TRAIN, (
        "alla_daily_rank.MIN_TRAIN 与 rolling_grid_alla.MIN_TRAIN 分叉（注释声明'同实验'）")
    assert adr.DEFAULT_WINDOW == rg.DEFAULT_WINDOW, (
        "alla_daily_rank.DEFAULT_WINDOW 与 rolling_grid_alla.DEFAULT_WINDOW 分叉")

def test_scripts_do_not_reverse_import_other_cli_layers():
    """reporting / live / builders 不得反向 import pipelines 或 portfolio CLI 脚本。

    2026-12-03 边界归位：公共逻辑已下沉库层（research.etf_contest_spec /
    research.etf_rotation_panels / research.factor_lib.formula_extract /
    data.tradability / data.atomic_io），本守卫防止脚本间反向耦合回潮。
    """
    import ast

    forbidden_targets = (
        "scripts.pipelines.",
        "scripts.portfolio.",
        "scripts.factors.formula_extract",
    )
    offenders: list[str] = []
    for sub in ("reporting", "live", "builders"):
        base = ROOT / "scripts" / sub
        if not base.exists():
            continue
        for f in sorted(base.glob("*.py")):
            tree = ast.parse(f.read_text(encoding="utf-8"))
            for node in ast.walk(tree):
                mods: list[str] = []
                if isinstance(node, ast.ImportFrom) and node.module:
                    mods.append(node.module)
                elif isinstance(node, ast.Import):
                    mods.extend(a.name for a in node.names)
                for m in mods:
                    if m.startswith(forbidden_targets):
                        rel = str(f.relative_to(ROOT)).replace("\\", "/")
                        offenders.append(f"{rel} -> {m}")
    assert not offenders, (
        "脚本层跨目录反向 import CLI（公共逻辑应下沉库层）:\n" + "\n".join(offenders))

def test_factor_pool_single_source_of_truth():
    """离线训练与实盘出榜必须共享 research.factor_pool 唯一真源（排除表/家族/中性化）。"""
    import importlib

    from research import alla_common as ac
    from research import factor_pool as fp

    rg = importlib.import_module("scripts.pipelines.rolling_grid_alla")
    adr = importlib.import_module("scripts.pipelines.alla_daily_rank")

    assert rg.pool_exclusions is fp.pool_exclusions
    assert rg.ALT_FAMILY_SETS is fp.ALT_FAMILY_SETS
    assert ac.FUNDAMENTAL_FAMILY_SETS is fp.FUNDAMENTAL_FAMILY_SETS
    assert set(adr.EXCLUDE_FEATURES) == fp.pool_exclusions(), (
        "alla_daily_rank.EXCLUDE_FEATURES 与 config/factor_pool.yaml 分叉")

def test_yqcore_constants_single_source_of_truth():
    """yqcore 三档推荐资金与对齐末日真源在 strategy.registry，报数/归因脚本不得分叉。"""
    from scripts.portfolio import style_attribution as sa
    from scripts.reporting import yqcore_report as yr
    from strategy import registry as reg

    assert yr.END_ALIGN == reg.YQCORE_END_ALIGN
    assert yr.NATIVE_CAPITAL == reg.YQCORE_NATIVE_CAPITAL
    expect_iso = (
        f"{reg.YQCORE_END_ALIGN // 10000:04d}-"
        f"{(reg.YQCORE_END_ALIGN // 100) % 100:02d}-"
        f"{reg.YQCORE_END_ALIGN % 100:02d}"
    )
    assert sa.END_ALIGN == expect_iso


def test_daily_close_slim_and_monthly_factor_health():
    """跨层契约：daily_rank 与 factor_health 移出日更链，factor_health 落月度重建且在 dup_index 之前。"""
    from scripts.pipelines import daily_close as dc
    from scripts.pipelines import rebuild_panel_library as rpl
    from strategy.catalog import cards
    from strategy.registry import get_tier
    from research.signal_daily import PANELS as SIG_PANELS

    daily_keys = {s.key for s in dc.STEPS}
    assert "daily_rank" not in daily_keys, "出榜已归入策略由 site_data 派生，不应再占日更步骤"
    assert "factor_health" not in daily_keys, "factor_health 已降频至月度重建，不应在日更链中"

    monthly_names = [name for name, _ in rpl._steps(workers=1)]
    assert "factor_health" in monthly_names
    assert monthly_names.index("factor_health") < monthly_names.index("dup_index")

    for entry in cards():
        if entry.kind == "alpha":
            spec = get_tier(entry.key)
            assert spec.signal_key in SIG_PANELS, f"{entry.key} 信号 {spec.signal_key} 未登记于 signal_daily.PANELS"


def test_paper_run_yqcore_cli_paths_match():
    """跨层路径契约：paper_run 落盘目录必须与 yqcore 只读查询目录逐档一致。"""
    from scripts.live import paper_run as pr
    from scripts.live import yqcore as yq

    base = yq.PAPER_DIR
    for tier in pr.ALL_YQCORE_TIERS:
        assert pr.tier_out_dir(base, tier) == yq.tier_paper_dir(tier, base), tier


def test_online_factor_whitelist_excludes_stopped_sdk_tables():
    """跨层契约：daily_close 停拉的 SDK 事件表，其下游因子不得留在 ONLINE_EXPLICIT_KEYS。"""
    from research.factor_pool import ONLINE_EXPLICIT_KEYS
    from scripts.pipelines import daily_close as dc

    sdk_step = next(s for s in dc.STEPS if s.key == "sdk_events")
    tables_idx = sdk_step.args.index("--tables") + 1
    active_tables = set(sdk_step.args[tables_idx].split(","))

    table_to_factors = {
        "equity_restricted": {"unlock_ratio_20d"},
        "block_trading": {
            "block_amt_20d", "block_vol_20d",
            "block_disc_1d", "block_disc_20d", "block_prem_20d",
        },
    }
    for tbl, fkeys in table_to_factors.items():
        if tbl not in active_tables:
            leaked = sorted(fkeys & ONLINE_EXPLICIT_KEYS)
            assert not leaked, f"daily_close 已停拉 {tbl}，但下游因子仍在 ONLINE_EXPLICIT_KEYS: {leaked}"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
