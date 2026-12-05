"""东吴 LLM-MCTS 因子迭代框架（Phase 0 试点）。

研读真源：``reports/docs/research_notes/东吴0623_研读_LLM_MCTS因子迭代框架与Phase0设计.md``
（本包按该设计文档实现，含 RD-Agent 机制抽取 ①④⑦）。

- :mod:`sideline.mcts.seeds`：29 个 Alpha158 rolling Seed（窗口统一 20）
- :mod:`sideline.mcts.reward`：周度六项 reward（东吴口径）
- :mod:`sideline.mcts.tree`：MCTS 节点/UCT/virtual expansion
- :mod:`sideline.mcts.proposer`：LLM 扩展器（MCTS 上下文 prompt）+ 离线变异兜底
- :mod:`sideline.mcts.engine`：select-expand-eval-backprop 主循环 + 去重防线

四臂对照 runner：``sideline/runners/run_llm_mcts.py``。
"""
from sideline.mcts.engine import (
    RunConfig,
    SearchRecord,
    TreeReport,
    display_complexity,
    run_mcts_tree,
)
from sideline.mcts.proposer import (
    MCTSLLMProposer,
    PromptContext,
    SeedMutationProposer,
    Variant,
    build_mcts_prompt,
    parse_variant_reply,
)
from sideline.mcts.reward import (
    CandidateEvaluator,
    EvalOutcome,
    WeeklyStats,
    reward_components,
    six_part_reward,
    weekly_grid,
)
from sideline.mcts.seeds import SEEDS, SEED_WINDOW, SeedSpec, compute_seed_panels
from sideline.mcts.tree import MCTSNode, MCTSTree

__all__ = [
    "CandidateEvaluator", "EvalOutcome", "MCTSLLMProposer", "MCTSNode",
    "MCTSTree", "PromptContext", "RunConfig", "SEEDS", "SEED_WINDOW",
    "SearchRecord", "SeedMutationProposer", "SeedSpec", "TreeReport",
    "Variant", "WeeklyStats", "build_mcts_prompt", "compute_seed_panels",
    "display_complexity", "parse_variant_reply", "reward_components",
    "run_mcts_tree", "six_part_reward", "weekly_grid",
]
