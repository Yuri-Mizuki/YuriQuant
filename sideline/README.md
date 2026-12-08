# sideline —— 支线研究区

放"做过、有结论、但不进生产链"的研究件。**整区可删**：删掉这里不影响
`python -m scripts.pipelines.daily_close` 的 16 步链，也不影响策略打分出榜与持仓。

## 规矩

- **不参与调度**：`config/schedule.yaml` 的任务不得指向本区。
- **主链不 import**：`data / factor / model / strategy / backtest / evaluation / stats / research`
  与 `scripts/` 的任何入口都不引用 `sideline`。支线的 CLI 自带在 `runners/` 下，
  方向只有「支线 → 主线」（可 import `data` / `factor` / `scripts.common` 这类公共件）。
- **不做兼容承诺**：内部 API 可随时改，不保留外部转出口。
- **结论写在这里或 `config/baselines.yaml`**，不建归档册、不留历史版本。

## 目录

| 目录 | 是什么 | 状态 |
|---|---|---|
| `gflownet/` | GFlowNet 因子表达式生成（MDP + TB/PPO + GNN 策略） | 保留，无生产依赖 |
| `mcts/` | LLM-MCTS 因子提案（树搜索 + 校验 + 去重奖励） | 保留，无生产依赖 |
| `rl/` | AlphaPool RL 环境（含 ai97 后段因子池 `llm_pool`） | 保留，无生产依赖 |
| `genetic_mining.py` | GP / NSGA-II 因子挖掘 | 保留，由 `runners/run_gp_mining.py` 调用 |
| `optimizer/` | QP / HRP / BL / CVaR 求解器、多期执行编排、RL 组合环境 | **已判负**，仅供复现 |
| `textmining/` | 券商研报/巨潮公告抓取与 FinBERT 情感打分实验线 | 保留，无生产依赖 |
| `runners/` | 上面几套的入口脚本 | — |

## 怎么跑

```bash
python -m sideline.runners.run_gflownet_phase1 --help
python -m sideline.runners.run_llm_mcts --help
python -m sideline.runners.run_alphapool_ppo --help
python -m sideline.runners.run_gp_mining --mock --pop 50 --gen 3   # GP 挖掘
```

## 依赖

按需装，缺了只影响对应支线，不影响主链：
`gp`（deap）/ `solver`（cvxpy）/ `rl`（torch + gymnasium + stable-baselines3 + sb3-contrib）。

## 已知结论

`optimizer/` 的三条判负记录（cost_penalty_probe 成本感知 QP 仍输 buffer、
cvar_arm_920 Sharpe +0.026 但换手 3.7×、portfolio_phase2 无稳健超额）见
`reports/README.md`；等权和 K 的派生口径见 `strategy/registry.py`。
**不要在没有新证据的情况下把 optimizer 接回主链**——权重生产走
`strategy.constraints`（信号 + 行业中性 + 上下限 + 换手投影）。
