# YuriQuant 待办

> 只写「做什么 + 结论 + 证据路径」。已收口批次直接删，不留归档册。

## 当前状态（2026-12-08）

- **全 A 定版 `yqcore` rev5（`p2_online` 1,083 在线因子含 5m 日内 + 8 维滚动 `meta_ridge_3e-3` + 集中档 `d3+s30` 纯 alpha + Top-150 极简二阶段精排 `s2_blend50_r8` + 两档阶梯 `topping-guard` 0.80/0.60，截至 2026-11-30 / 1918 日）**：
  - `breadth`（`p2_defv`，**双周 `2W`**，指纹 `fbb7139286d5`）：**22.50% / SR 1.161 / MDD 19.79%**（uniform 1e6 无整手；native 200 万整手 **20.29% / SR 1.181 / MDD 17.74%**）；
  - `focus-k15`（`p2_focus_a15`，月频 `M`，指纹 `d6014293e865`）：**29.49% / SR 1.268 / MDD 27.81%**（uniform 1e6；native 50 万整手 **29.17% / SR 1.270 / MDD 27.73%**；`s2_blend50_r8` 21 相位净增 +2.61pp / t 5.59 / 18/21 胜，见 `reports/two_stage_rerank_probe/`）；
  - `focus-k8`（`p2_focus_a15`，月频 `M`，主板+创业板剔科创/北交所，每行业≤2）：**25.68% / SR 1.094 / MDD 31.43%**（native 10 万整手；uniform 1e6 **27.38% / SR 1.123 / MDD 31.78%**；`s2_blend50_r8` 21 相位净增 +1.53pp / t 2.47）。
  - 实盘纸面账户统一走 `scripts/live/paper_run.py --tier all` + `backtest/paper_ledger.py`（全 A 三档不可变增量账本）；口径详见 `config/baselines.yaml`（version 9）。
- **ETF 轮动**：`monthly` 默认（50 只池、Top3 + 同主题上限 1 + 黄金趋势防御腿，5 相位均值 **12.79% / SR 1.12 / MDD 14.20%**）、`balanced` 备选（ERC 13.33% / 0.64），`core` 已退役；证据 `reports/etf_pool/README.md`。
- **事件驱动 `inc_pure`（董监高主动增持，H=20）**：毛超额 +14.53%、扣费 +11.95%（t 3.23），必须开盘集合竞价成交；出单器 `scripts/live/inc_pure_live.py`。
- **工程与运维基线**：统一 React 控制台 `web/` 上线（纯 JSON 驱动，含实盘 IC/风格漂移、因子库健康度与择时定仓位；旧 HTML/Excel 渲染层及 `matplotlib`/`openpyxl` 核心依赖已下线）；Windows 计划任务收口为 2 个（02:00 `RebuildPanels` + 18:00 `DailyClose` 17 步，已含 `min5_daily`、精简 `sdk_events`/`altdata(cninfo_holder)` 与五线模拟盘全自动推进，2026-12-08 `task_scheduler doctor` 零告警）；`base_prep`/`predict_daily`/`signal_daily`/`daily_rank` 标 critical 串行防陈旧出榜；11 个主包收敛为严格单向 DAG（破除 `research` ↔ `evaluation` 循环依赖并加守卫，`data/codes.py` 解除 `altdata -> textmining` 耦合）；`textmining` 与 GP / GFlowNet / LLM-MCTS / AlphaPool RL / QP 族统一归 `sideline/`（主链零 import）；因子库面板统一 `float32 + snappy`；`tests/` 按 9 个域收纳，仓库纪律守卫集中在 `tests/guards/`（4 个文件）。
- **已收线方向**：研报 DL、行业选因子（含 `sue_low`）、纯择时十一探针、二阶段树模型 `LambdaRank` 均已判负或收口。

## P0（当前推进）

- **⑨·补·13 `inc_pure` H=10 / H=20 纸面双轨 A/B 40 日（2026-11-29 启动，已并入 `DailyClose` 自动推进）**：
  H=10 轨账本在 `reports/inc_pure_live_h10/`（本金 400 万），首批 11-30 建仓将于 12-14 到期平仓；判据：实测单边 <30bp 切 H=10，>48bp 维持 H=20。
- **`p2_online` + `s2_blend50_r8` 盘后首跑核验（2026-12-08 18:00）**：
  2026-12-07 `DailyClose` 全链与 2026-12-08 `RebuildPanels` 已跑通且 `task_scheduler doctor` 零告警；待确认 12-08 18:00 切 `p2_online`（含 `min5_daily` + `s2_blend50_r8` + 三档纸面）后首次自动全链无报错。

## P1（近期计划）

- **⑫ 库内去重与增量评估残余**：全库已扩至 1,205 因子（含 P0 日内/龙虎榜/卖方 + P1 东财六类机构持仓/北向/回购，均过 `data_contract --mode full`）；剩余新入库 ingested 因子补评估 + 链外 `e4_*`/`llm_*`（停 09-23）处置，不阻塞生产。
- **单因子增量验证（3 条）**：
  - `H 扫描 v2` 79 个过双门槛 H=1 候选的独立样本外检验（`reports/factor_dict_probe/hsweep_best_H.csv`）；
  - `fd_ent30`（IC +0.0464 / t 25.6）与低波/流动性族并集的组合层增量检验；
  - `textmining` 研报 FinBERT 情感因子增量检验与合规数据源评估。

## P2 / 墙后 / 可选

- **⑦ 纯动量 `mom_240_20`（+6.42% / t 1.42）**：先补动量族基线再判是否入池。
- **⑧ 分钟扩容资源墙**：卡全 A 分钟特征 / 华泰 AI3128 / e2e 分钟链，待算力与磁盘条件具备后重评。
- **纯择时残余**：唯一采纳候选 `rev_shell@000001` 独立腿；情绪面板与期权历史为剩余新信息源。
- **账户与实盘工程**：多策略账户层资金分配（yqcore / ETF / inc_pure）、实盘下单接口与真实成交滑点校准、相位分散子账户评估。
- **外部方法参考（低优先级）**：RD-Agent `fin_factor_report`（需 WSL2/Docker）、华泰 AI32/34 AlphaNet、AI26 GP-CTA、AI42 GNN、C1 模型异质性 / P6 DoubleEnsemble（仅在 A/B 出正增量时启动）。

## 已否（别再挖）

- **研报七维复现线**：六条改法（holdout+BH-FDR 打 0.27 折）、直接训行业模型（31×85 样本上限）、放宽中性化、周频 `week30` 与 GRU/TCN 均撞成本/容量墙收口（`reports/archive/report_replica/README.md`）。
- **行业选因子线**：`sue_low` 旧读数属前视污染，修复后两窗转负（−0.35pp / −1.53pp）；57 因子加权提 IR 与行业→ETF 覆盖率受限（24/31）全线收口（`reports/industry_rotation/`）。
- **反转/低位注入与东吴基本面**：resforce 组合层 Δ+0.2pp 属噪声（882 锚已退役）；`fe_`/`cf_` 20 因子组合 M 频中位 −1.99pp 双 FAIL。
- **事件与多因子消融**：事件当滤网（六族/L3/L4/组合闸门）全负；RAFT 样本加权负增量；研发加回判负（仅 `bp_ev` 有效）；λ 维持 0.5、h20-only/h40 不增腿；分钟因子 `im15`/`fdnat` 双 FAIL（「信息有、经济无」）；周频方向三次证伪。
- **打板 / 高开 / 多空 / 沪深300指增**：半路与次日接力全负；「高开要跑」扣费净 0；多空受限于融券政策仅作诊断口径；中证500/沪深300 指增净超额过薄。
- **ETF 侧判否项**：−15% 降档纪律取消、VWAP 判否、buffer/单只上限/60-40 合并判否、`core` 退役。
- **纯择时十一探针**：申万 / 华福 / 多源合成 / 缝合 / 前沿源 / 量价四臂 / 三腿组合 / 降频 / vr / 股指期货基差 / ETF 申赎调样，全判负或收线。
- **外部因子清单**：方正高频低频化 16 篇、兴业机器学习十一（GRU+市场状态）、AlphaSAGE、QuantsPlaybook 均无独立可交易增量，不立项。
- **P0/P1 免费公开增量源与集中档双周（2026-12-05）**：`p2_p0`（5m 日内/龙虎榜/卖方重训）21 相位 `k15 −1.00pp (t=−3.23)` 判负；稀疏门控仅 `breadth` 拉萨剔除 `+0.28pp` 不值加复杂度；P1 机构持仓/北向/零前视回购叠加集中档负增、广度档无显著增量；`k8`/`k15` 双周 10D 10 相位全面逊于月频 `M`（仅 `breadth` 切 `2W` 过全相位与全成本档验收）。
