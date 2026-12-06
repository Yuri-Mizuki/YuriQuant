# YuriQuant 待办

> 只写「做什么 + 结论 + 证据路径」。已收口批次直接删，不留归档册。

## 当前状态（2026-12-06）

- **全 A 定版 `yqcore`（`p2_aligned` = GBDT 80% ⊕ Ridge 20% + 两档阶梯 `topping-guard` 0.80/0.60，截至 2026-11-30 / 1918 日）**：
  - `breadth`（`p2_defv`，**双周 `2W`**）：**20.54% / SR 1.049 / MDD 21.15%**（uniform 1e6 无整手；native 200 万整手 **18.54% / SR 1.071 / MDD 18.09%**；10 相位 10D 均值 +0.71pp、2-sub +0.80pp NW-t +1.92）；
  - `focus-k15`（`p2_focus_a15` = `d3+s30+a15`，月频 `M`）：**24.21% / SR 0.963**（uniform 1e6；native 50 万整手 24.06% / 0.964；21 相位均值 24.44% / SR 0.972 属 …11-20 口径）；
  - `focus-k8`（`p2_focus_a15`，月频 `M`）：**24.88% / SR 0.959 / MDD 30.33%**（native 10 万整手；21 相位均值 24.57% / SR 0.931 属 …11-20 口径，4-sub 24.95% / SR 1.008）。
  - 实盘纸面账户统一走 `scripts/live/paper_run.py` + `backtest/paper_ledger.py`（共享回测规则的持久化增量账本，含 `d3+s30+a15` 与两档阶梯 `topping-guard`）；口径详见 `config/baselines.yaml`（version 8）。
- **ETF 轮动**：`monthly` 默认（50 只池、Top3 + 同主题上限 1 + 黄金趋势防御腿，5 相位均值 **12.79% / SR 1.12 / MDD 14.20%**）、`balanced` 备选（ERC 13.33% / 0.64），`core` 已退役；证据 `reports/etf_pool/README.md`。
- **事件驱动 `inc_pure`（董监高主动增持，H=20）**：毛超额 +14.53%、扣费 +11.95%（t 3.23），必须开盘集合竞价成交；出单器 `scripts/live/inc_pure_live.py`。
- **工程与运维基线**：统一 React 控制台 `web/` 上线（纯 JSON 驱动，含实盘 IC/风格漂移、因子库健康度与择时定仓位；旧 HTML/Excel 渲染层及 `matplotlib`/`openpyxl` 核心依赖已下线）；Windows 计划任务收口为 2 个（06:00 `RebuildPanels` + 18:00 `DailyClose` 18 步，已并入 `status_table`、`timing_panel` 与三线模拟盘全自动推进）；`base_prep`/`predict_daily`/`signal_daily`/`daily_rank` 标 critical 串行防陈旧出榜；11 个主包收敛为严格单向 DAG（破除 `research` ↔ `evaluation` 循环依赖并加守卫，`data/codes.py` 解除 `altdata -> textmining` 耦合）；GP / GFlowNet / LLM-MCTS / AlphaPool RL 与 QP 族（含 `im_features`/`gtja`）统一归 `sideline/`（主链零 import）；因子库面板统一 `float32 + snappy`；`tests/` 按 9 个域收纳，仓库纪律守卫集中在 `tests/guards/`（4 个文件）。
- **已收线方向**：研报 DL、行业选因子（含 `sue_low`）、纯择时十一探针均已判负或收口。

## P0（当前推进）

- **⑨·补·13 `inc_pure` H=10 / H=20 纸面双轨 A/B 40 日（2026-11-29 启动）**：
  H=10 轨账本已落 `reports/inc_pure_live_h10/`（本金 400 万），需**每日与 H=20 轨同步跑**
  `python -m scripts.live.inc_pure_live signal --asof <T> --hold 10 --commit`；判据：实测单边 <30bp 切 H=10，>48bp 维持 H=20。
- **盘后新调度与面板重建首跑核验**：
  确认收口后的 `YuriQuant DailyClose`（18:00，18 步串行）与 `YuriQuant RebuildPanels`（06:00）完整跑通且 `python -m scripts.common.task_scheduler doctor` 零告警。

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
