# reports/ — 产出物索引与结论速查

> 本目录整体被 gitignore（`.gitignore:23`），**任何删除都无法经 git 恢复**。
> 研究结论的唯一真源是根目录 [`TODO.md`](../TODO.md)。
> 本文件只做索引：每个目录一行——是什么 / 一句话结论 / 判定。口径、证据、复现命令以各目录 `README.md` 为准。
> 各子目录如另有 README（如 `textmining/README.md`），以子 README 为准。
> 索引只收**现存目录**；已消失的目录见 §三「落地目录已清理」（2026-11-25 全量对账后）。

- 判定口径：`采纳`（进生产/定版）/ `判负`（实测无增量或被证伪）/ `归档`（有结论但无后续动作）/ `工具保留`（脚本或表仍有读取方）/ `事故记录`。
- **成本口径分水岭**：2026-11-11 起 27bp 往返时变成本；36bp / 10bp 旧口径数字一律不可相减、不可引用。
- **复现命令多为失效存档**：历史实验脚本随结论固化陆续清理，报告里的 `python -m scripts.*` 命令多数已跑不了，仅保留「当时怎么算」的记录。可运行的入口只以 [`scripts/README.md`](../scripts/README.md) 为准。
- **产物治理（2026-11-29）**：收口实验臂的可再生重物（`_base`/`pred`/`equity`）已移
  `_recycle/`（2.9 GB；同日 `_rebuild_logs/` 336 个运行日志并入）。**可恢复**；确认不回滚后
  手动清空才真正释放磁盘。各目录保留 README/metrics/selection/登记 JSON 等结论件；
  `_base` 可 `rolling_grid_alla --stage prep` 约 70s 再生，pred 重训为小时级。
  数据侧同日：registry 快照 8 → 2（留 `bak-20261122-212016`＝backfill 引用件与
  `bak_20261124`）。活线与登记件（`alla_rolling_ab_f50`、
  `alla_rolling_ortho920fundind/pred`、`alla_rolling`（`_base`＝caliber 评估底座）、
  `alla_rolling_ortho/pred`）**未动**。判负/收口线结论汇编 → `docs/digests/`：
  [模型实验臂](docs/digests/模型实验臂_汇编_2026-11-29.md) ·
  [择时与事件探针](docs/digests/择时与事件探针_汇编_2026-11-29.md) ·
  [研报复现与数据治理](docs/digests/研报复现与数据治理_汇编_2026-11-29.md)。

## 一、目录地图（按功能分区，2026-12-03 整理）

> 2026-12-03 清理与结构收口：释放 1.03 GB 废弃大产物（删 `dw_highfreq/panels/` 留 CSV、`report_replica/` 只留 `README.md`、清 `alla_rolling_ortho920fundind_h40/`、`portfolio_phase2/`、`tabfm_rolling/` 与旧 HTML 静态页）；98 个零代码引用的历史实验目录统一归档至 `archive/`，顶层从 140 目录收敛至 39 个。

### 1.1 生产运行与前端控制台（8 个）

| 目录 | 内容 | 产出脚本 |
|---|---|---|
| `site/` | 统一 React 控制台数据层（`data/*.json`，由 `web/` 渲染） | `scripts/reporting/export_site_data.py` |
| `yqcore/` | YQ 核心三档回测净值/回撤/年度表与 K8 纸面持仓（`live/`） | `scripts/reporting/yqcore_report.py` + `scripts/live/solo_live.py` |
| `alla_daily_defv/` | 全A定版每日选股榜单（`ranking_*.csv`） | `scripts/pipelines/alla_daily_rank.py --preset dingban` |
| `etf_champ/` | ETF 轮动 `monthly` 生产信号板与纸面持仓 | `scripts/portfolio/etf_champ_signals.py` + `scripts/live/etf_live.py` |
| `inc_pure_live/`, `inc_pure_live_h10/` | 董监高主动增持事件策略实盘台账与状态 | `scripts/live/inc_pure_live.py` |
| `monitoring/` | 生产实盘 IC/风格台账（`production_ic_daily.csv` + 种子）与因子健康巡检（`factor_health.json`） | `scripts/reporting/monitor_production_ic.py` + `monitor_factor_health.py` |
| `factor_board/` | 因子看板缓存（1,114 个因子 JSON/Parquet，控制台与监控直读） | `scripts/factors/factor_board_data.py` |

### 1.2 模型预测基座与数据底座（5 个，勿动）

| 目录 | 内容 | 依赖方 |
|---|---|---|
| `alla_rolling/` | 全A主数据枢纽 `_base/`（复权价、VWAP、五风格协变量、可交易掩码） | `research/alla_common.py`、`evaluation/caliber.py`、`monitoring/` 等 12 处 |
| `alla_rolling_ortho920fundind/` | 现行 `dingban` OOS 预测基座与 `selection/` | `caliber.py`、`build_monitor_seed.py`、`baselines.yaml` |
| `alla_rolling_ab_f50/` | 现行 `yqcore` 三档 `f50` 特征预算预测真源 | `caliber.py`、`style_attribution.py`、`baselines.yaml` |
| `alla_rolling_ortho/`, `alla_rolling_ortho920tl/` | 旧版 882 ortho 与 tl 对照基线 | `caliber.py`、`settings.yaml` |

### 1.3 近期活跃研究与工具（6 + 19 个）

- **活跃研究（6 个）**：`alla_rolling_p1_base/`、`alla_rolling_p1_clean/`、`alla_rolling_p1_clean_e2_tl/`、`alla_rolling_p1_clean_notl/`（P1 对照实验）、`tabfm_2023_2026/`（TabPFN/Causilo vs GBDT 对照）、`textmining/`（研报 FinBERT 情感打分）。
- **引用证据与治理目录（19 个）**：`docs/`（结论汇编与研读笔记）、`alphapool_ppo/`、`batch_920_consolidated/`、`breadth_alpha/`、`caliber/`、`cheap_lever_scan/`、`etf_pool/`、`factor_dict_probe/`、`focus_signal_compare/`、`frontier_audit_920_reval/`、`industry_rotation/`、`library_governance/`、`llm_mcts_phase0/`、`panel_leak_audit/`、`rebuild_impact_920/`、`signal_ensemble/`、`signal_ic_compare/`、`style_exposure/`、`topping_risk/`。

### 1.4 历史归档区（`archive/`）

- `archive/`：收纳 98 个已收口、零代码引用的历史实验目录（含保留汇总 CSV 的 `archive/dw_highfreq/` 与保留 `README.md` 的 `archive/report_replica/`），供追溯查阅。

### 结论速查：每个目录一行（判定见末列）

| 目录 | 结论一句话 | 判定 |
|---|---|---|
| `altf_neu_backfill` | alt 20 因子回填 `panels_neu`，门槛过但入选集逐位不变（死重） | 判负 |
| `altf_p1`, `altf_p1/model_ablation` | alt 三族 20 因子入库；等权合成稀释，席位 0/36；`model_ablation` 旁路 ΔIC≈0 | 判负 |
| `alphasage_probe` | AlphaSAGE 编码器 GRU→RGCN 增量不可分辨（ΔIC +0.009 < 0.02），换图仅 +3.3% 成本、不需 GPU | 工具保留 |
| `cheap_lever_scan` | 低成本仍有效：小 buffer entry + 高 h5 权重，四窗口一致 | 采纳 |
| `consensus_availability` | 分析师一致预期数据不可得，不立项 | 判负 |
| `cost_penalty_probe` | 成本感知 QP 自救后仍输简单 buffer | 判负 |
| `data_root_incident` | 数据根切残缺副本致出榜停摆，已按选项 A 修复留痕 | 事故记录 |
| `deliverable_portfolio` | 可交付组合甜点 35–45 只；行业硬只数上限拖累 | 采纳 |
| `downfreq_realize_probe` | 降频兑现收线：隔夜信息在开盘缺口定价、缺口后反转；跨市场隔夜族不立项，vr 转预注册 | 判负 |
| `etf_contest5` | ETF 轮动**唯一文档真源**：生产 `monthly` + `balanced`（ERC），`core` 已退役 | 采纳 |
| `etf_champ` | 长线 `monthly`（原「磐石」）信号板运行产物（口径见 `etf_contest5` §五、§十四） | 采纳 |
| `etf_coverage` | 行业轮动→ETF 可投性时点化覆盖率表（ρ 初筛 + TE 判据） | 工具保留 |
| `f50-fundfresh-cf` | 东吴端到端基本面报告迁移：快报/预告字段级覆盖(fe_) + 现金流明细(cf_) 特征对 f50 臂的增量 | 判负 | 2026-11-28 |
| `factor_dashboard` | 旧版因子看板（已被 `factor_board` 替代，脚本已删） | 归档 |
| `factor_board` | 因子看板 v2：真回测补分层组合业绩，13 逻辑族展示口径，**不构成改进结论** | 工具保留 |
| `factor_dict_probe` | 飞书因子字典 5 候选：4 个实为同一低波因子，只留 `fd_tcc` + `fd_ent30` | 归档 |
| `factor_ev_rd` | EV 分母组合层有效（+3.63pp）、研发强度 `rd_to_cap` 最强；研发加回不合格 | 采纳 |
| `factor_pool_composition` | 量价占 86%；非量价 28% 席位只贡献 9.5% gain | 归档 |
| `factor_half_life` | 周频方向从因子层封死：944 个中性化因子无短周期原料，因子越强周频越吃亏 | 判负 |
| `focus_holding` | 持仓数 K∈[5,25] 年化无显著差异，等权近最优 | 采纳 |
| `focus_stagger_probe` | 集中档(k15/k8 rev5) 错峰调仓可行：`indep` 虚拟子账本全档压过 `merged`；须守单份整手门槛（k8 ≥10w/份→20w起`2-sub`甜点；k15 ≥25w/份→50w`2-sub`/100w`4-sub`） | 归档 | 2026-12-08 |
| `focus_upgrade` | 集中档换信号 `ens_h1h5`→`gbdt_mid13`，9 臂 × 12 K 同层对照 | 采纳 |
| `buffer_exit_scan` | 缓冲带 `exit_mult` × K：成本维度无余量 | 判负 |
| `focus_riskbudget` | focus 内部风险预算（个股配权 vs 整仓缩放）无空间 | 判负 |
| `focus_micro` | 10 万本金整手实跑的小资金方案选型（四维一次扫清） | 采纳 |
| `focus_sector` | focus 加行业去重（每申万一级 ≤N 只），11 臂 × 21 相位 | 归档 |
| `four_paths` | 四条提升路径全收口，无一过门槛 | 判负 |
| `ls_arm_probe_2026-11-24` | 多空口径研究笔记：空头腿年化与 1x/2x 口径（查表题，未跑） | 归档 |
| `founder_hf_probe_2026-11-24` | 方正高频因子低频化 16 因子 × 因子字典覆盖核对（未跑因子） | 归档 |
| `futures_basis_probe` | 股指期货基差方向预测判负（纯择时线第八篇） | 判负 |
| `gap_fade_probe_2026-11-24` | 「高开要跑」验证为真；「主力兑现/埋伏」叙事证伪。§四（11-25 补）市场级：**宽定义「缩量低开低走」不显著**，只有深跌 ≤−2.5% 有效且修复在次日日内非隔夜 | 归档 |
| `hf_vol_timing_probe` | 华福放量/缩量择时：口径复现成立、风控叠加判负；`vr` 成线内最强候选腿 | 归档 |
| `industry_rotation` | 原 `sue_low` alpha 来自前视 bug，修复后转负（−0.35pp/2018 窗），行业选因子线收口（脚本已删） | 判负 |
| `legs_combo_probe` | 三腿兑现与组合：同资产主门不过，`vr` 取代 `us_ret1` 成最强腿 | 判负 |
| `limitup_halfway` | 半路（盘中+5%）：事件研究 +0.96% 是虚高，组合口径为负 | 判负 |
| `limitup_relay` | 次日接力逐笔 −0.474% / 年化 −71%，9 年全负 | 判负 |
| `mask_order_audit` | 掩码作用顺序 off-by-one 审计 + 修复 | 事故记录 |
| `microcap_ref` | 微盘对照臂：策略年化 3/4 可由小盘 beta 解释，模型净增量仅 +5.85pp 且月度中位为负（脚本已删） | 归档 |
| `breadth_alpha` | 广度档真超额：换掉上证基准后 α +7.67%/年（t 3.02、β 0.82），主因低波+价值溢价（脚本已删） | 归档 |
| `k8_buffer_scan` | k8 缓冲带 21 相位复核：x5.0 年化 +1.32pp（t 2.86、16/21 胜）**已采纳上线**；21 相位期望值 b5.0=26.96%（脚本已删） | 采纳 |
| `pool_scope_probe` | 全A信号下沉指数池：同池等权超额大幅衰减 | 工具保留 |
| `rd_overlay` | `rd_to_cap` 叠加进定版：生产口径复核（27bp + T+1 open + 整手，2026-11-13 起） | 进行中 |
| `tier_sector_concentration` | 三档形态的行业/个股集中度诊断 | 工具保留 |
| `two_stage_rerank_probe` | Top-150 极简 8 维线性二阶段精排 `s2_blend50_r8`（native+overlay 21 相位）：`k15` +2.61pp（t=5.59, 18/21 胜, SR +0.112）、`k8` +1.53pp（t=2.47, SR +0.063），已固化进 `research/focus_portfolio.py` 与 `signal_daily.py`；LambdaRank 判负 | 采纳 | 2026-12-08 |
| `valuation_position_rule` | 估值定仓位（PE 分位平滑 + 波动缩放 + 趋势加成） | 工具保留 |
| `vol_control_review` | 回撤控制六类方法核查，定版回撤拆解 | 归档 |
| `vr_realize_probe` | `vr` 量能腿预注册兑现探针判负 | 判负 |
| `sector_constraint_tier` | 行业约束档位（7 臂 × 21 相位），已被 `focus_sector` 覆盖 | 归档 |
| `rebalance_granularity` | solo 档调仓粒度：换手在赚钱，换手预算收口 | 判负 |
| `report_replica`, `report_replica/industry_direct`, `report_replica/ic_bridge`, `report_replica/p0a` | 七维共振复现：7 类只做出动量 1 类；GRU/TCN 单腿周频成本吃尽超额、全链收口（脚本已删） | 判负 |
| `corr_sector` | 相关性聚类行业面板与申万标签对比诊断，未接入生产策略（脚本已删） | 归档 |
| `frontier_audit_2026-10-19` | h60 预测力存活但组合层无增量；残差无正交信息 | 判负 |
| `hp_sensitivity` | 13 配置超参扫描无被漏掉的低垂果实 | 判负 |
| `impact_cost_probe` | 逐股冲击 vs 固定滑点：1e8 下≈10bp，成本是 AUM 强函数 | 工具保留 |
| `index_enhance_probe` | 中证500 IC 0.069 但 3–5% TE 净超额仅 1.5~1.9%，2025 −7% | 判负 |
| `index_rebalance_flow_probe` | ETF 申赎流与指数调样双线判负（纯择时线第九篇） | 判负 |
| `jq_amount_roll` | 成交金额族加进 gbdt 无增量 | 判负 |
| `jq_factor_probe` | 285 因子复核：仅成交金额族未被覆盖且本地过线 | 采纳 |
| `library_governance` | 因子库治理：register 拆 ingest/evaluate，965 因子有评估 | 工具保留（治理） |
| `market_direction_probe` | 本机可取 3 个新状态全不通过 | 判负 |
| `margin_weekly_probe` | 两融日频新造 15 因子：周频匹配没过；附两个强慢因子 | 判负（周频） |
| `margin_monthly_incr` | 两个两融慢因子换皮过、组合层没过 | 判负 |
| `model_performance` | 主模型回测表现页（净值/回撤/分年/热图），引擎调 `caliber` 同源 | 工具保留（产物） |
| `model_state_probe` | 五类模型自诊断 0/5 显著，8 个仓位臂全败 | 判负 |
| `multihorizon_fusion` | 多 horizon 前融合「年化没变高 = 没用」 | 判负 |
| `news_alpha_probe` | news-only 可交易 IC 仅 0.0098(h1)/0.0174(h20)，融合在噪声内 | 判负 |
| `p1_sequence_predictor` | 曾报 GRU +57%，自证核心结论不成立 | 判负 |
| `p1b_prod_baseline` | 同口径复验：P1 GRU 优势不成立（IC≠可交易收益） | 判负 |
| `p2_objective` | 损失函数 / 样本权重双维扫描无增量 | 判负 |
| `panels_rebuild_incident` | `panels_neu` 三度中断，缺陷全在守卫/写盘层，已修复 | 事故记录 |
| `pead_probe` | 预告/快报/SUE 14 因子已在生产池，事件族 IR 0.08–0.11 判否 | 判负 |
| `st_guard` | 状态表断更致 ST 剔除静默失效；回测侧正确、实时链已修 | 事故记录 |
| `portfolio_weighting` | 优化层空白维：TopK45 + inv_vol + buf1.5 | 采纳 |
| `pv_marginal` | 量价边际曲线并非平滑见顶 | 归档 |
| `regime_probe` | Phase 0 见肉，但条件化最终不立项 | 判负 |
| `risk_budget` | 风险维度已探：市值中性化 −6.4pp/年，行业中性化近乎免费 | 归档 |
| `seg_weight_probe` | 华泰学分钟权重：12 段动量信息只在 seg12，判负 | 判负 |
| `size_neut_strength` | α 0→1 年化单调降，市值暴露是收益来源非旋钮 | 判负 |
| `solo_signal` | `gbdt_mid13` 维持，首次在 solo 自身执行层验证 | 采纳 |
| `solo_weekly` | 周频判负：信号没错，换手 4 倍吃掉 19.5pp | 判负 |
| `exec_phase_month_open` | 「成交提前到月首开盘」判负 | 判负 |
| `rtl_phase_tiers` | 三档相位补齐：对外数字是抽签最大值（27bp 口径） | 采纳（改收益口径） |
| `rtl_rebalance_timing` | 相位极差是文献定名的不可补偿风险，非策略缺陷 | 采纳（改收益口径） |
| `sector_risk_budget` | 行业集中度约束：从标签去重升级到风险同源 | 判负（该维度收口） |
| `style_exposure` | 定版持仓的 Barra 风格体检：广度=低波+价值，k8=微盘低波价值（非高 β） | 工具保留 |
| `text_factor_probe` | `txt_*` IR 0.008~0.105；融合增益被安慰剂证伪 | 判负 |
| `textmining` | 文本因子管线产物目录的分层布局（非实验结论） | 工具保留 |
| `yqcore` | YQ 核心产品线（solo/focus 合并为「集中档」两版本） | 采纳（产品线） |
| `timing_probe` | 择时族入口：日收益自相关 +0.048、月度方向 0/7，可实现上界≈满仓 | 判负 |
| `timing_daily_train` | 日频训练 + 月频执行补测判负 | 判负（该格子收口） |
| `timing_lit_review` | 择时 / 大盘预测外部文献核查，共识与实测一致 | 工具保留 |
| `kronos_probe` | Kronos 零样本 A 股截面排序判负（DL 择时第一例） | 判负 |
| `timing_conditioned` | P0 条件化择时 + P1 SOP 收益分解，两者均判负 | 判负（P0、P1 均收口） |
| `structural_fake_panels` | 11 个「结构性无救」假面板的归因与处置 | 事故记录 |
| `strategies` | ETF 策略入口页（`strategy_home.py` 生成） | 工具保留 |
| `caliber` | 统一口径基线落盘（`baseline_prod/fair/impact/flat.json`） | 工具保留 |
| `cpcv_h1` | h=1 CPCV 无偏评估（2026-09-11 重生成） | 工具保留 |
| `sop_timing` | P1 SOP 收益分解产物；分析合并写 `timing_conditioned/` | 工具保留 |
| `freq_tune` | 调仓频率精修（含引擎修复前存档） | 工具保留 |
| `multiyear` | 多年度 OOS 稳健性（2026-09-01 修复后重跑） | 工具保留 |
| `buffer_tune` | 换手缓冲带调参 | 工具保留 |
| `gtja_repro` | 国金因子复现对照（读自身 `baseline.csv`） | 工具保留 |
| `risk_decomposition` | 组合风险分解报告（Euler 分解 / 因子方差贡献 / VaR 成分） | 工具保留 |
| `ml_synthesis_h1` | 归档时代产物（原读取方 2026-11-19 已删，面板保留） | 工具保留 |
| `investment_report` | HS300 时代交付物存档（年化口径 ~3% 偏移待重跑） | 工具保留 |
| `walk_forward`, `two_periods` | 早期回测产物（原读取方 2026-11-19 已删） | 工具保留 |
| `_htai_gp` | 华泰 GP 挖掘对照数据 + 手写方法论总结 | 工具保留 |
| `neutralize_vectorization` | neutralize 逐日循环向量化的等价性证据与计时 | 工具保留 |
| `e2e_p0_intraday` | 日内 P0 A/B 链路（2026-09-23 五合一） | 工具保留 |
| `holder_dyn` | 股东动态 9 因子三探针（2026-09-23 二合一） | 工具保留 |
| `limit_pos` | 涨跌停纸面因子治理（2026-09-23 二合一） | 工具保留 |
| `portfolio_ppo_phase1` | stage2 组合 PPO（hs300/zz1000）平价验证收口，未替代简单 buffer 生产层（脚本已删） | 归档 |
| `galaxy_l1` | 银河 0608 研报 L1 复现（脚本已删，2026-11-19） | 工具保留 |
| `fundamental_blend` | 基本面族慢速权重融合对照 | 工具保留 |
| `stack_blend` | stacking 融合权重实验（脚本已删，2026-11-19） | 工具保留 |
| `alla_arms` | 四臂（alt/base/rre_0.3/rre_0.5）特征集对比 | 工具保留 |
| `alla_daily_ortho`, `alla_daily_h1h5`, `alla_daily_det_c`, `alla_daily_ortho_check` | 定版前快照（已作废，勿再新增） | 工具保留 |
| `panels_neu_backfill` | `panels_neu` 882→920 补齐 38 缺的证据 | 工具保留 |
| `pbo_rolling_ortho` | ortho 臂 PBO（过拟合概率）检验 | 工具保留 |
| `horizon_mix` | horizon 混选（h1+h5 集成 vs 纯 h1）+ close 口径对照 | 工具保留 |
| `prod_pipeline_gap` | 生产管线 vs 回测管线 2×2 缺口诊断 | 工具保留 |
| `daily_review` | 每日复盘与探针日志 | 工具保留 |
| `daily_determinism` | 出榜链确定性判定：链路严格确定，偏差来自未定稿代码 | 工具保留 |
| `altdata_cls_audit` | 财联社电报全量回补审计（119.2 万条） | 工具保留 |
| `altdata_macro` | 东财宏观日历三次补抓运行日志 | 工具保留 |
| `alt_paper_fingerprint` | alt 族 28 因子纸面指纹体检（仅 1 个通过） | 工具保留 |
| `clean_label_alt` | 可交易掩码修标签后，28 个 alt 因子 gain 重测 | 工具保留 |
| `signal_mktcap_drift` | 入选信号市值漂移（月/年）追踪 | 工具保留 |
| `structured_evidence_recalc` | qcut 分箱坍缩扫描 | 工具保留 |
| `kronos_smoke`, `tabpfn3_smoke` | Kronos / TabPFN3 模型冒烟结论 | 工具保留 |
| `portfolio_phase2_smoke` | 组合优化 Phase 2 冒烟 | 工具保留 |
| `portfolio_phase2_mask_smoke` | 掩码注入验证冒烟（ppo/qp/ew 全臂） | 工具保留 |
| `llm_mcts_phase0` | LLM-MCTS Phase 0 四臂冒烟 | 工具保留 |
| `tabpfn_rolling_compare_smoke` | 表格基础模型对照 runner 的 gbdt 臂冒烟 | 工具保留 |
| `ic_headroom` | IC 可达上界扫描：最优线性合成 0.0785 | 工具保留 |
| `dpp_sigma_sweep` | DPP sigma × quality 扫描：s≥0.2 全平 | 工具保留 |
| `sync` | 产物同步 zip（本地保留，2026-10-27 已移出跟踪） | 工具保留 |
| `capacity_table` | 集中度 × AUM 二维容量表（脚本已删） | 工具保留 |
| `barra_cne6` | CNE6 风格回归产物（因子收益 / t / 残差面板） | 工具保留 |
| `chip_behavior_probe_2026-10-27` | 行为金融「筹码/换手」廉价探针 | 判负 |
| `cyq_probe_2026-11-18` | CYQ 筹码分布三因子，L1~L5 无一过筛 | 判负 |
| `network_probe_2026-10-27` | 跨股票网络中心度 P1 探针 | 判负 |
| `cohort_mom_probe` | 建仓后分组动量探针 | 判负 |
| `hp_search_ic` | 超参扫描（只比可交易 IC 的收口证据） | 采纳 |
| `retrain_freq_ic` | 重训频率对照（逐日/周/月/季） | 采纳 |
| `intraday_daily` | 日内因子日频组合（期限对齐）——第一次真正跑日频信号×日频调仓 | 判负 |
| `intraday_half_life_probe` | 日内因子半衰期单表探针 | 归档 |
| `member_blend12` | stacking 成员 12 选融合的指标快照 | 判负 |
| `text_factor_probe_smoke` | `text_factor_probe` 的冒烟子集 | 判负（随父实验） |
| `alla_rolling_jq_base`, `alla_rolling_jq_amt` | 成交金额族 A/B 两臂（结论真源 `jq_amount_roll/README.md`） | 判负 |
| `alla_rolling_jqs_base`, `alla_rolling_jqs_amt` | 同上两臂的 M 频单轨快照 | 判负（随父实验） |
| `alla_rolling_macrof`, `alla_rolling_newsf` | altf P1 宏观/新闻族臂（`_base` 已清，pred 保留） | 工具保留 |
| `alla_rolling_macrof_base`, `alla_rolling_macrof_h20`, `alla_rolling_newsf_h20` | altf P1 旁路特征臂：ΔIC −0.0007 / −0.0005，判负 | 判负 |
| `alla_rolling_ortho920tl` | 批次1 v1 主跑（标签治本臂），出数即遇基本面面板网格污染，由 v2 臂取代 | 归档 |
| `alla_rolling_ortho920v2` | 批次1 v2 完整口径定版臂（h1020⊕s0.5 17.87%/0.781），后被 fundind 臂演进取代 | 归档 |
| `alla_rolling_ortho920nolabels` | 无标签治本对照臂（`--tradable-labels` 关） | 归档 |
| `alla_rolling_ortho920tl_lblgauss` `alla_rolling_ortho920tl_lblco` `alla_rolling_ortho920tl_lblir` `alla_rolling_ortho920fundind_lblco` | 标签工程四臂：gauss 零增量、co/ir 负增量弃用、隔夜标签臂判负（双基座互证）——标签线彻底收口 | 判负 |
| `alla_rolling_ortho920e4` `alla_rolling_ortho920e4force` | E4 交互双路径（池竞争 + 强制注入）+0.14pp 噪声级 | 判负 |
| `alla_rolling_ortho920mf` `alla_rolling_ortho920fundind_mf` `mf_fundind_check` | mf 市场特征线收口（批次12②→14）：+1.44pp 系去 fundind 混杂，干净单臂 +0.49pp 不达 ≥+1pp | 判负 |
| `alla_rolling_ortho920fundind2` `alla_rolling_ortho920fundind3` `alla_rolling_ortho920fundind4` `alla_rolling_ortho920fundind5` | fundind 定版臂重建轮次产物（现行生产读 `alla_rolling_ortho920fundind`） | 归档 |
| `alla_rolling_ortho920fundind_h40` | h40 预测臂（h40 判否证据见 `horizon_h40`） | 归档 |
| `alla_rolling_g_base` `alla_rolling_g_base2` | fd/im 字典因子对照的同态基线臂（扩容前后两版） | 归档 |
| `alla_rolling_im15` | im 精选15 强注臂：G1 信息过（ΔIC +0.0091）/ G2 经济不过（Δ年化 −2.7pp）——快信息与月频调仓错配 | 判负 |
| `alla_rolling_fdnat` | fd 字典因子扩池自然竞争双 FAIL（ΔIC +0.0001 / Δ年化 +0.13pp），与 im15 合成「字典因子进月频模型」双路径判负闭环 | 判负 |
| `alla_rolling_ab_f80` | f80 特征预算对照臂（f50 定版胜出） | 归档 |
| `alla_rolling_ab_f50fe` | f50 + fe_（快报/预告字段覆盖）特征臂，随 `f50-fundfresh-cf` 判负 | 判负（随父实验） |
| `alla_rolling_gbdt` | gbdt 臂 IC 统计对照快照（仅 ic_stats.csv） | 归档 |
| `buffer_arm_920` `buffer_arm_920v2` `buffer_arm_920v2_defv` `buffer_arm_920fundind_defv` `buffer_arm_920fundind3_defv` `buffer_arm_920fundind4_defv` | buffer 臂 defv 信号扫描产物（每臂一轮）；buffer 终版 15/40 已定版，现役锚点在 `cheap_lever_scan` / `k8_buffer_scan` | 归档 |
| `fundamental_blend_920` `fundamental_blend_920v2` `fundamental_blend_920v2_T3` `fundamental_blend_920v2_T6` `fundamental_blend_920v2_T12` `fundamental_blend_920_hd` `fundamental_blend_920fundind` `fundamental_blend_920fundind2_altnews` `fundamental_blend_920fundind3` `fundamental_blend_920fundind4` `fundamental_blend_920fundind5` `fundamental_blend_920fundind_full` | 慢信号各臂重跑与 T 窗/变体扫描：无一胜过标准慢信号（T=24、fundamental 族滚动 ICIR 线性） | 归档 |
| `horizon_mix_920` | E1'' horizon 定版：h1020 四周期秩平均 +3.31pp **采纳为定版成分** | 采纳 |
| `horizon_mix_920v2` `horizon_mix_920fundind` `horizon_mix_920fundind3` `horizon_mix_920fundind4` `horizon_mix_920fundind5` | 各臂 horizon 复跑（h1020 结论同源） | 归档 |
| `horizon_verdict_920` | h20⊕s0.5 生产壳五门实测：不可分辨（日相关 0.9974）未过门槛。常识：生产壳里 IC 与年化反向单调，horizon 是换手旋钮不是信息源 | 判负 |
| `horizon_h40` | h40 新周期腿三层否证：IC 增量纯属 40 日收益平滑算术、预测相似度 0.9498、信号层 ΔIC −0.0023 | 判负 |
| `stack_blend_920` `stack_blend_920v2` | E3'' stacking blend 复核：学权对定版无增量 | 归档 |
| `blend_verdict_920` | λ 密集网格 11 档 + 七道门 + 费率敏感性：九档候选无一过门，λ 维持 0.5 | 归档 |
| `blend_weight_920` | 快慢融合 λ 补扫九档：λ≤0.4 是平台、0.5 起单调衰减；0.5 是换手选择非最优点 | 工具保留 |
| `views_arm_920` | 观点注入三臂零增量（BL 跑输等权、特征复制臂结构性零作用）；bp 观点本身正确，败在注入机制 | 判负 |
| `views_arm_920_smoke` | 观点注入冒烟臂 | 判负（随父实验） |
| `cvar_arm_920` | CVaR QP 组合臂：Sharpe +0.026 但换手 3.7× 且年化更低，buffer(15/40) 帕累托占优 | 判负 |
| `batch_920_consolidated` | 920 治理批次 1–14 收尾对照表（该系列全部裁决的集中证据） | 工具保留 |
| `rebuild_impact_920` | 面板重建对定版信号差量分析；定案 λ/h1020/buffer 一律不动、报数窗口定 2019 起（`v2-dingban`） | 归档 |
| `panel_leak_audit` | 全库面板前视体检：把「哪几块面板还在用未来数据」变成清单 + 重建前后同判据对照 | 工具保留 |
| `frontier_audit_920_reval` | A1/A2 增量方向 920 复验三臂全败（负向 overlay / 二阶融合 / h60 第二策略），A1/A2 线关闭 | 判负 |
| `ai97_pbo` | 华泰 AI97 RL 挖掘：PBO 0.704 + 100k 步真实样本外失效 | 判负 |
| `alphapool_ppo` | alphapool PPO 三臂：臂间差异 < seed 噪声，RL 挖掘线收口 | 判负 |
| `em_rating_probe` | 分析师评级：18.4% 触及 / +0.006pp——没有决策可改 | 判负 |
| `event_driven_probe` | 事件驱动 L1：`inc_pure` 董监高主动增持过全部四条判据，进 `strategy/event_driven.py` | 采纳 |
| `event_opt_probe` | inc_pure 优化 6 臂 + 5 新事件族：5 无效 1 噪声，且非独立腿 | 判负 |
| `event_reach_probe` | 事件族触及度 + 上帝视角天花板：7 族全判负，没有一族能从 K15 挣出立项的钱 | 判负 |
| `event_chain_probe` | L3 事件链：8/10 子集 Δ 为负；「先减持后增持=波段」「暴跌后增持=护盘」彻底否定——alpha 来自「董监高自购」动作本身 | 判负 |
| `event_industry_probe` | L4 行业密度：行业口径保留率 10.8%，数学必然稀释，双安慰剂不过 | 判负 |
| `exec_fill_probe` | inc_pure 执行检验：能买进（建仓日封板 0.00%）但必须开盘集合竞价，VWAP/收盘成交损失 4.3~5.3pp/年 | 采纳（执行口径并入 playbook） |
| `exec_fill_probe_h10` | inc_pure 持有期 H=10 变体执行检验（结论随 `exec_fill_probe`） | 归档 |
| `inc_pure_playbook` | inc_pure 实盘落地清单 + 出单器（四条事件条件 + T+1 开盘建仓 20 日持有） | 采纳 |
| `inc_pure_live` | 出单器运行产物（`scripts/live/inc_pure_live.py`） | 工具保留 |
| `etf_pool` | 全市场 PIT 池 vs 手写 50 只：不更好（−1.1pp）；只采纳「上市满 3 年」筛选 + Top5→Top3（2026-11-28） | 采纳（规则并入生产） |
| `topping_risk` | 追顶风险四手段测试（2026-11-26）：唯「过热降仓」有效且便宜——Sharpe +0.056 / 21/21 相位改善、MDD −7.0pp ⇒ 周频 topping-guard overlay 已生产化 | 采纳（已改配置） |
| `sws_timing_probe` | 纯择时第一篇：申万行业轮动门槛探针判负 | 判负 |
| `rev_shell_probe` | rev_shell@000001 稳健性六门全过（+2.66pp / NW-t 1.74），壳抽取共享件 `scripts/timing/shell.py`；纯择时线采纳候选腿 | 工具保留 |
| `revshell_stitch_probe` | rev_shell 与生产 breadth 缝合判负 | 判负 |
| `multisrc_timing_probe` | 纯择时第三篇：多源日频判负（@10bp −1.60pp）；rev_shell 强于全部多源腿 | 判负 |
| `hf_minagg_probe` | 纯择时第二篇：华福分钟聚合判负（L1 复现成立） | 判负 |
| `frontier_timing_probe` | 前沿源甄别：L1 过门、us_ret1 曾为最强腿，后被 vr 取代（第七篇兑现判负） | 归档 |
| `intraday_source` | 日内数据源可交易性复核：成本墙（调仓频率选频规则三连败之一） | 判负 |
| `info_gap` | 信息差增量扫描：不做，信号保持不动 | 判负 |
| `top10_sharpe` | 「中国因子十强」复现 + 增量检验：t10_* 入库独立数据集；近重复残差 IC ≈0，金额族容量未验 | 工具保留 |
| `yelaoshi_first_board_2026-10-25` | 叶老师首板复现判负（产物已删剩结论文档） | 判负 |
| `raft_weight` | 「检索相似片段决定训练样本/窗口」判负，此线勿再提 | 判负 |
| `tabfm_rolling` | 表格基础模型 rolling 三池对照：ICL 不跨大截面，gbdt IC 4.4 倍反超 | 判负 |
| `mf10_t_scan` | mf10 T∈{3,6,9,12,24} 扫描不显著 | 判负 |
| `portfolio_phase2` `portfolio_phase2_full` `portfolio_phase2_full_parts` | 组合优化 Phase 2 全量臂：无稳健超额（RL/QP 线收口） | 判负 |
| `focus_signal_compare` | focus 信号对比探针（脚本已删 2026-11-28，结论归 `focus_upgrade`） | 归档 |
| `alla_daily_solo_f50` | solo f50 口径出榜历史产物（2026-11-02 停） | 归档 |
| `style_attribution` | 定版持仓风格归因产物（`scripts/portfolio/style_attribution.py`） | 工具保留 |
| `library_metadata_backfill` | 因子库 family 100% / formula 90.3% 回填记录 | 归档 |
| `new_source_scan` | 新数据源复核：本地数据已榨干 | 判负 |
| `vol_target_920` | 目标波动 overlay 在定版底座复验判负 | 判负 |
| `vol_target_920_const` | 目标波动 overlay 的恒定敞口对照臂 | 归档 |
| `gflownet_ckpt` | GFlowNet 因子挖掘的模型权重存档（12 个 `.pt`） | 工具保留 |
| `_rebuild_logs` | 前视修复后重建的全程日志 + `HANDOFF.md`（根部散落 log 已归位于此，2026-11-28） | 归档 |
| `buffer_sweep_p2`、`buffer_sweep_p2_v2` | 缓冲带二阶段网格扫描（每格一目录） | 归档 |
| `e2e_backtest` | HS300 时代 e2e 产物（结论见 §三.17，数字带 ~3% 年化口径偏移） | 工具保留 |

### 1.3 文档与散件

- `docs/` 自成体系，导航见 `reports/docs/README.md`；研报研读笔记在 `docs/research_notes/`（不做合并）。
- 主要笔记：`docs/research_notes/文本选股研报解读与数据源调研.md`、`docs/research_notes/另类数据调研三部曲_2026-09-20.md`、`docs/research_notes/短板匹配与微信文章研读_2026-09-22.md`、`docs/research_notes/国泰海通七维共振_方法论评述_2026-11-02.md`（其余篇目见该目录）。
- 关键文档：`docs/design/yuriquant_project_overview/`、`docs/design/yuriquant_model_layer_design/`、`docs/design/yuriquant_training_discipline/`（三条设计说明）；`docs/另类数据管道_数据源说明.md`；`docs/consistency_checks/`（研报口径与公平性核对）；`archive/ml-synthesis-hs300-report/`（已归档 ML 合成交付报告）。
- 历史清理记录（原 §四，2026-11-25 迁出）：`reports/docs/archive/清理记录_2026-11-25.md`。

### 1.4 根部散件（**接口文件，勿移动**）

| 文件 | 说明 | 硬引用点 |
|---|---|---|
| `experiments.csv` | 实验台账 | `research/experiments.py:35`（`DEFAULT_PATH`） |
| `intraday_stat_checkup.csv` | 分钟统计因子体检报告（结论已收口） | `scripts/factors/build_intraday_stat_factors.py:271` |

> 根目录除 `README.md` 外只允许上述 2 个接口文件，移动即静默断链。

### 1.5 日志与内部工作区

| 位置 | 说明 |
|---|---|
| `logs/` | **不属于任何单一实验**的跨主题运行日志。属于某实验的日志一律放该实验目录内 |

### 1.6 归类约定（**长期规则，新产出必须遵守**）

> 2026-11-25 压缩时误删，同批复原。`scripts/README.md`、`reports/docs/README.md`
> 共 4 处引用本节，删了就是死链。

| 产出类型 | 去处 | 命名 |
|---|---|---|
| 单次实验的完整产物（回测/评估/合成） | `reports/<实验名>/` | 目录名 = 脚本名去 `run_`/`_run`；同族合并父子目录 |
| 该实验的运行日志 | **同实验目录内**，不另建 `logs/` | `<脚本名>_run.log`；多臂加 `_placebo.log` |
| 口径 / 一致性 / 公平性核对报告（.md） | `docs/consistency_checks/` | `<标的>_<核对主题>.md` |
| 设计文档 / 蓝图 / 方法论 | `docs/design/<主题>/` | — |
| 研报解读、数据源调研笔记 | `docs/research_notes/` | — |
| 研报 PDF 文字提取中间产物 | `_tmp/`（可重生成，**当天清**） | 工具 `scripts/data_tools/dump_pdf_text.py` |
| 跨实验台账 / 全局报告 | 根部（**仅 §1.4 那 2 个**） | 不改名、不移动 |
| 不属于任何单一实验的日志 | `logs/` | — |
| 已归档、不再重跑的交付报告 | `archive/` | — |
| 当日临时 pytest 输出 / smoke JSON / 探针日志 | `_tmp/`，会话结束删除 | 以 `_` 开头 |

三条硬规则：

1. **新实验用工具建目录，别手敲 `mkdir`** ——
   `python -m scripts.data_tools.new_experiment <名> --desc "<假设>" --script <脚本>`，
   一条命令建目录 + 四要素模板 + 在 §结论速查 登记 `进行中`。手敲的目录没有判定行，
   以后没人知道它是什么、能不能删。
2. **临时件带 `_` 前缀且只放 `_tmp/`**，当天清；落根目录的 `_` 文件视为待清理。
3. **移动前先查引用** —— `grep -rn "<文件名>" --include=*.py --include=*.md .`；
   有命中就保持原位或同步改代码并跑测试。`reports/` 整体 gitignored，删除不可经 git 恢复。

### 1.7 缩写与内部代号对照表（2026-11-28 建立，single source）

新名字必须能在此表查到；造新代号时**同批登记本表**。

| 代号 | 含义 | 定义/登记处 |
|---|---|---|
| `alla` / `all_a` | 全A 股票域。`alla` = **实验线/脚本前缀**（alla_daily_rank、rolling_grid_alla），`all_a` = **数据集名**（all_a_2018_2026）——两层语义，两套拼法并存是约定不是漂移 | `research/alla_common.py` |
| `dingban` | 定版口径（出榜 preset key，拼音）：快信号 h1020 ⊕ 慢信号 s0.5 + buffer(15/40) | `scripts/pipelines/alla_daily_rank.py` `PRESETS` |
| `defv` | **dingban 的产物侧别名**（out_tag）⇒ 目录 `alla_daily_defv/`、信号文件 `defv__h*.parquet`、variant 名 | 同上 `PRESETS['dingban']['out_tag']`；`evaluation/signal_ensemble.py` |
| `h1020` | 快信号 = h1/h5/h10/h20 四 horizon 秩平均（ens_h1020） | `evaluation/signal_ensemble.py` + `caliber.py` |
| `s0.5` | 慢信号融合权重 λ=0.5（0.5·rank(h1020) + 0.5·rank(slow)） | 同上 `slow_blend` |
| `slow` / 慢信号 | 基本面族中性化面板合成的低频信号（`fundamental_blend::build_slow_panel`） | `evaluation/fundamental_blend.py` |
| `f50` / `f80` | 特征预算 50/80 席（入模因子数）；f50 为现行定版 | `evaluation/caliber.py` + `config/baselines.yaml` |
| `ab_f50` / `ab_f80` | A/B 对照臂（ab = A/B 对照）：f50/f80 特征预算的滚动 pred 产物族 | `caliber.SIGNALS` + `reports/alla_rolling_ab_f50/` |
| `920` / `882` | 因子库口径代号：920 = 现行定版库（对照旧 882 ortho 口径）；见到的 `*_920` 脚本/目录由此来 | `caliber.py` |
| `panels` / `panels_neu` / `panels_neu_fundind` | 因子库三层面板：原始 → 中性化（neu = neutralized）→ 基本面族只剥行业覆盖层（fundind = fundamental-industry）。顺序敏感：重建必须 _base→panels→neu→fundind | `scripts/builders/build_alla_factor_neutralized*.py` + `rebuild_panel_library.py` |
| `yqcore` | YQ 核心股票产品线（唯一拼法，2026-11-28 起连写；产物目录 `reports/yqcore/`） | `strategy/registry.py`（装配）+ `strategy/catalog.py`（展示） |
| `k8` / `k15` | 股票线集中档位：TopK 持仓数 8/15（k8 另加每申万一级 ≤1 只） | `strategy/registry.py` `TIERS` |
| `breadth` | 广度档：Top-Frac 全宽（约 Top15% 带 buffer），与 k8/k15 同属三档 | 同上 |
| `buffer(15/40)` | 缓冲带参数：建仓分位 0.15 / 保留分位 0.40（`BufferedTopFracLongOnly`） | `strategy/cross_section.py` |
| `etf_monthly` / `balanced` | ETF 轮动两档：月频 Top3（生产）/ 周频 ERC（2026-11-28 从看板退役，参数保留） | `research/etf_contest_spec.py`（参数真源）+ `RETIRED_PROFILES` |
| `mom_crowd_f20` | ETF 生产信号：20 日动量 ∧ 份额拥挤分位 ≤0.80 掩码 | `research/etf_rotation_panels.py` |
| `inc_pure` | 董监高**增持**纯事件线（H=20） | `strategy/event_driven.py` |
| `topping(-guard)` | 过热降仓 overlay（周频 R2 规则） | `research/topping_overlay.py` + `baselines.yaml overlays` |
| `pit` | point-in-time（时点正确性）；因子名尾缀 `_pit` = 按披露日取当期值 | `data/point_in_time.py` |
| `sdk` | 商业数据源 SDK（银河 AmazingData） | `data/datasource.py` + 根 README |
| `solo` | 单策略纸面账户链（yqcore-K8 的榜单走 `alla_daily_solo*` 出榜、`solo_live` 重估） | `scripts/live/solo_live.py` |
| 数据根表分类 | read-through（消费即增量，「停更」=无人在读）/ 直写事件表（须显式生产者）/ 日程表（滚动窗口）三类；**全量表→生产者总表登记在 `data/cache.py` 文件头** | `data/cache.py` + `config/schedule.yaml` |

## 二、主线实验谱系（读报告前先看这个）

```
全A滚动实验（rolling_grid_alla.py，全A 5549 股 × 900 因子 × 2018-2026）
├── alla_rolling/          zscore 臂（主数据枢纽，_base/pred/selection 被生产读取）
├── alla_rolling_mixed/    mixed 臂   → 已删（2026-09-11 删主产物 / 09-16 残存 _base 亦移除，结论见 §三.1）
├── alla_rolling_nofund/   基本面消融 → 已删（同上，结论见 §三.2）
└── alla_rolling_ortho/    ortho 臂 = 管线默认（最终臂）
     └── 下游生产：model_portfolio/（组合交付）、alla_daily/（每日排名）、
         alla_attribution/（归因复核）
HS300 时代（已被全A线取代；仅存 walk_forward / two_periods / investment_report /
model层 / ML合成，其余已删、可重跑复现——结论见 §三.13~17）
```

---

## 三、已清理目录的结论备份（2026-09-11 删除，原文不可恢复）

1. **`alla_rolling_mixed/`**（约 1.2GB）——mixed 臂（仅基本面族中性化）。结论（册Ⅰ 附录）：
   全正交 +1.6pp/年 > 混合 +0.1pp ≈ 不正交；增量几乎全来自量价，40/42 个 h1 配置全正交占优。
   重生成 `rolling_grid_alla.py --preproc mixed`。*（09-16 残存 `_base/` 446MB 亦删）*
2. **`alla_rolling_nofund/`**（约 1.2GB）——排除基本面族消融。结论（同上）：基本面/股东族
   ~+0.7pp/年（含族 +10.2% vs 纯量价 +9.5%）。重生成 `--ablation`。*（`_base/` 亦删）*
3. **`alla_rolling_mixed_run.log`** —— 随臂删除的手动重定向日志。
4. **`gbdt_tune/`** —— 引擎修复前（2026-08-25）网格：h=1 × frac=0.2 最优（成本后 27.0% /
   Sharpe 1.70），h=3/5 全负；后证实是 h>1 引擎 bug 伪结果，不可引用。其「h1 + Top20% 甜点」
   已演进为 `model_portfolio` 固化配置。
5. **`gp_tune/`** —— 旧版 GP 预算网格：seed 间方差大、最优 test IC 0.025（train 0.063）；
   已被重写后的 `gp_tune_budget.py` 取代。
6. **`cpcv_eval/`** —— horizon 混选 CPCV（修复前）：ridge IC 0.044 / gbdt 0.050，15/15 路径为正，
   但含 horizon 选择偏差；已被无偏版 `cpcv_h1/` 取代。
7. **`adaptive_long_validation/`** —— 自适应调仓 ov30–ov55 Sharpe 全负（−0.15 ~ −0.78）vs 月频
   基线 0.06，阈值越敏感损耗越大 ⇒ **不采用自适应调仓**。
8. **`adaptive_rebalance/`** —— ov40 最优（Sharpe 0.84 vs 基线 0.57），但整体超额为负、样本约
   2 年 ⇒ 未采纳进固化配置。
9. **`timing_vs_crosssection/`** —— 目标波动 / 状态机择时均不优于纯截面（Sharpe 0.57 / 0.54 /
   0.29，2025 年段）；与 `position_overlay_grid` 一致：overlay 只压回撤、不提升 Sharpe。
10. **`select_hs300_2025/`** —— HS300 选股演示（幸存者偏差修复前，数字虚高：top30 年化 48% /
    Sharpe 2.54）；原 `select_stocks.py` 已于 2026-11-18 随 `scripts/archive/` 删除，只能从 git 历史取。
11. **`textmining_txt/`** —— 文本挖掘早期 txt 堆放处，已被 `textmining/` 分层布局取代，无引用。
12. **`models_mock/`** —— 旧模型台账（生成脚本已删，2026-11-19；产物只读）。
13. **`diagnose/`** —— 单因子 vs 模型同口径诊断：负 IC 单因子 top50 超额 +20%~+36%，实为
    高波动 / 高 beta 风格暴露（册Ⅰ 附录）；`diagnose_factor_vs_model.py` 可复现。
14. **`diagnose_neu/`** —— 中性化前后：模型 IC 0.059→0.015 而超额 −17.8%→−8.9% ⇒ 剥离风格后
    趋近纯 alpha（与 investment_report「中性化是变现关键」同源）；`diagnose_neutralized_compare.py`。
15. **`screening/`** —— AlphaEval 筛选漏斗：821 → PPS 234 → DPP 164 → RRE 149，
    max|corr| 1.000→0.978；`factor_screening.py`。
16. **`ml_algorithm_compare/`** —— 9 特征 × 2019-2026 OOS：gbdt 0.051(t=5.8) > ridge 0.044 >
    TabICL 0.029 ⇒ **gbdt 系最优，表格基础模型无优势**；`ml_algorithm_compare.py`。
17. **`e2e_backtest/`、`e2e_picks/`、`optimize_e2e/`、`signals/`、`multi_period/`** —— HS300 时代
    e2e 与演示产物（数字带 ~3% 年化口径偏移，册Ⅰ §一 待重跑）。结论：等权 top50 +16.2% 跑输
    全池等权 +30.8%；风格中性化 16.2%→27.0%（Sharpe 0.41→0.66）；周频被证伪；最优 = 月频 +
    中性化（已并入 investment_report）。原脚本 2026-11-18 随 `scripts/archive/` 删除；
    `daily_hs300.parquet` 2026-08-26 停更，复现仅限该缓存窗口。
18. **`intraday_stat_checkup_run.log`** —— 手动控制台重定向日志，结论在同根 `.csv`，无独立价值。

### 落地目录已清理，仅存判定（2026-11-25 全量对账）

全量对账发现索引里有 90 个目录条目指向 `reports/` 下**已不存在**的目录（2026-11-18 起的多轮
瘦身只删产物、没回头改索引）。这些条目的结论多数在清理记录里留档，
索引行已删。当时误挂进本小节的 7 个**现存**目录（`blend_weight_920`、`new_source_scan`、
`vol_target_920(_const)`、`gflownet_ckpt`、`_rebuild_logs`、`buffer_sweep_p2(_v2)`、
`e2e_backtest`）已于 2026-11-28 归位 §结论速查——它们在盘、有判定，不算已清理。
未被收录的其余失效目录，判定与结论见 `docs/archive/清理记录_2026-11-25.md` 各期条目。

---

## 四、清理记录

历史清理记录（2026-10-27 及各期目录增删/迁移）见 `reports/docs/archive/清理记录_2026-11-25.md`。
