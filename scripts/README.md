# scripts 入口索引

> 自动生成（93 个活跃入口）。改脚本 docstring 后运行 `python -m scripts.data_tools.gen_scripts_index` 更新；`--check` 校验是否过期。

约定：`python -m scripts.<目录>.<文件名>` 运行；`scripts/archive/` 已于 2026-11-18 整体下线（活代码已上移，其余删除）；实验结论查 `reports/README.md` §一「结论速查」，产物落盘规则见其 §1.6。

## builders

| 脚本 | 说明 |
|---|---|
| `builders/build_alla_alpha_panels.py` | 全A公开因子面板重建（alpha101/158/191/360）→ all_a_2018_2026 数据集。 |
| `builders/build_alla_altfactor_neu.py` | alt 族（altf 20 因子）的 panels_neu / panels_neu_fundind 回填（family-aware）。 |
| `builders/build_alla_altfactors.py` | 全A 另类数据三族因子（altf 族）→ 并入 all_a_2018_2026。 |
| `builders/build_alla_analyst_factors.py` | 全A卖方分析师评级、目标价与研报文本因子面板（analyst 族）→ 并入 all_a_2018_2026。 |
| `builders/build_alla_bargain_factors.py` | 议价能力因子族（bargain）——招商《波特五力的投资全解析》第二章口径。 |
| `builders/build_alla_barra_styles.py` | Barra CNE6 风格因子原始暴露面板（简化版）→ all_a_2018_2026/panels_barra/。 |
| `builders/build_alla_constructed_factors.py` | 构造型基本面因子族（B++）→ 并入 all_a_2018_2026 数据集。 |
| `builders/build_alla_disc_holder_dyn.py` | 大宗折价率 + 股东明细动态因子 → 并入 all_a_2018_2026 数据集。 |
| `builders/build_alla_event_factors.py` | 全A事件驱动短周期因子面板（evt 族）→ 并入 all_a_2018_2026 数据集。 |
| `builders/build_alla_factor_neutralized.py` | 预计算全注册因子的因子层中性化面板（#3 优化）。 |
| `builders/build_alla_factor_neutralized_fundind.py` | E5 变体：基本面族「只对行业中性化」的面板变体。 |
| `builders/build_alla_fd_daily_factors.py` | 全A纯日线《因子字典》因子族（fd_daily，18 个）→ 并入 all_a_2018_2026 数据集。 |
| `builders/build_alla_fundamental_factors.py` | 全A财务报表基本面因子面板（B族）→ 并入 all_a_2018_2026 数据集。 |
| `builders/build_alla_growth_shape_factors.py` | 成长路径/动能形状因子族（gpath）——招商《成长投资全解析》第三、四章口径。 |
| `builders/build_alla_holder_dyn_factors.py` | 全A 股东/内部人**动态持股**因子面板（holder_dyn 族）→ 并入 all_a_2018_2026。 |
| `builders/build_alla_holder_factors.py` | 全A股东结构行为因子面板 → 并入 all_a_2018_2026 数据集。 |
| `builders/build_alla_ic_cache.py` | 全量重建日频 IC 缓存（``ic_h{1,5,10,20}``，支持原始面板与训练同源 ``fundind`` 面板）。 |
| `builders/build_alla_inst_hold_factors.py` | 全A主力机构持仓、北向/长线十大股东拆解与股票回购预案因子面板（inst_hold 族）→ 并入 all_a_2018_2026。 |
| `builders/build_alla_intraday_factors.py` | 全A 5 分钟高频微结构因子面板（intraday 族，22 个）→ 并入 all_a_2018_2026。 |
| `builders/build_alla_jor_factors.py` | 业绩公告跳空因子族（jor）——招商《成长投资全解析》6.3 节口径。 |
| `builders/build_alla_lhb_seat_factors.py` | 全A龙虎榜席位拆解因子面板（lhb_seat 族）→ 并入 all_a_2018_2026。 |
| `builders/build_alla_margin_factors.py` | 全A两融资金流因子面板（margin 族）→ 并入 all_a_2018_2026 数据集。 |
| `builders/build_alla_minute_factors.py` | 全A 5分钟高频因子族统一构建器（im_stat 94 + im_micro 22 + fd_minute 28 = 144 个）。 |
| `builders/build_alla_moneyflow_factors.py` | 全A机构资金流因子面板（moneyflow 族）→ 并入 all_a_2018_2026 数据集。 |
| `builders/build_alla_p5_factors.py` | P5 补缺基本面因子族（B5）→ 并入 all_a_2018_2026 数据集。 |
| `builders/build_alla_pledge_factors.py` | B+ 基本面族因子面板 → 并入 all_a_2018_2026 数据集。 |
| `builders/build_alla_status_factors.py` | 停牌 / ST状态因子 → 并入 all_a_2018_2026 数据集。 |
| `builders/build_alla_style_factors.py` | 基本面风格因子族（C·Style）→ 并入 all_a_2018_2026 数据集。 |
| `builders/build_alla_sue_pledge_factors.py` | SUE 标准化意外盈余 + 质押深度因子 → 并入 all_a_2018_2026 数据集。 |
| `builders/common.py` | 全A builder 共用件（2026-09-11 自 11 个 build_alla_* builder 收敛）。 |
| `builders/registry.py` | 全A因子族声明式注册表（生产推理与构建器的唯一边界）。 |

## common

| 脚本 | 说明 |
|---|---|
| `common/cli_common.py` | 脚本层公共 CLI 骨架 |
| `common/task_scheduler.py` | Windows 计划任务注册收口 + 调度体检（单一真源）。 |

## data_tools

| 脚本 | 说明 |
|---|---|
| `data_tools/gen_scripts_index.py` | 生成 ``scripts/README.md`` 入口索引（2026-10-19 审计 ③）。 |
| `data_tools/new_experiment.py` | 新建实验目录：一条命令完成「建目录 + 复制模板 + 登记判定」。 |
| `data_tools/recycle.py` | 走 Windows 回收站删除（**不永久删除**），供维护类脚本复用。 |

## evaluation

| 脚本 | 说明 |
|---|---|
| `evaluation/focus_holding_probe.py` | 持仓数与持仓权重探针 —— `yqcore-focus` 能压到几只、权重该不该动。 |
| `evaluation/fundamental_blend.py` | E3 基本面慢信号 ⊕ 快信号双层融合 CLI（信达式分域建模 + 预测层 λ 加权）。 |
| `evaluation/horizon_mix.py` | E1'' horizon 混合消融 CLI：把慢 horizon OOS 预测混入 ens_h1h5 的对照实验。 |
| `evaluation/signal_ensemble.py` | 定版信号构造与 buffer 臂对照 CLI。 |

## factors

| 脚本 | 说明 |
|---|---|
| `factors/backfill_library_metrics.py` | 因子库指标批量回填：canonical 分层回测 + 显著性 + 路径/公式/族标签（维护工具）。 |
| `factors/backfill_metadata.py` | registry 元数据回填：``formula`` 与 ``family``（只补空缺，不动任何统计列）。 |
| `factors/build_fd_factors.py` | 飞书《因子字典》候选因子 → 因子库体检入库 |
| `factors/build_intraday_stat_factors.py` | 分钟统计特征 → 因子库体检入库（降维路线第一层） |
| `factors/build_minute_panel.py` | 分钟面板构建入口 |
| `factors/dup_audit.py` | 全库冗余审计：一次性算清 965 个因子的两两截面相关，并把结论写回 registry。 |
| `factors/extend_factor_library.py` | 因子库数据延长 —— 面板刷新到数据源最新交易日 |
| `factors/factor_board_data.py` | 因子看板数据层：为因子库里每个因子算「分位组合净值 + IC 序列 + 行业 IC」。 |
| `factors/factor_library.py` | 因子库 CLI |
| `factors/formula_extract.py` | 因子可读公式提取 CLI（库层实现在 ``research.factor_lib.formula_extract``）。 |
| `factors/fuse_ic.py` | ic_h 融合入口：把指定因子（缺省=库内全部）的 IC 列补进 ic_h{1,5,10,20}。 |
| `factors/library_dedup_apply.py` | 库内去重的**执行层**：把决策表的 ``safe_drop`` 从 registry 退登记。 |
| `factors/library_dedup_plan.py` | 因子库去重决策表：把「相关 → 质量 → 生产依赖」三条判据并成一张可拍板的清单。 |
| `factors/mine_factors.py` | 因子挖掘 CLI（候选枚举） |
| `factors/mining_io.py` | 因子挖掘脚本的共享 IO：面板装载 / 因子库集成 / 结果落盘 / 实验登记。 |
| `factors/panel_leak_audit.py` | 全库面板前视体检（只读）：把「哪几块面板还在用未来数据」从猜测变成清单。 |
| `factors/prune_registry_backups.py` | registry 备份轮转：只保留「有用的快照」，其余走回收站。 |
| `factors/run_factor_pipeline.py` | 因子流水线编排：实现 → 评估 → 看板数据 → 看板页面（2026-11-19）。 |

## ingest

| 脚本 | 说明 |
|---|---|
| `ingest/fetch_minute_all.py` | 全 A 分钟数据拉取（5 分钟 / 1 分钟） |
| `ingest/fetch_status_batched.py` | 历史涨跌停/停牌/ST 状态表：独立进程拉取（按月分块、断点续拉） |
| `ingest/update_data.py` | 每日数据更新脚本 |
| `ingest/update_etf.py` | ETF 数据更新脚本 |
| `ingest/update_kzz.py` | 全历史可转债（含已强赎/到期/退市违约债，零幸存者偏差）PIT 数据拉取与本地 Parquet 缓存。 |
| `ingest/update_sdk_events.py` | 无生产者 SDK 批量事件表的每日增量（两融/龙虎榜/大宗/质押/预告/快报/限售解禁）。 |

## live

| 脚本 | 说明 |
|---|---|
| `live/etf_live.py` | ETF 多资产轮动 · 持久化模拟盘账本（共享 ``backtest.paper_ledger.PaperLedger``）。 |
| `live/inc_pure_live.py` | `inc_pure` 实盘出单器：董监高主动增持 → T+1 开盘集合竞价买入，持 20 个交易日 |
| `live/paper_run.py` | 纸面模拟交易账户 —— 共享回测执行规则的「持久化增量账本」（Append-Only）。 |
| `live/yqcore.py` | yqcore-focus-k8 生产入口：出榜 / 看持仓，两个独立子命令 |

## pipelines

| 脚本 | 说明 |
|---|---|
| `pipelines/alla_daily_rank.py` | 全A滚动模型每日选股排名 —— 生产出榜编排 CLI（精简薄入口）。 |
| `pipelines/alla_excess_attribution.py` | yqcore 三档超额收益归因：α/β 分解 + Brinson 行业归因（输出 JSON 供 web/ 展示）。 |
| `pipelines/base_prep.py` | 基础面板重建（生产步骤）：复权价 / 市值 / 风格协变量 / 可交易掩码 / 基准。 |
| `pipelines/daily_close.py` | 统一盘后日更流水线（替代原 7 个傍晚碎片计划任务，单一入口串行编排）。 |
| `pipelines/data_contract.py` | 数据湖与因子库契约体检 CLI（``daily_close`` 与 ``rebuild_panel_library`` 门禁）。 |
| `pipelines/fetch_altdata_daily.py` | 另类数据每日抓取/存档入口（P0 Step 1a + Step 3） |
| `pipelines/predict_daily.py` | 日频增量模型预测步骤：续算 ``p2_online`` 8 份模型预测面板（GBDT + Ridge × h1/5/10/20）。 |
| `pipelines/rebuild_panel_library.py` | 因子库面板月度重建（守卫式入口，计划任务用）。 |
| `pipelines/refresh_style_returns.py` | Barra 风格收益周/月频守卫刷新（供 ``topping-guard`` 过热降仓使用）。 |
| `pipelines/rolling_grid_alla.py` | 全A多年度滚动训练实验：horizon × 调仓频率 × 模型/超参 × 年份（2018~now）。 |
| `pipelines/signal_daily.py` | 每日信号步骤：把**当日（及缺失交易日）**生产信号截面写进落盘面板（``p2_focus_a15`` / ``p2_g80r20``）。 |

## portfolio

| 脚本 | 说明 |
|---|---|
| `portfolio/breadth_mech_audit.py` | breadth rev5 机制证伪审计（A/B/C/D/E 阶段）。 |
| `portfolio/cash_park_audit.py` | `topping-guard` 降仓闲置资金停泊全维度审计（2026-12-13）。 |
| `portfolio/etf_champ_signals.py` | ETF 轮动生产信号板（monthly / balanced） |
| `portfolio/etf_monthly_audit.py` | etf_monthly（多资产月频轮动）深度审计脚本： |
| `portfolio/inc_pure_ledger_audit.py` | inc_pure（董监高主动增持）深度审计脚本： |
| `portfolio/kzz_rotation_probe.py` | 可转债全历史无幸存者偏差 PIT 轮动与双低策略审计（2018-01 ~ 2026-12）。 |
| `portfolio/multi_strategy_alloc_audit.py` | 多策略账户层资金配比审计（2026-12-14）： |
| `portfolio/style_attribution.py` | yqcore 三档 Barra 风格归因（TODO P1 ⑬，2026-11-25 建）。 |
| `portfolio/style_exposure_check.py` | 定版持仓的 Barra 风格暴露体检（2026-11-25 建）。 |

## reporting

| 脚本 | 说明 |
|---|---|
| `reporting/export_site_data.py` | 统一前端控制台的数据导出器（只吐 JSON，不含任何 HTML/CSS/JS）。 |
| `reporting/monitor_factor_health.py` | 定版因子库健康度巡检 CLI（输出 JSON 供统一前端 web/ 展示）。 |
| `reporting/monitor_production_ic.py` | 生产口径每日 IC / 风格暴露监控 CLI（全A · 定版 dingban · 2026-10-17 起）。 |
| `reporting/serve.py` | YuriQuant 统一前端控制台本地预览服务（零常驻后端、按需即开即关）。 |
| `reporting/yqcore_report.py` | `yqcore` 族（YQ 核心）产品线报数脚本 —— 三档的统一口径对照 + 净值曲线。 |
