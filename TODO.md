# YuriQuant 待办

> 只写「做什么 + 结论 + 证据路径」。2026-11-25 前的完整流水已并入 `TODO_ARCHIVE.md` 册Ⅳ。

## 当前状态

- 全A 定版 `yqcore-breadth` 生产读数（含周频 `topping-guard`，1e6 无整手、窗口 …2026-11-20）：
  **18.96% / Sharpe 0.918 / MDD 23.0%**；产品线口径（2e6 + 整手、截 2026-09-07）20.23% / 1.098。
  集中档 k15 **25.35% / 1.021**（生产，1e6 无整手）、产品线 24.82% / 1.011；k8 **32.05% / 1.243**
  （生产 = 产品线，1e5 + 整手）。三档均含周频 overlay ⇒ 2026-11-26 起登记读数即为生产读数，
  无 overlay 对照留在 `baselines.yaml` 各档 `metrics.base_no_overlay`。
  ⚠️ 口径仍不齐：breadth/k15 的生产数是 uniform（1e6 无整手），k8 是 native（1e5 + 整手）⇒
  不可相减。`reports/yqcore/report_native.json` 已按 overlay 重跑（`--overlay topping-guard`），
  策略站点四页与登记表同步到该读数。
- ETF 两档：`monthly` 默认（**2026-11-28 起持仓 Top5→Top3**）、`balanced` 备选，`core` 已退役；
  对外一律引 5 相位均值。Top3 采纳证据 `reports/etf_pool/README.md`（12.12% / SR 1.04，5 相位
  T+1）；champ 信号板已生产化（monthly Top3 + 同主题上限 + 黄金趋势过滤，`reports/etf_champ/`）。
  ⚠️ 口径真源 `reports/etf_contest5/README.md` 本机无——reports/ 不进 git，行业轮动线证据目录
  同为他机产物。
- `inc_pure`（董监高增持，H=20）：毛超额 +14.53%、扣费 +11.95%、t 3.23；必须开盘集合竞价成交
  （操作手册见 `TODO_ARCHIVE.md` ⑨·补·12，出单器 `scripts/live/inc_pure_live.py`）。
- 估值定仓位规则已交付，只作个人纪律件，参数冻结、不入生产。
- 研报 DL / 行业选因子 / 纯择时三线均已判负或收线；`sue_low` 亦已于 2026-11-29 按 ③ 判据
  判负（前视修复后反转为负），只剩 79 个 H=1 单因子候选待验。

## P0

- **② 行业合法基线（**已完成 2026-11-29**）**：`baselines.yaml` 新增 `ind-eqw-hold`
  （等权买入持有 −0.13% / MDD 34.8%）与 `ind-mom12_1`（+1.40%，超额 +0.98pp 仅前半段为正），
  面板与指纹落 `reports/industry_rotation/{panels/,baselines.json}`，`test_caliber` schema
  24 过。行业数据 `sw_industry_daily` 补到 11-27（修 akshare 1.20.45 改名
  `index_first_info_sw`；该生产者仍不在调度表，需手工月更）。
- **③ `sue_low` 按 ② 判据判负（**2026-11-29，三连不再需要**）**：前视修复后的当前数据态，
  sue_low 超额 **−0.35pp**（2018 窗，前后半 −4.7%/+4.2% 反号）/ **−1.53pp**（2014 窗），
  两窗口均未过等权基线、更无 ≥+2pp ⇒ 预注册判据触发，**降级不立项**。
  🚨 +7.8~10.8pp 旧读数属前视污染面板（⑨·补·5 修复重建 `sue_q` 后反转）——行业线唯一
  幸存信号已死，行业选因子线整体收口。
  → `reports/industry_rotation/{README.md,metrics.csv,baselines.json}`
- **⑨·补·5 前视修复残余（**2026-11-29 大幅缩水**）**：
  - ✅ 已解除：面板库 2026-11-25 已手工全量重建到 **11-20**（alpha 798/798 到齐），
    原「737/970、alpha 剩 120」进度账作废，`stale_all.txt` 不再需要；rebuild_panels 链
    11-29 晨 `args.index_features` 改名残留已修（含 pred 指纹 payload 两 key 还原）；
    P0-F 三任务 doctor 实证装齐（`altdata_daily` 7/7 表 @11-27；`sdk_events_daily`
    待今日 17:45 首跑）。
  - ⏳ 剩余：20 个 `cf_*`/`fe_*` 面板 neu(11-20)<raw(11-27) ⇒ **明晨 06:00 全链自动修复**，
    验证点 = `logs/rebuild_panels_task_20261130.log` 无 ERROR 且覆盖体检三值一致；
    P0-B 行业主表已重跑（今日，即 ③ 判负证据）；57 因子 / 全库扫描随 ③ 判负失去动机，
    不再单独立项。920 臂 pred 刷新降为 P1 残余（归档老四步链已过时，现行 =
    ① 确认全链重建跑通 → ② `rolling_grid_alla --preproc ortho_fundind --out-tag
    ortho920fundind --stage predict --models gbdt --horizons 1,5,10,20 --years 2026`
    （**必须带 --years 2026**，指纹不含数据末端日期否则静默跳过）→ ③
    `signal_ensemble --pred-dir reports/alla_rolling_ortho920fundind --variant defv
    --save-sig <路径> --sig-only` → ④ `caliber --window prod --profile production
    --signal-path <同路径>`）。
  - 链外孤儿：15 个 `e4_*` + 14 个 `llm_*`（停 09-23，无链内生产者）+ 42 个哈希名退役
    面板 ⇒ 挂 ⑫ 处置；y2026 出榜 selection（h1）50 特征不含它们，不阻塞生产。
  证据 `logs/rebuild_panels_task_20261129.log`
- **⑨·补·13 `inc_pure` H=10/H=20 纸面双轨 A/B 40 日（**2026-11-29 启动**）**：
  `inc_pure_live.py --hold N` 已支持（H≠20 自动落 `reports/inc_pure_live_h<N>/` 并对齐
  生产轨本金）；H=10 轨账本已建（6 只、11-30 建仓、卖 12-14，本金 400 万）。
  ⚠️ A/B 有效前提 = **每日与 H=20 轨同步跑** `signal --asof <T> --hold 10 --commit`。
  判据不变：实测单边 <30bp 切 H=10（净额高 5.67pp），>48bp 维持 H=20。
  → `TODO_ARCHIVE.md` ⑨·补·13
- **`keep_system_awake` 本机无效（P0 运维）**：应用层 API 压不住待机；唯一真解是系统层
  `PlatformAoAcOverride=0`（需管理员 + 重启）。

## P1

- **⑬ yqcore 三档 Barra 风格归因（**已完成 2026-11-25**）**：判据「控住风格后 α>0 且 t>2」
  **三档全部 FAIL** ⇒ 一律降级为「风格产品」，对外不再叫 alpha。
  - 91 月（2019-02~2026-08）、月度 HAC(3)、rf=0：breadth 仅市场 α **+9.25%/年（t 4.69）**
    → 控 5 风格 **−1.21%（−0.61）**；k15 **+12.57%（2.65）→ +4.46%（0.69）**；
    k8 **+19.30%（3.29）→ +14.97%（1.87）**（仍 >0 但 t<2，不显著）。
  - 载荷：超额主要是**低流动性/低换手**一条风格的租金（carry +9.1 / +6.2 / +4.6pp/年），
    价值与低波各 0.2~0.9pp、反向动量倒贴 1.4~2.4pp；集中档再加**微盘凸性 nl_size**
    +4.9pp/年（β t 5.6 / 4.7）⇒ 集中档本质是「微盘凸性 + 低流动性」两条押注。
  - 口径：**f50 数据态**（breadth = 登记 `dingban_f50`；集中档 = `ab_f50/pred` 四周期 gbdt
    拼 `gbdt_mid13`，指纹 `f951536586ba`，**非**登记 882 口径）。
  - → `reports/breadth_alpha/README.md`（归因结论 + 复现）· `reports/style_exposure/README.md`（暴露快照）
- **⑭ focus 切 f50（2026-11-25 已完成）**：21 相位均值 f50 胜 882 —— k15 **+2.14pp**
  （配对 t 2.34）、k8 **+4.09pp**（t 3.01），均 14/21 相位胜。已改 baselines 两条目
  （`signal_key: gbdt_mid13_f50`、revision 3、指纹 f951536586ba）并 `caliber --check` 双 PASS：
  k15 **25.56% / 0.962**（相位均值 24.87% / 0.920）、k8 **32.47% / 1.173**（native，
  相位均值 26.97% / 0.966）。⚠️ 附带发现：登记 k15 的 30.13% 在今日数据态**复现不出**
  ⇒ 对外报数已过期。→ `reports/focus_signal_compare/README.md`
- **⑮ 追顶风险控制（2026-11-26 完成）**：「过热降仓」有效且便宜 —— 21 相位均值 R2
  （liquidity/nl_size/momentum/beta 任一 12 月收益扩张分位 >90% ⇒ 次月 w=0.8）
  年化 **−0.33pp（k15）/ −0.39pp（k8）**、Sharpe **+0.056 / +0.057（21/21 相位）**、
  MDD **−7.0 / −6.9pp**、2024-01 微盘崩 **+6.2 / +6.1pp**；相对同敞口常数仓仍
  **+1.15 / +1.23pp** ⇒ 降仓里的择时部分真实有效。触发几乎全由 nl_size 驱动（19/29 月）。
  ❌ 断路器（6 月超额破 −8pp）无用：事后确认，任何阈值对反转期零改善、只削恢复期；
  ❌ 暴露上限（nl_size/momentum z > 均值+1σ）全程只触发 1 次，样本不足。
  ⚠️ MDD 改善几乎全来自 2024-01 单次事件；2018Q4 不在 prod 窗口内无法评估。
  → `reports/topping_risk/README.md`
  - **首版落地（2026-11-26，月频；已被下条周频取代）**：参数进
    `config/baselines.yaml::overlays.topping-guard`（唯一真源）；`strategy/overlay.py::WeightScaleOverlay` 在策略层乘倍率（换手/成本/
    整手仍由引擎算）；`caliber --check --baseline-id <档> --overlay topping-guard`
    三档同口径 PASS —— k15 25.56%→**24.85% / 1.003**、k8 32.47%→**31.73% / 1.232**、
    breadth 22.61%→**22.02% / 1.074**（phase 0；预算以 21 相位均值 −0.33~−0.39pp 为准）。
    断路器因依赖已实现收益，无法进 overlay 层。
  - **周频决策（2026-11-26 已落地，生产切换）**：同一规则改为周五收盘判、下周一
    开盘生效（12 月→52 周）。21 相位 R2w：k15 **25.20% / 0.999**（vs R0 25.06%/0.926，
    年化 **+0.14pp**、Sharpe **+0.073**）、k8 **27.23% / 1.044**（+0.09pp / +0.073），
    MDD（36.19%/36.08%）与 2024-01（−29.2%/−28.1%）与月频**完全相同**；2022-01 由
    月频 −0.03pp 修到 **+0.5~1.3pp**。生产口径 phase 0：k15 25.56%→**25.35% / 1.021**、
    k8 32.47%→**32.05% / 1.243**、breadth 22.61%→**22.48% / 1.096**，三条
    `caliber --check --overlay topping-guard` 均 PASS。实现：`overlay_plan()` 生成
    「月频选股日 ∪ 周频倍率变化日」，`WeightScaleOverlay(inner_dates=…)` 在非选股周
    复用持仓只乘倍率。代价：全样本成本 +34bp/年（月频 5489bp→周频 5781bp，k15）。
  - **组合层事件闸门（2026-11-26 测完，不成立）**：k15 phase 0 按 unlock/pledge/
    insider/block_disc 的 10% 分位剔除信号面板，ΔIR 最高 **+0.042**（门槛 0.1），
    且正向方向与回归符号相反、TopK 命中 <1 只 ⇒ 噪声；符号一致方向全部跑输 base。
    ⇒ 不做，信号保持不动。→ `reports/info_gap/basket_filter.csv`
- **⑰ 数据层止血（2026-11-28 完成）**：无生产者的 SDK 六表（两融/龙虎榜/大宗/质押/
  预告/快报）自 08-09 起静默停更两个月（f50 y2026 每清单 4-5 席 alt 因子 + inc_pure
  边角吃陈旧值）——已回补 19 万行；新生产者 `scripts/ingest/update_sdk_events.py`
  登记 17:45（过滤语义逐表实测：交易日/公告日/**报告期**，窗口起点按公告日水位）；
  `rebuild_panels`/`altdata_daily` 迁移后未重装的两条任务已装回；宏观日历停更根因 =
  akshare 1.20.42 更名 `macro_calendar_ws` 未跟（已修，回补 10-08→11-27）；状态表补到
  11-27。doctor 6 项 → 4 项（2 项 = 新任务未运行属预期；余 `yqcore_live` holdings
  停 11-02 待查）。⚠️ 数据补齐 ≠ 进信号：需 rebuild_panels 全链重建 + select/predict
  刷新 pred 才生效。→ `config/schedule.yaml::sdk_events_daily`
- **⑯ 东吴「端到端基本面因子」迁移（2026-11-28 判负）**：快报/预告数值字段级覆盖（fe_，
  FY 水平口径）+ 现金流量表明细（cf_，行内比率）20 因子 force 入模 f50 臂（席位 50→70，
  同窗 2018~2026-11-20）——**残差检验独立信息显著**（对基线臂正交化后 h20 +1.37%、
  t 12.9、7/9 年为正，与报告定性结论一致），但 ΔIC 微负（h10 −0.0024）、组合 M 频超额
  中位 **−1.99pp**、G1/G2 双 FAIL ⇒ 不采纳；fe_ep_fresh/fe_sp_fresh 具自然入池竞争力。
  ⚠️ 附带数据发现：income/cash_flow 缓存 2018 起合并累计行（st=1）大面积缺失
  （年报期 ~300 行/年、2018-2020 仅 ~20% 公司），存量 B 族 TTM 混有母公司/单季行
  —— 回填合并行是后续 TTM 口径重试的前提。⚠️ 基线 pred 指纹在当前代码态不可复算
  （11-25 跑时有临时 MAX_FEATURES 切换逻辑），臂级数字保留标签口径不确定度。
  → `reports/f50-fundfresh-cf/README.md`
- **④ 反转 / 低位类欠拟合（**2026-11-29 判负收口**）**：resforce 特征注入臂（`alpha191_046`
  候选池入选 + `alpha360_LOW7` 强制入模，gbdt h1+h5）vs 同数据态对照臂
  `ortho_ctrl_20261129`（同代码、同窗口 20190101..20260907、生产口径、--end 对齐）：
  top10pct 20.87% vs 20.70%（**Δ+0.17pp / Sharpe +0.006**）、buffer 22.37% vs 22.16%
  （**Δ+0.21pp / +0.007**），换手几乎相同 ⇒ resfac t 7.7/8.1 的残差信息在组合层
  **无经济增量**（噪声级），与 im15「信息有、经济无」同型；「gbdt 单调约束」第二臂
  同一假设、先验同墙，不另启动。
  ⚠️ 顺带：对照臂比登记 `v1w-ortho882-2019`（27bp 复算 buffer 23.89%/1.006）低 **~1.7pp**
  ⇒ 882 登记基线在当前数据态已整体下移（与 ⑭「登记 k15 30.13% 复现不出」同型），
  引用 882 旧数须注明数据态。**882 对照锚已同日退役**（v1w-ortho882* → superseded，
  caliver 默认信号改 `dingban_f50`）；④ 原文指定 882 对照（resfac 证据所在臂），
  A/B 为臂内对照不受影响；如需 f50 口径复核再立项。
  证据 `reports/caliber/{resforce,ortho_ctrl}_prod.json`、
  `logs/{resforce_arm,ortho_ctrl}_20261129.log`
- **⑥ `week30` 四配置（**改判搁置，2026-11-29**）**：该 DL 线判负机制全在执行/成本层
  （周换手 0.664×10bp 成本墙、容量上界 ≤1 亿、周一相位），week30 只换输入窗口不换执行
  假设 ⇒ 先验撞同一堵墙；且 Stage-2 已有「期望收益不覆盖算力」预注册搁置决议（week30
  在搁置清单点名）。如只为补记录：M1 层单年筛（~20 分钟/配置），IC ≥0.054 才升级全量。
  → `reports/report_replica/README.md` §H.1/§三、`TODO_ARCHIVE.md` §研报七维复现线 ①
- **⑫ 库内去重（半收口，2026-11-29 复核）**：冗余索引已 2026-11-25 全库重建——1116 因子、
  168 簇覆盖 651、被吸收冗余 483、[0.95,1.01) 实质同档 453，→ `reports/library_governance/dup_audit.md`
  （旧指针 `dedup_execution.md` 本机无）；12 个 `pap_*` 从未进定版库（registry pap=0，各备份同），
  pap 线 2026-10-13 已封底，按废弃处理、不再补面板。残余二：其后新入库 26 个 ingested 因子
  未评估回填 + 9 行缺 `panel_path`；链外孤儿（15 `e4_*` + 14 `llm_*` 停 09-23、42 哈希名退役）
  待挂链或回收——均不阻塞出榜链。
- **因子库全A指标批量回填（**已完成 2026-11-22，另一台机器**）**：`annual_return_ls_M`
  1110/1136、`significant` 1022、`panel_path` 1101（残余归 ⑫）。
  → `reports/library_governance/backfill_summary.json`
- **无线网卡 `Netwtw14` 7021 掉线（**2026-11-29 已止血**）**：`fetch_altdata_daily` 表级
  重试 3 次（20s/40s 退避）+ 失败表置非零退出码（doctor 结果码可见），逐表增量水位支持
  次日续跑；单表冒烟 PASS。持续掉线仍会缺表，属硬件层，脚本侧已尽力。
  → `scripts/pipelines/fetch_altdata_daily.py`

## P2 / 墙后 / 可选

- **⑦ 纯动量 `mom_240_20`（+6.42% / t(IR) 1.42）是否并入生产**：先按 ② 补动量族基线再判；
  研报选的 `mom_180_20` 我们只有 +3.49%，属事后可见差异，不得当强弱证据。
- **⑧ 资源墙不变**：分钟扩容仍卡全 A 分钟特征 / 华泰3128 / e2e 分钟链；本批 P0 不依赖分钟数据。
- **纯择时研究线（活跃）**：待在有数据的机器按 T+1（含周一修正）重跑改写 `multisrc` /
  `hf_minagg` / `frontier` 三份 README；新信息源只剩情绪面板与期权历史；
  唯一采纳候选 = `rev_shell@000001` 独立腿。⚠️ 三份探针脚本与 `scripts/timing/shell.py`
  已于 2026-11-29 回收（commit e6b1cd9，git 可恢复），重跑前先取回。
- **赛后残余三件**：账户层仓位分配（待拍板）/ 模式 B 双轨影子（先只落 14:50 快照）/
  相位分散（周一三五三子账户）。
- **H 扫描 v2 后续**：全库画像已出（fast 170 / mid 20 / slow 920），79 个过双门槛候选全部
  H*=1，待独立样本外验证。→ `reports/factor_dict_probe/hsweep_best_H.csv`
- **`fd_ent30` 全A 版**：已入库（IC +0.0464 / t 25.6），下一步做组合层增量检验
  （与低波 / 流动性族并集）。
- **华泰 AI3128 全频段**：同一资源墙，墙后复评。
- **生产级执行**：实盘下单对接、实时行情驱动（当前日频盘后信号，滑点未经真实成交验证）。
- **文本挖掘合规化**：同花顺 / 巨潮爬虫依赖，生产化需商业源或明确「研究性补充」定位。
- **在线 dashboard**：报告均为静态 HTML，缺增量刷新 / 定时生成（`reports/yqcore/dashboard.html`、
  `reports/factor_board/`、`reports/strategies/`）。
- **监控链收敛**：`monitor_performance` 复活前提 = 全A 库 evals 补齐 + runner 行情源参数化。
- **`all_a_2018_2026` 纳入正式因子库监控**（目前轻量 registry，非阻塞）。
- **邮件链路 Skills 化（可选）**：`build_daily_email_body` 口径约束固化。
- **RD-Agent `fin_factor_report`**：本机无 WSL2/Docker，转待有环境的机器；key 已就绪。
- 华泰 **AI32/34 AlphaNet**：GP/GFlowNet 之外第三条路径对照。
- 华泰 **AI26 GP 在 CTA**：跨资产泛化验证。
- 华泰 **AI42 GNN 选股**：图结构关系建模。
- 华泰 **AI13 损失函数 / AI27 可解释性 / AI40 Qlib / AI45 cGAN / AI35 WGAN**：辅助参考。
- **研报库残余（2026-11-26 全量对账，116 个 PDF 去重 88 篇）**：零记录的只剩太平洋《DTW 形态相似度
  行业轮动》（260614）与民生《ETF 聚类优选与热点趋势》（250228），只读了摘要、先验低；其余未细读的
  只有上面几行华泰 P2 与约 20 篇 2017–2019 基础篇。
- **AI39 残余**：① 主动权重口径立项（待拍板）；② Barra 应用侧（注意 QP 家族已全关）。
- **C1 模型异质性 / meta-labeling**：条件性，仅当 A/B 增量线出正结果才投入。
- **P6 DoubleEnsemble 式特征×样本重加权**：条件性，基本面贡献仍低才做。
- **optimize P3**：完整多期最优执行、风险预算非等权（册Ⅰ §四）。

## 已否（别再挖）

- ①·附 六条改法：降换手对快信号无效；holdout + BH-FDR 是「IC 先打 0.27 折」的最硬负结果
  （`reports/report_replica/six_fixes/README.md`）。
- ②·附 直接训行业模型：IC 天花板 0.0443，31×85 样本量是硬约束
  （`reports/report_replica/industry_direct/README.md`）。
- ②·附2 中性化审计：放宽不是解，0.033 产生在「集成」这一步；59 个假面板留 P2 清理
  （`reports/report_replica/p0a/README.md` §五）。
- ⑤ 行业→ETF 覆盖率：可投 24/31，7 行业至今无专属产品（`reports/etf_coverage/`）。
- ⑨ 四篇研报 57 因子：只有 `sue_q`（反向）显著，加因子提 IR 关闭
  （`reports/industry_rotation/report_factors.md`）。
- ⑨·附 / 补 / 补·2：唯一三口径都过的是 `sue_q`；解释改为「行业内龙头的盈利惊喜」。
- ⑨·补·3：拿单因子比研报合成值属标准错配；等权合成反而更差。
- ⑨·补·8 事件当滤网：六族全负；⑨·补·14 L3 事件链 / L4 行业密度全负，四层探完不再开第五层。
- ⑨·补·9/10/11/12 `inc_pure`：策略成立、无可调参数、必须开盘集合竞价买；
  是第二条 alpha 来源而非独立风险腿。
- ③ `sue_low`（行业低 SUE 反向）：+7.8~10.8pp 属前视污染面板读数，⑨·补·5 修复重建
  `sue_q` 后两窗口反转为负（−0.35pp / −1.53pp）、前后半反号、未过 `ind-eqw-hold` 基线
  ⇒ 降级不立项，行业选因子线收口（`reports/industry_rotation/{metrics.csv,baselines.json}`）。
- ⑩ RAFT 式样本加权：负增量（`TODO_ARCHIVE.md` 册Ⅱ ⑩）。
- ⑪ EV 分母 / 研发加回：`bp_ev` +3.63pp 有效、研发加回与合成判负
  （`reports/factor_ev_rd/README.md`）。
- λ 维持 0.5、h20-only 不换、h40 不新增腿、池子探针不宜做沪深300 指增。
- 打板 / 涨停线：半路 + 次日接力双判负，触板排队不立项。
- ETF 侧：−15% 降档纪律取消、VWAP 判否、buffer 不采纳、换权重与单只上限判否、模式 B 仅备选。
- 多空：仅作研究/诊断口径（beta 归零），融券容量被政策关掉，不作实盘方案
  （`reports/ls_arm_probe_2026-11-24/`）。
- 方正「高频因子低频化」16 篇：91 行里已实现 6 个，且无公式、Fitness 不可横比
  （`reports/founder_hf_probe_2026-11-24/`）。
- 「高开要跑」：是执行纪律不是策略，主动套利扣费后净 0（`reports/gap_fade_probe_2026-11-24/`）。
- 分钟因子 A/B（im15）：G1 PASS ΔIC +0.0091 / G2 FAIL Δ年化 −2.7pp ⇒「信息有、经济无」，
  im25 与 fddict 已砍。
- 第三实验 fd 臂：`fdnat` 双 FAIL，与 im15 合并 ⇒「字典因子进月频模型」双路径判负闭环。
- 周频方向：三次证伪（半衰期假设不成立、成本墙、h5/h20 = 0.73），瓶颈在数据信息结构。
- AlphaSAGE 编码器、awesome-systematic-trading、中国因子十强、QuantsPlaybook：增量不可分辨或不立项。
- 兴业 0624《机器学习系列十一》（GRU 长短信号 + 市场状态）：不复现。五个组件四个落在已收口线：
  GRU 主干（`reports/p1b_prod_baseline/`）、内生状态（= regime 线，研报自己年化 −1.69/+0.25/−1.45pp，
  回撤只有沪深300 变好）、外部市场信息（= mf 线，册Ⅰ mf 采纳判定）、指数增强（B1 + 池子探针）。
  未覆盖的只有市场输入口径（指数成交量 + 四指数大小盘结构，现为 2 只宽基纯价格），低先验，不立项。
- 纯择时已收口十一探针：申万 / 华福 / 多源合成 / 缝合 / 前沿源 / 量价四臂 / 三腿组合 / 降频 /
  vr / 基差 / ETF 申赎调样，全判负或收线。
