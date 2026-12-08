# YuriQuant

**A 股全市场量化研究与生产系统。**

覆盖数据采集、因子研究、模型训练、组合构建、回测归因、生产监控、定时调度与 Web 控制台交付的完整链路，单机可跑通全流程。

核心原则：**回测不使用未来信息、研究结论可样本外复现、研究代码与生产代码共享同一套数据层、因子层与回测引擎**。

---

## 一、核心策略与控制台

### 1.1 `yqcore` 全 A 多因子策略

同一信号族（`f50` 特征预算 + 四周期 GBDT 融合）的三档配置，叠加周频过热降仓 overlay（`topping-guard`），差异在持仓集中度与执行层；口径真源见 [config/baselines.yaml](config/baselines.yaml)（27bp 时变成本、T+1 开盘成交）。

| 档位 | 形态与口径 | 年化 | Sharpe | 最大回撤 |
| --- | --- | ---: | ---: | ---: |
| **宽基档** `yqcore-breadth` | 正交面板 + 月频 Top10% 等权缓冲带（uniform，1e6 无整手，截至 2026-11-20） | **18.96%** | 0.918 | 23.0% |
| **集中档** `yqcore-focus-k15` | `gbdt_mid13_f50` + TopK15 缓冲带（uniform，1e6 无整手） | **25.35%** | 1.021 | — |
| **小资金档** `yqcore-focus-k8` | 同上 + 每申万一级行业 ≤1 只（native，10 万本金整手） | **32.05%** | 1.243 | — |

> 说明：Barra 五风格归因已证三档超额主体来自「低流动性 + 微盘凸性」风格租金，对外按风格产品定性；`breadth`/`k15` 与 `k8` 资金整手口径不同，不可直接相减。无 overlay 对照留存于 `config/baselines.yaml::metrics.base_no_overlay`。

### 1.2 ETF 多资产轮动

跨资产 ETF 池 50 只（宽基 / 行业 / 主题 / 债券 / 商品 / 跨境），T+1 开盘成交，对外引用 5 相位均值：

| 方案 | 形态 | 年化 | Sharpe | 最大回撤 |
| --- | --- | ---: | ---: | ---: |
| **monthly**（默认） | 月频 Top3 + 同主题上限 1 + 逆波动（σ 下限 10%）+ 12% 波动目标 + 黄金趋势债金防御腿 | **12.79%** | 1.12 | 14.20% |
| **balanced**（备选） | 周频 Top5 + ERC 等风险贡献 | **13.33%** | 0.64 | 29.89% |

> `core` 集中档已退役（相位极差 14.06pp、Calmar 0.36）；参数真源在 [research/etf_contest_spec.py](research/etf_contest_spec.py)。

### 1.3 事件驱动策略 `inc_pure`

董监高主动增持事件（T+1 开盘集合竞价买入，持有 20 交易日）：毛年化超额 `+14.53%`、扣费净超额 `+11.95%`（t = 3.23），实现见 [strategy/event_driven.py](strategy/event_driven.py) 与 [scripts/live/inc_pure_live.py](scripts/live/inc_pure_live.py)。

### 1.4 统一 Web 控制台（`web/`）

采用 **React 19 + Vite 6 + ECharts 5** 静态单页应用，与 Python 后端彻底解耦——仅通过 [scripts/reporting/export_site_data.py](scripts/reporting/export_site_data.py) 导出的纯 JSON（`reports/site/data/*.json`）通信，由 [scripts/reporting/serve.py](scripts/reporting/serve.py) 本地按需预览：

- **策略总览 & 回测详情**：策略目录卡片（真源 `strategy/catalog.py`）、净值/回撤交互曲线与分年收益表
- **模拟持仓 & 本期出榜**：K8 / ETF / `inc_pure` 纸面账户台账与申万行业热度分布
- **因子看板**：全库 **1,114 个因子** 多期限指标检索、家族筛选与侧滑抽屉交互曲线
- **监控运维**：生产模型实盘滚动 RankIC / 五风格中性化 IC / 信号-市值漂移走势、因子库 IC 漂移体检（`critical`/`warning`/`normal`）及调度登记表

---

## 二、系统能力

- **数据层（`data/`）**：可插拔数据源（商业 SDK / CSV / Mock）；本地 Parquet 增量缓存；PIT 财报与行业面板；方向性可交易掩码（停牌/涨跌停/ST）与信号日可交易性守卫；`np.memmap` 稠密分钟面板；巨潮/财联社/akshare 另类数据与中金所股指期货通道。
- **因子层（`factor/` & `research/factor_lib/`）**：**1,114 个登记因子**（`float32 + snappy` 存储），覆盖 Alpha101/158/191/360、通达信指标、因子字典与论文复现；内置穷举挖掘（`factor.mining`），其余四套（遗传规划 / GFlowNet / AlphaPool RL / LLM-MCTS）在支线区；向量化去极值与行业/市值中性化；完整冗余去重与公式 AST 反解析。
- **模型与评估层（`model/` & `evaluation/`）**：Ridge / LightGBM / TabICL / Causilo 滚动截面预测与 embargo 防泄漏标签；`evaluation/caliber.py` 为全仓唯一回测评估口径真源。
- **策略、优化与回测（`strategy/`、`backtest/`、`stats/`）**：向量化回测引擎（T+1 开盘、时变成本、整手约束与冲击成本）；权重生产走 `strategy.constraints`（零协方差），QP / HRP / BL 已书面关闭，复现件归入支线区；CSCV PBO、DSR 与 Newey-West 稳健统计检验。
- **生产调度与监控（`scripts/pipelines/daily_close.py` & `monitoring/`）**：Windows 计划任务收口为 **2 个任务**（06:00 月度守卫重建 `YuriQuant RebuildPanels`、18:00 统一盘后 18 步串行链 `YuriQuant DailyClose`，含 `status_table` 串行拉取与 `timing_panel` 择时面板刷新，内置 14 天日志轮转）；精简 `monitoring/` 计算实盘 IC/风格漂移与因子库健康度并直接落 JSON 供前端展示。

---

## 三、架构

```
config/        参数真源 —— settings.yaml / baselines.yaml / schedule.yaml / factor_pool.yaml
data/          数据层 —— 数据源抽象、增量缓存、原子 IO、PIT、可交易掩码、分钟面板、另类/文本
factor/        因子层 —— 算子库、公开因子集、预处理/合成、穷举挖掘
model/         模型层 —— 标签构建、超参真源、截面预测器、指数/日历状态特征
strategy/      策略层 —— 策略基类、目录/注册表、横截面/ETF/事件驱动策略、纯权重 overlay
sideline/      支线研究区 —— GP / GFlowNet / LLM-MCTS / AlphaPool RL 挖掘（含各自 CLI）、QP/HRP/BL
               求解器、多期执行、RL 组合环境（**不参与生产链**，可整体删除）
backtest/      回测层 —— 调仓日历、向量化引擎、成本模型、绩效指标
stats/         统计层 —— IC 统计、秩平均、HRP、PBO / DSR、稳健推断、显著性检验
evaluation/    评估口径层 —— 唯一评估真源 caliber、定版信号融合、基本面慢信号、horizon 混合
research/      研究底座层 —— 因子库 facade + factor_lib/（schema/stats/dup/analytics/formula_extract）、
               全A底座 alla_common、ETF 规格与引擎、Barra 归因、过热降仓 topping_overlay
monitoring/    监控层 —— 生产实盘 IC/风格暴露（production_ic）、因子库 IC 漂移体检（metrics/alerts/runner）
scripts/       入口层 —— 脚本模块（CLI + 共享件；ingest / builders / pipelines / factors / live /
               portfolio / evaluation / reporting / common / data_tools / textmining / timing）
web/           前端控制台 —— React 19 + Vite 6 + ECharts 5 静态应用（只读 reports/site/data/*.json）
tests/         测试层 —— 91 个单测文件，按 9 个域分目录（guards/ 集中仓库纪律守卫）
reports/       本地产物与证据库（不进 git，已分区整理；历史收口实验归档于 reports/archive/）
logs/          定时任务运行日志（不进 git，超过 14 天自动轮转清理）
```

> 分层守卫由 [tests/guards/test_structure.py](tests/guards/test_structure.py) 静态强制：库层禁止反向 import `scripts/`；`scripts/{reporting,live,builders}` 禁止反向 import `pipelines`/`portfolio` CLI；跨模块禁止引用私有名。

---

## 四、快速开始

```bash
git clone https://github.com/Yuri-Mizuki/YuriQuant.git
cd YuriQuant
pip install -e ".[dev]"

# 运行测试（无需数据凭证；支持按域运行如 tests/strategy/）
pytest -o addopts="" -q
```

**无商业数据源也可全链验证**：将 `config/settings.yaml` 中 `datasource.type` 改为 `csv`，或给管线传入 `--mock`。

接入真实数据后的常用生产与控制台命令：

```bash
# 1. 查看盘后统一流水线计划 / 手动执行全部 18 步
python -m scripts.pipelines.daily_close --dry-run
python -m scripts.pipelines.daily_close --log-file logs/daily_close_task_{date}.log

# 2. 导出控制台纯 JSON 并启动本地 Web 预览（http://127.0.0.1:8765）
python -m scripts.reporting.export_site_data
python -m scripts.reporting.serve --port 8765

# 3. 定时任务体检与单策略口径回测
python -m scripts.common.task_scheduler doctor
python -m evaluation.caliber --signal <key>

# 4. 仅在修改前端 UI 代码时重编译 web/
cd web && npm install && npm run build
```

> **数据源说明**：主数据源 AmazingData 为商业分发 SDK（需自行获取授权），数据层抽象允许任何合规数据源或本地 CSV 无缝接入同一条管线。

---

## 五、文档导航

| 文件 | 内容 |
| --- | --- |
| [AGENTS.md](AGENTS.md) | 仓库 AI 协作与工程纪律 |
| [TODO.md](TODO.md) | 当前活跃待办与已否清单 |
| [scripts/README.md](scripts/README.md) | 全部活跃入口脚本索引（自动生成） |
| [reports/README.md](reports/README.md) | 本地产物目录地图与实验结论速查 |

---

## 六、免责声明

本项目仅供量化研究与方法论学习，不构成任何投资建议。历史回测收益不代表未来表现。
