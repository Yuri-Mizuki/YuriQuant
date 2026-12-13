# YuriQuant

**单机可跑的 A 股全市场量化研究与盘后自动化系统**（覆盖研究到纸面模拟，不接实盘下单）。

从原始行情到每日可执行榜单，打通「数据采集 → 因子挖掘 → 模型训练 → 组合优化 → 回测验证 → 盘后监控与交付」全链路。研究代码与盘后生产共用同一套数据层、因子层与回测引擎。

## 核心特点

- **严格防未来函数**：股票池使用指数成分历史快照，财报与行业/市值按公告日展开，显式建模停牌、涨跌停与 ST 掩码，默认 T+1 开盘成交。
- **全链路反过拟合**：内置 CSCV PBO、Deflated Sharpe Ratio 与 `train / valid / test` 三段式配置冻结。
- **多范式因子与模型**：1,205 个登记因子（覆盖 5,565 只股票含退市回补），支持穷举、遗传规划、GFlowNet、AlphaPool RL、LLM-MCTS 五种挖掘引擎；模型侧提供 Ridge / LightGBM / TabICL 滚动时序建模。
- **研究与盘后同源**：回测中的策略可直接接入每日盘后出榜、纸面模拟账户与 Web 研究控制台。

## 系统链路

```mermaid
flowchart LR
    A["数据源<br/>SDK / CSV / Mock"] --> B["data/<br/>PIT 面板与可交易掩码"]
    B --> C["factor/<br/>因子库与挖掘引擎"]
    C --> D["model/<br/>Ridge / LightGBM / TabICL"]
    D --> E["strategy/<br/>组合构建与信号"]
    E --> F["backtest/ & evaluation/<br/>回测与统一评估"]
    F --> G["monitoring/ & reporting/<br/>每日出榜、IC 台账与数据导出"]
    G --> H["web/<br/>React 研究控制台"]
```

## 快速开始

### 安装与无数据源验证

```bash
git clone https://github.com/Yuri-Mizuki/YuriQuant.git
cd YuriQuant
uv sync --extra dev

# 运行单元测试（无需商业数据凭证）
pytest -q
```

无商业数据源时，可将 `config/settings.yaml` 中的 `datasource.type` 切换为 `csv`，或给管线命令附加 `--mock`，基于合成数据跑通全流程。

### 常用命令（接入真实数据后）

```bash
python -m scripts.ingest.update_data                 # 增量更新本地 Parquet 缓存
python -m scripts.pipelines.rolling_grid_alla        # 全 A 多年度滚动回测
python -m scripts.live.yqcore rank --preset dingban  # 每日盘后出榜
python -m scripts.reporting.export_site_data         # 导出 Web 控制台 JSON
python -m scripts.reporting.serve --refresh --open   # 本地预览研究控制台
```

> 默认主数据源为商业分发 SDK AmazingData（需自行获取授权）。数据层支持替换为自有 CSV 或其他行情接口，上层算法与管线无需改动。

## 系统能力

| 层级 | 核心能力 |
| :--- | :--- |
| **数据层** | 商业 SDK / CSV / Mock 三态切换；Parquet 增量缓存；分钟行情与分钟频特征；另类数据与股指期货基差 |
| **因子层** | 1,205 个登记因子；算子注册表与 Alpha101/158/191/360；五种挖掘引擎与多种合成方法 |
| **模型层** | Ridge / LightGBM / TabICL 滚动时序交叉验证；多 Horizon 标签；`embargo = horizon` 防泄漏 |
| **组合与风控** | 等权缓冲带组合与过热降仓（topping-guard）；整手约束与冲击成本；AUM 容量表；Newey-West α/β、Brinson、CVaR 风险归因 |
| **盘后交付** | 每日增量更新、重训与出榜；IC 台账；React 研究控制台；纸面模拟账户与调度告警 |

## 内置策略表现

### A 股选股（`yqcore`）

回测区间 2019-01 至 2026-11，T+1 开盘成交，往返 27bp 成本：

| 档位 | 形态 | 年化收益 | Sharpe | 最大回撤 |
| :--- | :--- | :---: | :---: | :---: |
| 广度档 `breadth` | 全因子正交 + 缓冲带（8/40）+ 周频调仓 + 十年国债停泊，约 340 只 | 22.37% | 1.15 | 21.0% |
| 集中档 `focus-k15` | 多模型融合信号 + TopK15 + 缓冲带 + 十年国债停泊 | 30.20% | 1.29 | 27.8% |
| 小资金档 `focus-k8` | 同上 + 行业分散 + 整手约束（10 万）+ 十年国债停泊 | 26.06% | 1.10 | 31.1% |

> `focus-k8` 为 10 万元整手口径，其余为 100 万元口径；三档按资金容量与回撤承受度取舍。

### 跨资产 ETF 轮动

50 只跨资产 ETF 池（宽基 / 行业 / 主题 / 债券 / 商品 / 跨境，上市满 3 年），纯月频 Top3（同主题上限 1）、逆波动加权、12% 目标波动与十年国债/黄金趋势防御腿。2020-01 至 2026-12 五调仓相位真实账本均值：**年化 13.93%、Sharpe 1.19、最大回撤 15.03%**。

## 项目结构

仓库采用单向依赖分层：`scripts/` 为入口层，核心逻辑在库层。

```text
YuriQuant/
├── data/          # 数据源抽象、增量缓存、PIT 面板与另类数据
├── factor/        # 因子库、算子注册表与挖掘引擎
├── model/         # 特征、标签、预测器与模型注册表
├── strategy/      # 策略定义、信号转权重与策略目录
├── backtest/      # 向量化回测、交易成本与绩效指标
├── evaluation/    # 统一评估口径与定版信号组合
├── research/      # IC/分层分析、风格归因与报告渲染
├── stats/         # 稳健统计、PBO / DSR 与 HRP
├── monitoring/    # 生产 IC 台账、告警与纸面账本
├── sideline/      # 探索性引擎：GFlowNet / RL / MCTS / GP / 文本挖掘
├── scripts/       # 可执行入口（数据、生产链、看板、调度）
├── config/        # 环境配置、基线登记表与调度配置
├── web/           # React + Vite + ECharts 研究控制台
├── tests/         # 单元测试
└── reports/       # 本地实验产物（不纳入版本库）
```

## 文档导航

- [scripts/README.md](scripts/README.md) — 可执行入口的用途与参数

## 免责声明

本项目仅供量化研究与方法论学习，不构成任何投资建议。历史回测收益不代表未来表现。
