"""因子库 Schema、标签词典与 registry 对齐工具（自 research/factor_library.py 拆分）。"""
from __future__ import annotations

import hashlib
import logging
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd

from data.atomic_io import write_parquet_atomic
from strategy.cross_section import TopKLongOnly, TopKLongShort

log = logging.getLogger("factor_library")


class CanonicalConfig:
    key: str          # 列后缀，如 "ls_M"
    label: str        # 人类可读
    strategy: type    # TopKLongShort / TopKLongOnly
    freq: str         # D / W / M
    k: int = 30

    def __init__(self, key, label, strategy, freq, k=30):
        self.key = key
        self.label = label
        self.strategy = strategy
        self.freq = freq
        self.k = k


CANONICAL_CONFIGS: list = [
    CanonicalConfig("ls_M", "TopK多空·月", TopKLongShort, "M", 30),
    CanonicalConfig("lo_M", "TopK纯多·月", TopKLongOnly, "M", 30),
    CanonicalConfig("ls_W", "TopK多空·周", TopKLongShort, "W", 30),
]

#: 因子库**预计算的多周期截面 IC 面板**（``ic_h{h}.parquet``，date × factor）。
#:
#: builder 每次入库时由 ``scripts.builders.common`` 的 IC 融合步骤写入，
#: **是已落盘的事实**：全A 库 936 因子 × 2511 日，四个 horizon 合计读盘 **0.34 s**。
#:
#: 🔑 **要 IC 先读这里，不要重算**。2026-11-11 踩过：问「因子周频 IC」时从
#: ``panels_neu`` 逐因子重算，花了 37 分钟，而库里有现成的（0.34 s）。
#: 同口径重算的正当理由只有两个：要 t 值/非重叠对照，或要换一份复权价。
#:
#: ⚠️ 与 :meth:`FactorLibrary.evaluate` 现算的 IC **不同源**：库版用
#: ``IC_CODE_STRIDE=3`` 把截面抽稀到 1/3 只股票、且 close_adj 是另一份
#: （复权价最大差 3.5%，``ic_h20`` 逐因子相关 0.983）。引用时必须写明用哪一份。
IC_HORIZONS: tuple[int, ...] = (1, 5, 10, 20)

METRIC_COLS = ["annual_return", "sharpe", "sortino", "max_drawdown", "calmar",
               "win_rate", "avg_turnover", "avg_margin_usage", "borrow_fee_drag_annual"]

#: 因子族（family）受控词表——**唯一真源**（2026-09-12 统一规范）。
#:
#: 历史上库的 family 是两个维度的并集：风格族（动量/反转/波动率/价值/质量/成长）
#: 与来源族（情绪/非线性组合/量价…）混用，且出现过英文缩写漂移
#: （rnd/liq/qual/cfq/lev/pro）。这里把两者并成一个受控词表，值必须落在词表内。
#: 比 family 更细的分类用 ``subfamily`` 列承载（不受控，自由文本）。
FAMILY_WHITELIST: frozenset[str] = frozenset({
    # 风格族
    "动量", "反转", "波动率", "价值", "质量", "成长", "流动性", "拥挤度",
    # 来源/主题族
    "量价", "技术", "日内", "基本面", "事件", "卖方预期", "资金流", "股东", "状态",
    "情绪", "文本", "论文", "模型", "合成", "非线性组合",
    # 兜底
    "其他",
})

#: 信号频率受控词表。
FREQUENCY_WHITELIST: frozenset[str] = frozenset({"日内", "日频", "周频", "月频", "季频"})

#: 成熟度状态枚举（小写）。
#:
#: ``invalid`` = **该因子本身没有可排名的截面信息**（面板全空 / 整列同值 /
#: 时序变量误入截面库 / 可排名率 <5%），不是"还没验证"，而是"验证不了"。
#: 与 ``retired`` 的区别：retired 是曾经可用、现在停用；invalid 是从来没成立过。
#: 二者都不得进入任何选因子/组合链路。
MATURITY_VALUES: frozenset[str] = frozenset(
    {"invalid", "experimental", "oos_verified", "active", "retired"})

#: 成熟度晋升门槛（2026-11-05 落码，**改阈值等于改"什么算可用"，只在这里改**）。
#:
#: 之所以要门槛而不是"看排名"：库里 965 个因子，只要按 sharpe 排序就总能有前 10 名，
#: 而"前 10 名"是相对量、不是合格量。这组阈值是绝对量，任一条不过就是不过。
#:
#: 阈值来历（都对着实测分布定的，不是拍脑袋）：
#:
#: 晋升/成熟度系统已于 2026-11-22 整体退役（零生产消费方 + 口径变动下静默腐烂；
#: 九道门的判据与教训保留在 reports/library_governance/maturity.md。
#: IS/OOS 分段常量（split_frac/recent_days/min_seg_days）迁至 research.factor_criteria.SEGMENT_DEFAULTS。

#: ``source`` 命名规范：``<prefix>:<detail>[:<scope>]``。
#:
#: prefix 取自本集合；detail 建议为因子集名（alpha101/evt/moneyflow…）；
#: scope 为数据集或区间（如 ``all_a_2018_2026``）。**下游用
#: ``source.split(":")[0]`` 做路由**（见 ``scripts/factors/extend_factor_library.py``
#: 的 gp/model/alpha 因子集判定），改 prefix 等于改路由键，不要随手改。
SOURCE_PREFIXES: frozenset[str] = frozenset({
    # 产出方（无法归到具体因子集时的兜底前缀）
    "builders", "textmining", "paper", "mining", "synthesis", "synthesis_library",
    # 库内既有来源前缀
    "model", "gp", "alpha101", "alpha158", "alpha191", "alpha360", "technical",
    "intraday", "fundamental", "events", "moneyflow", "margin", "holder", "status",
    # 因子集名——builder 通道的**首选前缀**，与 hs300 既有口径一致
    # （``alpha101:build_alpha_factors:20220101-20260821``）
    "evt", "event", "sentiment", "constructed", "style", "pledge", "sue_pledge",
    "disc_holder_dyn", "holder_dyn", "significant_synthesis", "p5",
    # 另类数据因子集（2026-10-09 首次入库；insider/macro/news 三族）
    "altf",
    # 构造/搜索产出的两个集（2026-11-07 补登：两者在 registry 里都有 15/14 行，
    # 但集名一直不在册，`source_for` 每次调用都会告警，family 只能留空）
    "e4x", "llmmcts",
    # 原始科目增量族（东吴端到端基本面报告迁移，2026-11-28）
    "fundfresh", "cashflow_detail",
    # 营运资本议价能力族（招商《波特五力》第二章迁移，2026-12-14）
    "bargain",
    # 业绩公告跳空族（招商《成长投资全解析》6.3 节 JOR 迁移，2026-12-15）
    "jor",
    # 成长路径/动能形状族（招商《成长投资全解析》第三、四章迁移，2026-12-15）
    "gpath",
    # P0/P1 增量数据源（2026-12-04）：卖方分析师评级/研报 + 龙虎榜席位 + 主力机构持仓/北向/回购
    "analyst", "lhb_seat", "inst_hold",
})

#: 无法识别产出脚本时 ``source_for`` 的默认 producer 段。
DEFAULT_PRODUCER = "builders"

#: 因子集名（registry ``set`` 列 / builder 的 ``factor_stats_{set}.jsonl`` 名）
#: → 因子族（``family`` 列）默认映射。
#:
#: 用途有二：① 批量入库（builder）自动补 family，免得新因子再落进"有来源无分类"；
#: ② 历史数据回填的**唯一口径**（回填脚本 import 本表，不另立一套）。
#: 未收录的 set 返回空串——宁可留空，也不猜。
SET_TO_FAMILY: dict[str, str] = {
    # 量价公式族
    "alpha101": "量价", "alpha158": "量价", "alpha191": "量价", "alpha360": "量价",
    # 财务基本面（含构造型/风格型）
    "fundamental": "基本面", "constructed": "基本面", "style": "基本面",
    "sue_pledge": "基本面", "p5": "基本面",
    # 原始科目增量族（东吴端到端基本面报告迁移，2026-11-28）：
    # fundfresh = 快报/预告字段级覆盖，cashflow_detail = 现金流量表明细
    "fundfresh": "基本面", "cashflow_detail": "基本面",
    # 营运资本议价能力族（招商《波特五力》第二章迁移，2026-12-14）：
    # bargain = 应收/应付占比与稳定性 + 利润现金含量
    "bargain": "基本面",
    # 业绩公告跳空族（招商《成长投资全解析》6.3 节，2026-12-15）：事件类
    "jor": "事件",
    # 成长路径/动能形状族（招商《成长投资全解析》第三、四章，2026-12-15）
    "gpath": "基本面",
    # 股东（持股/质押/折价；holder_dyn = 增减持/内部人交易等**动态**持股，2026-09-20 另类数据 P0）
    "holder": "股东", "pledge": "股东", "disc_holder_dyn": "股东", "holder_dyn": "股东",
    "inst_hold": "股东",
    # 事件与资金
    "evt": "事件", "event": "事件",
    "moneyflow": "资金流", "margin": "资金流", "lhb_seat": "资金流",
    "analyst": "卖方预期",
    # 其余
    "status": "状态",
    # 构造型：E4 = 基本面分桶 × 量价因子的组内 zscore，本质是**两个父因子的组合**
    # （与 synthesize 同性质）；LLM-MCTS 是**公式搜索**产物（与 gp/gflownet 同性质）。
    # 两个集名 2026-11-07 才补进册，此前 29 行只能留空。
    "e4x": "合成",
    "llmmcts": "非线性组合",
    # 另类数据三族统一归「事件」（增减持公告 / 宏观日历 surprise / 快讯情绪，
    # 2026-10-09 首次入库；此前 merge_outputs 传 family_tag="其他"）
    "altf": "事件",
    "technical": "技术", "intraday": "日内",
    "paper": "论文", "model": "模型", "synthesis": "合成", "textmining": "文本",
    "sentiment": "情绪",
}


#: 因子集 → **来源分组**（7 组，只做筛选取值的快捷全选）。
#:
#: 与 ``SET_TO_FAMILY`` 的分工：family 回答「因子在算什么」（受控词表，量价 /
#: 基本面 / 股东…），group 回答「从哪儿收的」（公开 Alpha 库 / 论文策略…）。
#: 键同时接受 ``source.split(":")[0]`` 的 19 个来源前缀与库内 ``set`` 名——
#: 两者不完全一致（如 ``style`` 归入 set=fundamental），按前缀查能得到原始来源。
#: 因子看板（``scripts/reporting/factor_board.py``）import 本表，不再自维护一份。
SET_TO_GROUP: dict[str, str] = {
    "alpha101": "公开 Alpha 库", "alpha158": "公开 Alpha 库",
    "alpha191": "公开 Alpha 库",
    "alpha360": "原始序列",
    "fundamental": "基本面", "constructed": "基本面", "p5": "基本面",
    "style": "基本面", "sue_pledge": "基本面", "bargain": "基本面",
    "gpath": "基本面",
    "jor": "事件与宏观",
    "holder": "股东治理", "holder_dyn": "股东治理",
    "disc_holder_dyn": "股东治理", "pledge": "股东治理", "inst_hold": "股东治理",
    "event": "事件与宏观", "evt": "事件与宏观", "status": "事件与宏观",
    "altf": "事件与宏观",
    "moneyflow": "资金与两融", "margin": "资金与两融", "lhb_seat": "资金与两融",
    "analyst": "事件与宏观", "intraday": "日内微结构",
    "paper": "论文策略",
}

#: 分组展示顺序（看板侧边栏按此排列）。
GROUP_ORDER: tuple[str, ...] = ("公开 Alpha 库", "原始序列", "基本面", "股东治理",
                                "事件与宏观", "资金与两融", "日内微结构", "论文策略")


def group_for_set(set_name: str) -> str:
    """按因子集名 / 来源前缀取粗分组；未收录返回 ``""``（不猜）。"""
    return SET_TO_GROUP.get((set_name or "").strip(), "")


def family_for_set(set_name: str) -> str:
    """按因子集名推断因子族；未收录返回 ``""``（不猜）。"""
    return SET_TO_FAMILY.get((set_name or "").strip(), "")


def source_for(set_name: str, *, producer: str = DEFAULT_PRODUCER,
               scope: str = "") -> str:
    """生成规范 ``source``：``<因子集名>:<产出脚本>[:<数据集/区间>]``。

    **前缀优先取因子集名，而不是通用 ``builders``**——``source.split(":")[0]``
    在下游是被当路由键用的：

    - ``scripts/factors/extend_factor_library.py`` 用 ``src == "gp"`` /
      ``src == "model"`` 决定要不要重算这批因子；
    - ``scripts/archive/factor_usability_stats.py`` 按前缀做来源分组；
    - ``research/factor_report.py`` 用前缀判定 alpha/gp/model 族。

    全库统一写成 ``builders:*`` 会让这些消费者塌缩成单一来源桶（gp/model
    路由直接失效）。因子集名不在 :data:`SOURCE_PREFIXES` 时由调用方告警。

    Args:
        set_name: 因子集名（registry ``set`` 列值）。
        producer: 产出脚本名（如 ``build_alla_alpha_panels``）。
        scope: 数据集名或日期区间（如 ``all_a_2018_2026``）。

    >>> source_for("alpha101", producer="build_alla_alpha_panels",
    ...            scope="all_a_2018_2026")
    'alpha101:build_alla_alpha_panels:all_a_2018_2026'
    """
    parts = [x for x in ((set_name or "").strip(), (producer or "").strip(),
                         (scope or "").strip()) if x]
    return ":".join(parts)


def normalize_tags(*, family: str = "", frequency: str = "", maturity: str = "",
                   where: str = "") -> tuple[str, str, str]:
    """把因子标签收敛到受控词表。

    越界值**只告警、不静默改写**——静默改写会掩盖真实的口径漂移，而直接拒绝
    会让历史数据无法入库。告警里带上 ``where`` 便于定位写入方。
    """
    fam = (family or "").strip()
    freq = (frequency or "").strip()
    mat = (maturity or "").strip()
    if fam and fam not in FAMILY_WHITELIST:
        log.warning("[%s] family=%r 不在 FAMILY_WHITELIST；新增族请同步词表", where, fam)
    if freq and freq not in FREQUENCY_WHITELIST:
        log.warning("[%s] frequency=%r 不在 FREQUENCY_WHITELIST", where, freq)
    if mat and mat not in MATURITY_VALUES:
        log.warning("[%s] maturity=%r 不在 MATURITY_VALUES", where, mat)
    return fam, freq, mat


#: registry 的规范列序——**唯一 schema 真源**（2026-09-12 统一规范）。
#:
#: 此前 ``_load_registry`` 用内联清单，缺 ``set`` / ``label`` / ``coverage`` /
#: ``ic_mean_h1..h20`` / ``p_value_nw``；而批量入库（``merge_outputs``）只写
#: 后几列，于是 ``all_a_2018_2026`` 有 ``set`` 列、``hs300_2025`` 没有——
#: 同一套库出现了两套 schema。列清单收在这里，`_load_registry` 与 `_save_registry`
#: 共用，未知列一律保留在尾部（不丢数据）。
CANONICAL_COLUMNS: list[str] = [
    # —— 标识与来源 ——
    "name", "kind", "formula", "source", "dataset", "parents", "created_at",
    # —— 六维标签子集（家族/子族/频率/成熟度；其余维放 note）——
    # ``subfamily`` 是**细粒度**子类（不受控词表），用于 family 粗粒度化后
    # 仍保留原始分类信息。典型场景：``family=基本面`` 下的
    # 研发投入/财务流动性/杠杆/盈利能力/现金流质量——它们不能直接塞进
    # ``family``，因为白名单里的「流动性」指**市场流动性**（换手率/Amihud），
    # 与「流动比率」这类**财务流动性**不是一回事，混用即语义碰撞。
    "family", "subfamily", "frequency", "maturity", "note",
    # —— 批量入库（merge_outputs）自带列 ——
    "set", "label", "coverage", "neutralized_coverage",
    "ic_mean_h1", "ic_mean_h5", "ic_mean_h10", "ic_mean_h20",
    # —— 检验统计 ——
    "n_dates", "n_codes", "ic_mean", "ic_std", "ic_ir", "t_stat", "t_stat_nw",
    "p_value_nw", "ic_win_rate", "ic_decay5", "autocorr", "significant",
    # —— 结构化证据（2026-09-22 evals 改造包：报告列，均不参与入库门槛）——
    "monotonicity", "pfs",
    # —— 入库前冗余预检（check_dup）——
    "dup_checked", "dup_corr_max", "dup_top", "resid_ic", "resid_t_nw",
] + [f"{m}_{c.key}" for c in CANONICAL_CONFIGS for m in METRIC_COLS] + [
    "best_sharpe", "best_config", "panel_path", "eval_path",
    # —— 评估状态（2026-11-02 两段式入库）——
    # ``eval_status``: ingested（只登记+IC）/ evaluated（跑过 canonical）
    # ``evaluated_at``: 最后一次 evaluate 的时间戳（空=从未评估）
    # ``ret_basis``: 收益口径标记（``adj_close_pct_v1`` = 复权收盘 1 日收益；
    #   2026-11-04 之前是 ``close_pct_v1`` = 未复权）
    # ``mask_basis``: 回测是否套了可交易掩码（``tradable_t0`` = T 日状态，
    #   与 shift(-1) 收益的 T 日收盘建仓自洽；空 = 未套）
    "eval_status", "evaluated_at", "ret_basis", "mask_basis",
]


#: **计算型统计列**——每次 builder 重跑都会重算，必须允许覆盖旧值。
#:
#: 与 :data:`CANONICAL_COLUMNS` 里的其余列分两类处理（2026-10-27）：
#:
#: - **标签/标识类**（``name`` / ``kind`` / ``source`` / ``family`` /
#:   ``subfamily`` / ``frequency`` / ``maturity`` / ``note`` / ``set`` /
#:   ``label`` / ``formula`` / ``parents`` / ``panel_path`` / ``eval_path``）：
#:   默认模式（``fill_missing_only=True``）下**只补空缺、不覆盖**；其中
#:   :data:`TAG_COLUMNS` 那 5 列即使在 ``False`` 模式下也保持旧值优先。
#: - **统计类**（本清单）：由面板/IC 现算，**两种模式都刷新**。
#:
#: 历史坑（2026-09-20 首次暴露，10-27 收口）：``upsert_rows`` 曾对整个行做
#: ``old.combine_first(new)`` —— 旧值非空即胜，于是**任何计算型字段一旦写过，
#: 后续修正值永远进不去 registry**。holder_dyn 踩得最狠：dtype bug 态跑出
#: ``active_day_frac=0.008``，修好重跑、stats 已是正确值，registry 仍是 0.008
#: （当时只能在外科回填脚本里改，该脚本已删 2026-11-19）。
#: 更隐蔽的是 ``coverage``：数据天天长，重建后面板覆盖变了，registry 却冻结在
#: 首次入库态。2026-11-30 起 coverage 只作描述（且不再有任何质量门槛读它），
#: 覆盖率报告改用「每日有效/可交易」分布。
STAT_COLUMNS: frozenset[str] = frozenset([
    # 面板覆盖（raw 口径；中性化覆盖另立 neutralized_coverage）
    "coverage", "neutralized_coverage",
    # 事件类因子的活跃度（altf / holder_dyn）
    "active_day_frac", "active_first", "active_last",
    # 多周期 IC
    "ic_mean_h1", "ic_mean_h5", "ic_mean_h10", "ic_mean_h20",
    # 检验统计
    "n_dates", "n_codes", "ic_mean", "ic_std", "ic_ir", "t_stat", "t_stat_nw",
    "p_value_nw", "ic_win_rate", "ic_decay5", "autocorr", "significant",
    # 结构化证据
    "monotonicity", "pfs",
    # 冗余预检
    "dup_checked", "dup_corr_max", "dup_top", "resid_ic", "resid_t_nw",
    # 分组回测
    "best_sharpe", "best_config",
    # 评估状态（两段式入库：ingest/evaluate 之间的状态机）
    "eval_status", "evaluated_at",
]).union({f"{m}_{c.key}" for c in CANONICAL_CONFIGS for m in METRIC_COLS})


#: **人工可编辑的标签列**——与 :data:`STAT_COLUMNS` 互补。
#:
#: 清单 = :meth:`FactorLibrary.set_tag` 能改的那几列。这些列一旦被人工改过
#: （例如把某个 alpha101 因子标成「动量」而非默认的「量价」），任何 builder
#: 重跑都不该把它冲回去，因此**两种 upsert 模式下都旧值优先**，只补空缺。
#: ``subfamily`` 不在其中：它由 builder 从统计行写入（见 altf），属机器派生。
TAG_COLUMNS: frozenset[str] = frozenset([
    "family", "frequency", "maturity", "note", "source",
])


def cmp_parts(s: pd.Series) -> tuple[pd.Series, pd.Series]:
    """把一列拆成 (数值视图, 归一化文本视图)。

    文本视图里 ``NaN`` / 空串 / 字面 "nan"/"none"/"<na>" 全部归一成 ``""``
    —— registry CSV 里"空"有两种落盘形态（``""`` 和 NaN），读回来必须视为
    同一状态，否则统计"改了几格"会把格式差异算成内容变化。

    .. warning::
       文本视图**只用于非数值对**。pandas 3 的 ``astype(str)`` 保留完整
       repr，同一个 float 经 CSV 往返会变成 ``-0.0221045296639204`` vs
       ``-0.022104529663920403`` —— 拿它比较数值对必然误报。
    """
    t = s.astype(str).where(s.notna(), "").str.strip()
    t = t.where(~t.str.lower().isin(["", "nan", "none", "<na>"]), "")
    num = pd.to_numeric(t.where(t != "", np.nan), errors="coerce")
    return num, t


def count_changed(old: pd.DataFrame, new: pd.DataFrame) -> int:
    """统计 ``new`` 相对 ``old`` 真正变化的单元格数（浮点带容差）。

    用于 ``upsert_rows`` 的刷新计数日志：只想知道"这次重跑到底改了多少"。
    数值对用 ``isclose(atol=1e-12)``（受得住 repr 抖动）；其余按归一化文本比。
    """
    n = 0
    for col in new.columns:
        a = old[col] if col in old.columns else pd.Series(np.nan,
                                                          index=old.index)
        b = new[col]
        an, at = cmp_parts(a)
        bn, bt = cmp_parts(b)
        both = an.notna() & bn.notna()
        n += int((both & ~np.isclose(an.where(both, 0.0), bn.where(both, 0.0),
                                     rtol=0.0, atol=1e-12)).sum())
        n += int((~both & (at != bt)).sum())
    return n


def align_registry(reg: pd.DataFrame) -> pd.DataFrame:
    """把 registry 的列集/列序对齐到 :data:`CANONICAL_COLUMNS`。

    缺列补 ``NaN``（**不补 pd.NA**：那会让数值列变 object，下游
    ``reg["ic_mean"].abs()`` 这类调用会直接炸），多余列保留在尾部不丢。
    已对齐时原样返回——``list_all`` / ``get_panel`` 会高频走这条快速路径。

    .. warning::
       补列的循环**必须在算 ``head`` 之前**完成。2026-09-12 的写法是
       ``head = [c for c in CANONICAL_COLUMNS if c in reg.columns]`` 先算、
       再补列、最后 ``reg[head + tail]`` 取列——于是补出来的列（``head`` 里
       没有、又不在 ``tail`` 里）被静默丢弃：新加的 canonical 列在旧库上
       **永远无法落地**，表现为 ``list_all()`` 少一列却毫无告警。
    """
    cur = list(reg.columns)
    n = len(CANONICAL_COLUMNS)
    if len(cur) >= n and cur[:n] == CANONICAL_COLUMNS:
        return reg
    for c in CANONICAL_COLUMNS:
        if c not in reg.columns:
            reg[c] = np.nan
    tail = [c for c in reg.columns if c not in CANONICAL_COLUMNS]
    return reg[list(CANONICAL_COLUMNS) + tail]


def collapse_duplicate_names(reg: pd.DataFrame, *, where: str = "") -> pd.DataFrame:
    """同一 ``name`` 出现多行时收敛为一行（**保留最后一行**）。

    重复登记的成因见 :func:`scripts.builders.common.read_stats` 的注释：builder 的
    ``factor_stats_*.jsonl`` 是**追加**写的，读回时不按 name 去重，整批同名行
    原样进 registry（``upsert_rows`` 只挡「库里已有的」，不挡「批内重复」）。
    2026-10-27 实测 ``all_a_2018_2026``：1112 行 / 950 唯一 —— 152 个名字被登记
    2~3 次，全部集中在非 alpha 族（alpha 四族因 ``_merge_outputs`` 全量覆盖而幸免）。

    为什么"保留最后一行"就是"保留最新统计"：追加顺序即运行顺序，且实测 152 组里
    ``active_last`` 可比的 26 组 **0 例倒退**、``coverage`` 144/152 单调不降。

    收敛放在**读入口**而不是写入口，是为了让所有消费者（``list_all`` /
    ``has`` / 下游直接 ``set_index("name")`` 的脚本）一次治干净：重复索引会让
    ``reg["family"].get(n)`` 返回 Series（静默污染）、``float(reg.loc[n, "coverage"])``
    抛 ``TypeError``。落盘由下一次 :meth:`_save_registry` 顺带完成，不额外改盘。

    Args:
        reg: 已对齐列序的 registry。
        where: 日志标识（``load:<dataset>`` / ``upsert``），便于定位来源。

    Returns:
        pd.DataFrame: 去重后的 registry（原位序保持首次出现顺序，索引已重置）。
    """
    if reg.empty or "name" not in reg.columns:
        return reg
    dup = reg["name"].duplicated()
    if not bool(dup.any()):
        return reg
    n_before, n_dup_names = len(reg), int(reg.loc[dup, "name"].nunique())
    out = reg.drop_duplicates(subset="name", keep="last").reset_index(drop=True)
    log.warning("registry 重复登记（%s）：%d 行 → %d 个唯一因子（%d 个名字重复，"
                "已保留最后一次统计）。根因 = factor_stats jsonl 追加写 + "
                "read_stats 未去重", where, n_before, len(out), n_dup_names)
    return out


def name_slug(name: str) -> str:
    """把因子名（可能是长公式）映射为安全的文件名片段。"""
    return hashlib.md5(name.encode("utf-8")).hexdigest()[:12]


def write_parquet_robust(df: pd.DataFrame, path: Path, retries: int = 4) -> None:
    """健壮写盘：**临时文件 + 原子替换**，不做 unlink。

    历史实现是"先删旧文件再写"，为绕过 Windows 上 pyarrow 覆盖写的偶发
    PermissionError。但 2026-11-02 的回填暴露了它的两个问题：
    ① 批量回填要重写几百个 eval，触发沙箱的"批量删除需确认"保护，进程挂住；
    ② 删了再写不是原子操作，中途失败会留下缺文件的因子。

    改成写 ``<name>.tmp.parquet`` 再 ``os.replace``：既原子、又不产生删除，
    Windows 上目标文件被占用时用退避重试兜住。
    """
    tmp = path.with_suffix(".tmp.parquet")
    for attempt in range(retries):
        try:
            write_parquet_atomic(df, tmp, compression="snappy")
            tmp.replace(path)
            return
        except (PermissionError, OSError):
            if attempt == retries - 1:
                raise
            time.sleep(0.5 * (2 ** attempt))


def coerce_date(d) -> pd.Timestamp | None:
    if d is None:
        return None
    if isinstance(d, (int, np.integer)):
        s = str(int(d))
        return pd.Timestamp(f"{s[:4]}-{s[4:6]}-{s[6:8]}")
    return pd.Timestamp(str(d))


def sanitize_dataset(ds: str) -> str:
    """把数据集名映射为安全的子目录名。"""
    return re.sub(r"[^A-Za-z0-9_.-]", "_", str(ds).strip())

def family_key(name: str) -> str:
    """命名族键：剥掉末尾连续数字，得到"同一公式的窗口网格"。

    为什么需要它：截面相关抓不住"窗口网格"这种重复——`alpha360_VOLUME36` 与
    `alpha360_VOLUME9` 相关只有 0.4~0.6，统计上算"两个因子"，构造上却是同一个
    字段的同一个公式。只靠相关阈值去重，全库会放进 43 个 active，其中 40 个是
    VOLUME 网格（实测），白名单等于没有。

    编号型命名（`alpha191_166`）不能剥：剥完是 ``alpha191_``，会把 180 个互不
    相同的 alpha191 公式并成一族。判据是"剥完以分隔符结尾"——那说明数字紧跟在
    分隔符后，是编号；窗口型命名数字紧跟字母（`VOLUME36`），才是参数。
    """
    m = re.match(r"^(.*?)(\d+)$", str(name))
    if not m:
        return str(name)
    stem = m.group(1)
    if not stem or stem.endswith(("_", "-", ".")):
        return str(name)
    return stem
