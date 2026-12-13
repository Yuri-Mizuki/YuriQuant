"""定版策略族注册表（装配层）—— `yqcore`（YQ 核心）。

与 ``strategy/catalog.py`` 的分工：本表管**装配**（信号 key + 策略类 + 参数组装成
可执行策略），catalog 管**展示**（产品名/入口命令/报告目录，供前端控制台首页）；
两边的档位 key（``yqcore-breadth/-k15/-k8``）靠字符串约定保持一致，改动时同步。

为什么需要这个文件
------------------
2026-11-10 的集中度研究把「持仓宽度」从隐含假设变成了显式结论：

- **882 纯量价（`ens_h1h5`）是头部型 alpha**：毛收益在**前 0.5%（≈25 只）见峰 28.4%**，
  放到 50% 只剩 20.0%，头部溢价 +8.4pp ⇒ **集中不损失收益**（TopK15~35 全在 21.9~24.9%）。
- **920 定版（`dingban_fundind`，h1020 ⊕ 慢信号 s0.5）是广度型 alpha**：前 2% 反而比 5%
  更低（22.5 vs 24.1），**要放到 5%（≈250 只）才见峰** ⇒ 一集中就丢（25 只掉 3.5~5.6pp）。

> **2026-12-12 复核**（`p2_online` 信号、21 相位、`reports/breadth_mech_audit/`）：
> 宽度 8%~15% 是收益平台（22.24% vs 22.33%，不显著），生产取 **8%**（~340 只）。
> 上文的「5% 见峰」是 920 旧信号的结论，**不再是现行宽度依据**。

两者不是「新旧版本」，是**同一目标下两种 alpha 形状**，适用资金规模不同。故登记为
**一个策略族的多个档位**（tier），而不是互相取代的版本：

==============================  =================  ============  ================  ============
方案 / 版本                      信号               持仓          适用资金          一句话
==============================  =================  ============  ================  ============
``yqcore-breadth``（广度档）    p2_defv           ~340 只       ≥ 1500 万         回撤最低
``yqcore-focus``（集中档）      p2_focus_a15      —             —                 一方案两版本
  └ ``-k15``（默认）            p2_focus_a15      ~15 只        600~1500 万       容量中间台阶
  └ ``-k8``                     p2_focus_a15      ≤8 只（实 ~7.6） 5~600 万          行业去重，容量小
==============================  =================  ============  ================  ============

**`-k8` 是 `-k15` 的资源约束版本，不是第三个方案**（2026-11-13 由莉酱定：
两个名字合并成一个方案的 two versions）：信号完全相同（指纹同为 `79bdbbcc8fb9`），
差异只有执行层 4 项 —— 行业去重（每申万一级≤1）、`k` 8 vs 15、
`exit_mult` 1.0（硬切）vs 2.0（缓冲到 30 名）、1e5+整手 vs 1e6 无整手。
**这 4 项都有实测支撑，不得压成「只差 K」**：10 万整手口径下同实际持仓数（≈5 只）
年化 31.0% → **38.3%**、Sharpe 1.08 → 1.23，且过了随机行业标签安慰剂（10 次最高 33.8%，
真实 38.3%）。它是目前**唯一一条 2024-2026 样本外年化高于 2019-2023 的线**
（39.4% vs 33.6%）。但**回撤没降**（36.4%），要低回撤只能按 `gross_exposure` 线性降仓。
证据 ``reports/focus_micro/README.md``。

**2026-11-10 当天把集中档的信号换了**（`ens_h1h5` → `gbdt_mid13`）。原因不是「换个数字好看的」，
而是 `ens_h1h5` **只用了 h1+h5 两个短周期**、把 h20（长周期选择器）漏在外面：在
K=6..30 的 11 个格子上，`ens_h1h5` 的年化均值 22.1%，而任何**含 h20** 的组合都在
28~30%。机制与「h1 只负责剔除涨过头的、h20 才负责选股」一致。四个 horizon 的权重
按 2:1:1:2（h1/h20 各 1/3、两个中期合计 1/3）—— 因为它同时满足「需要中期信息」与
「不必在 h5/h10 之间选边」（两者差 1.5pp 但无机制，视为噪声）。证据
``reports/focus_upgrade/README.md``。旧信号的数字留在登记表的 ``history`` 里。

命名
----
族名**刻意不带版本号**（所以不叫 `v3-core`）：版本是**历史条目**的事（`v1-dingban` →
`v2-dingban` → 并入 `yqcore-breadth`），由 `config/baselines.yaml` 的 `baseline_id` 与报告里的
数据态指纹承担；定版只认族内档位（规则 12，2026-11-12）。产品名一旦
跟着版本走，每次基线换代都得改名，所有指针随之失效。档位词同理取**机制**（breadth / focus
描述 alpha 的宽度形状）而非尺寸（wide / narrow 描述持仓数量），因为资金规模和持仓数都会变。

口径纪律
--------
三条档位**同窗口、同执行层、同费率**（prod 2019 起 / T+1 open / **往返 27bp 时变** / 1e6），
故**可以互相比较**；但：
- 边界止 **2026-09-07**（882 的 pred 面板末日；920 重建版到 11-04，不对齐会让 2026 混进
  36 个交易日、虚低 1.4~1.6pp）⇒ 与已退休的 `v2-dingban`（1876 日、止 09-23、36bp 旧基数）
  **不可逐位对比**。
- `focus` 档的 K 曲线是**锯齿**（K=8 30.9 / K=15 29.6 / K=25 30.9），12 个格子极差 4.2pp；
  **且 K 之间的差异统计上不显著**：配对 bootstrap（同月度对齐，vs K=15）K=5 +2.32pp
  CI[−4.13,+9.06]、K=6 +2.72pp CI[−2.93,+8.51]、K=8 +1.94pp CI[−3.05,+6.96]、
  K=20 −0.82pp CI[−3.15,+1.53] ⇒ **九个区间全含 0**。故实盘按 **29~30%** 预期，
  **K 一律按整手约束与单票风险定，不许按年化挑**（更不许说「某 K 收益更高」）。
  另：均值最高的两条臂 IS/OOS 跨格秩相关 **−0.71 / −0.66**（p<0.02）。
  证据 ``reports/focus_holding/README.md`` §三（原版，`gbdt_mid13` 口径；K 未在现信号重跑）。
- `focus` 与 `solo` **是同一份信号**（指纹 `79bdbbcc8fb9`），差别只在「行业去重 + K」；
  实测日收益相关 0.924、年化差 7.4pp 但配对 t 仅 1.81 ⇒ **统计上不可分辨**，
  本档的真正身份是**容量台阶**，不是独立 alpha。
  判「是否推翻定版」只认 `baselines.yaml` 里族内 `default: true` 的 **`yqcore-breadth`**
  （2026-11-12 起 `v2-dingban` 已并入该档、转 `superseded`）。

参数来源（2026-11-12 消双真源）
--------------------------------
档位的**数字**（``signal_key`` / 策略类 / 构造参数 / 所需面板）全部从
``config/baselines.yaml`` 经 :func:`tier_wiring` 读；本文件只留**代码该管的东西**：
有哪些档、怎么描述（label / notes）、资金边界（容量结论）。改口径只改登记表一处。

三道闸防悄悄漂移（都在 import 期跑）：
- 登记表写了构造器不认的参数名 → ``ValueError``（不静默忽略）；
- ``_REQUIRED_PARAMS`` 里的必填键缺失 → ``ValueError``（不落回构造器缺省值，
  否则 ``BufferedTopKLongOnly`` 的缺省 k=45 会把口径变成另一条策略）；
- 登记了 ``family: yqcore`` 但代码没定义 → :func:`assert_no_orphan_registration` 报错。

用法
----
    from strategy.registry import build, describe, list_tiers

    sig_key, strat = build("yqcore-focus")            # 方案名 → 默认版本 K=15 + buf2（600 万以上）
    sig_key, strat = build("yqcore-focus-k8")         # 显式选版本：10 万，实际 ~6 只
    ind = pd.read_parquet(...)                        # 行业面板
    sig_key, strat = build("yqcore-focus-k8", industry=ind)   # K8 版必须注入行业面板
    print(describe("yqcore-focus"))
"""
from __future__ import annotations

import inspect
import unicodedata
from dataclasses import dataclass, field

from config import get_baseline, load_baselines
from strategy.cross_section import (  # noqa: F401
    BufferedTopFracLongOnly,
    BufferedTopKLongOnly,
    SectorCappedBufferedTopKLongOnly,
)


@dataclass(frozen=True)
class TierSpec:
    """一个档位的完整体征（信号 + 构造器 + 适用边界）。"""

    name: str
    label: str
    signal_key: str
    strategy: str                    # 类名，运行时由 ``_FACTORIES`` 解析
    params: dict = field(default_factory=dict)
    min_capital: float = 0.0
    max_capital: float = float("inf")
    notes: str = ""
    #: 本机代理信号键（登记口径的 pred 不在本机时用它复算，例如 `dingban_fundind`
    #: 的登记路径 `reports/frontier_audit_920_reval/` 在本机已缺失）。None = 与
    #: ``signal_key`` 同源。**用它会换数据态**，报数时必须标注。
    signal_key_local: str | None = None
    #: 构造器需要的**外部面板**（如 ``industry`` 行业截面）。None = 只需信号。
    #: 有值时必须由调用方经 ``build(..., <panel>=df)`` 注入，注册表本身不读数据
    #: （保持 strategy 层不依赖数据层，见 tests/test_layering.py）。
    panel: str | None = None
    #: 构造器里接收该面板的**参数名**（``panel="industry"`` → ``sectors=``）。
    #: None = 与 ``panel`` 同名。
    panel_arg: str | None = None
    #: **方案名**（产品线的一个方案，下挂若干配置档）。``None`` = 本档自成一个方案。
    #: 同一 group 的多个档共享信号与 alpha 形状，只在**执行层浓度/约束**上不同
    #: ⇒ 对外报「一个方案」，对内按资金选版本（2026-11-13 由莉酱定：
    #: `yqcore-focus-k15` / `yqcore-focus-k8` 是同一方案的两个版本，不再叫
    #: solo/focus 两个方案）。
    group: str | None = None
    #: 版本标识（同一 group 内唯一），如 ``"k15"`` / ``"k8"``。
    variant: str | None = None
    #: 该 group 的默认版本 —— ``get_tier("<group>")`` 返回它。每组恰有一个。
    default_variant: bool = False
    #: 调仓频率（自 ``config/baselines.yaml::execution.rebalance_freq`` 读取，默认 ``"M"``）。
    rebalance_freq: str = "M"

    @property
    def runnable_signal(self) -> str:
        """本机实际能读到的信号键。"""
        return self.signal_key_local or self.signal_key

    def build(self, **overrides):
        if self.panel is not None:
            arg = self.panel_arg or self.panel
            if arg not in overrides:
                if self.panel in overrides:
                    val = overrides.pop(self.panel)      # 先 pop 再展开，否则两个键都在
                    overrides = {**overrides, arg: val}
                else:
                    raise TypeError(
                        f"{self.name} 需要外部面板 {self.panel!r}，须显式注入："
                        f"build(\"{self.name}\", {self.panel}=df)")
        params = {**self.params, **overrides}
        cls = _FACTORIES[self.strategy]
        return cls(**params)


_FACTORIES = {
    "BufferedTopKLongOnly": BufferedTopKLongOnly,
    "BufferedTopFracLongOnly": BufferedTopFracLongOnly,
    "SectorCappedBufferedTopKLongOnly": SectorCappedBufferedTopKLongOnly,
}

#: ``yqcore`` 三档产品线统一评测常量（单一真源：yqcore_report / style_attribution 共用）
#: 2026-12-05 滚至 2026-11-30：面板月度重建的覆盖末日（`panels_neu`/`_base` 均止此日），
#: 也是 pred/信号面板的最新有效日；12-01 起的日频行情只进出榜链，尚未进入面板。
#: ⚠️ 这是**单一来源**：`evaluation.caliber --check` 复算 yqcore 三档时直接取它作末日，
#: 登记表不再手写 `check_end`（2026-12-05 收口，此前两处手写 20261120/20261130 已漂移）。
YQCORE_END_ALIGN: int = 20261130
YQCORE_NATIVE_CAPITAL: dict[str, float] = {
    "yqcore-focus-k8": 1.0e5,
    "yqcore-focus-k15": 5.0e5,
    "yqcore-breadth": 2.0e6,
}

FAMILY = "yqcore"
FAMILY_LABEL = "YQ 核心（广度档 + 集中档的两个版本）"

#: ``execution`` 段里**不是构造参数**的键（执行方式与基准，属口径不属策略）。
_EXEC_NON_PARAM_KEYS = frozenset({"strategy", "rebalance_freq", "benchmark"})

#: 登记表按「缓冲带」语义命名（``buffer_entry``），构造器按 ``frac_*`` 命名。
#: 别名只映射**方向**，值仍从登记表读，不构成第二份数字。
_PARAM_ALIASES = {"buffer_entry": "frac_entry", "buffer_exit": "frac_exit"}

#: 每档**必须**在登记表里显式给出的构造参数名。
#: 只钉「有没有登记」，不钉「值是多少」——缺了就 import 期报错，避免悄悄落回
#: 构造器缺省值（``BufferedTopKLongOnly`` 的缺省 k=45 会把口径变成另一条策略）。
_REQUIRED_PARAMS = {
    "yqcore-breadth": ("frac_entry", "frac_exit"),
    "yqcore-focus-k15": ("k", "exit_mult"),
    "yqcore-focus-k8": ("k", "exit_mult", "max_per_sector", "min_sectors"),
}


def _strategy_params(tier_id: str, execution: dict, strategy: str) -> dict:
    """把登记表 ``execution`` 段解析成构造器 kwargs（含别名与未知键校验）。"""
    cls = _FACTORIES[strategy]
    accepted = set(inspect.signature(cls.__init__).parameters) - {"self"}
    params: dict = {}
    unknown: list[str] = []
    for key, val in execution.items():
        if key in _EXEC_NON_PARAM_KEYS:
            continue
        name = _PARAM_ALIASES.get(key, key)
        if name in accepted:
            params[name] = val
        else:
            unknown.append(f"execution.{key}")
    if unknown:
        raise ValueError(
            f"{tier_id}: 登记表含 {cls.__name__} 不接受的构造参数 {unknown}"
            "（若属执行口径，请加进 registry._EXEC_NON_PARAM_KEYS）")
    missing = [n for n in _REQUIRED_PARAMS[tier_id] if n not in params]
    if missing:
        raise ValueError(f"{tier_id}: 登记表 execution 段缺必填参数 {missing}")
    return params


def tier_wiring(tier_id: str, registry: dict | None = None) -> dict:
    """取一档的**数字与构造信息**：信号键 / 策略类 / 构造参数 / 所需面板。

    这是本模块与 ``config/baselines.yaml`` 的**唯一接线点**——登记表改口径，
    这里跟着变，代码不动。档位的「标签 / 长注释 / 资金边界」仍留在代码中：
    它们是产品说明与容量结论，不是登记数字。

    Args:
        tier_id: 登记表里的 ``id``（= 档位名）。
        registry: 显式登记表字典（测试注入用）；None = 读 ``config/baselines.yaml``。
    """
    b = get_baseline(tier_id, registry)
    if b.get("family") != FAMILY:
        raise ValueError(f"{tier_id}: 登记表 family={b.get('family')!r}，不是 {FAMILY!r}")
    execution = b.get("execution") or {}
    strategy = execution.get("strategy")
    if not strategy:
        raise ValueError(f"{tier_id}: 登记表缺 execution.strategy")
    return {
        "signal_key": b["signal_key"],
        "signal_key_local": b.get("signal_key_local"),
        "strategy": strategy,
        "params": _strategy_params(tier_id, execution, strategy),
        "panel": b.get("requires_panel"),
        "rebalance_freq": str(execution.get("rebalance_freq") or "M"),
    }


TIERS: dict[str, TierSpec] = {
    "yqcore-breadth": TierSpec(
        name="yqcore-breadth",
        label="广度档（Breadth）· p2_online meta_ridge + 干净慢信号 + buffer(8/40) · 周频 W",
        **tier_wiring("yqcore-breadth"),
        min_capital=1.5e7,
        notes=(
            "alpha 是广度型：**8%~15% 宽度是收益平台**（21 相位 22.24% vs 22.33%，差 −0.09pp 不显著），"
            "收 8% 是因为 SR（1.149 vs 1.135）、MDD（20.34% vs 20.59%）、每期换手（6.45% vs 7.46%）"
            "与整手实投率都更好，**不是因为它年化更高**。"
            "🔑 **容量**：单票权重 0.27%、ADV 中位 0.46 亿 ⇒ 容量中位 **16.9 亿**（p10 4.9 亿）"
            "⇒ 仍是唯一能装 ≥1500 万的档，远高于 200 万产品线。"
            "200 万整手 **20.72%** / SR 1.13（实投率 84.3%）；1e6 无整手 21.83% / SR 1.126。"
            "🔑 2026-11-12 起本档同时是**判改进默认基线**（登记表规则 12，v2-dingban 已并入）。"
            "🔑 **2026-12-12 rev6**：频率 2W→W（5/8/10/15/20% 五个宽度 **21/21 相位全胜**，"
            "+0.48~+1.43pp；`2W` 是 p2_aligned 旧信号的遗产）、宽度 15%→8%；"
            "慢信号 λ=0.5 保留（λ=0 年化 +0.87pp 但 MDD 35.6%、换手翻倍 ⇒ 稳定器不是 alpha）。"
            "证据 reports/breadth_mech_audit/README.md。"
        ),
    ),
    "yqcore-focus-k15": TierSpec(
        name="yqcore-focus-k15",
        label="集中档 · **K15 版（默认）** · p2_online meta_ridge + d3/s30（纯alpha）+ buffer(×2)",
        **tier_wiring("yqcore-focus-k15"),
        min_capital=6.0e6,
        max_capital=1.5e7,
        group="yqcore-focus",
        variant="k15",
        default_variant=True,
        notes=(
            "alpha 集中在最头部，不必摊宽。信号 = gbdt h1:h5:h10:h20 = 2:1:1:2 秩平均"
            "（复合信号，caliber 现场构造）。2026-11-10 从 `ens_h1h5` 升级：只用 h1+h5 时"
            " K 曲线均值 22.1%，含 h20 的组合 28~30% ⇒ 补上长周期选择器"
            "（旧数字见 baselines 的 history）。"
            "**K 按资金配，不按年化配**：配对 bootstrap 证 K∈[5,25] 年化无显著差异，"
            "真正确定的是整手约束——10 万本金下 K=15 只能建 82% 仓位（等效 23.7%），"
            "K=8 能建 92%（等效 28.6%）⇒ 10 万用 k=8，20 万+ 用默认 15，50 万+ 可到 25。"
            "权重维持等权（2026-12-12 已在现役 p2_focus_a15 上复验）：旧信号 9 种加权"
            "×5 个 K 全在 ±2pp 且不显著，softmax/rank_over 亏 2.7~14.9pp；但该「极端"
            "加权必亏」在现信号不复现 —— 5 种 × K{8,15} × 21 相位，配对 t 全 ≤1.63，"
            "rank_over(K15) +0.99pp 而逐相位离散 3.65pp（单相位 −6.25~+11.03pp）。"
            "判据是「无可分辨差异 + 相位不稳定」，等权还省换手。单相位不可用。"
            "⚠️ 成交额分位 0.186 ⇒ 组合偏小盘，K 越小尾部风险越集中"
            "（k=5 时一只 −30% 就是组合 −6%）。证据 reports/focus_holding/README.md §一/§二。"
            "🔑 **产品线角色（2026-11-13 重定）**：本版本与同方案 `-k8` 共用一条信号，"
            "分母是**资金**：`-k8`（单票 16.4%、容量 p10 573 万）承接 5~600 万，"
            "本版本（单票 6.6%、容量中位 3900 万 / p10 1500 万）承接 600~1500 万。"
            "它在 600 万以下仍可跑，但整手实投率更低（10 万只能建 82%）。"
        ),
    ),
    "yqcore-focus-k8": TierSpec(
        name="yqcore-focus-k8",
        label="集中档 · **K8 版** · p2_online meta_ridge + d3/s30 + 主板创业板 + TopK8 + 每行业≤2",
        **tier_wiring("yqcore-focus-k8"),
        panel_arg="sectors",
        min_capital=5.0e4,
        max_capital=6.0e6,
        group="yqcore-focus",
        variant="k8",
        notes=(
            "focus 档 + **行业去重**（每个申万一级行业只留最强的一只）。"
            "2026-11-12 实测（10 万整手，**同参数对照** k=8 b=1.0、27bp）：年化 29.88%→36.58%、"
            "Sharpe 1.096→1.271（+6.70pp / +0.175；36bp 旧基数下是 29.08→35.57、+6.48pp）。"
            "⚠️ 2026-11-25 掩码口径修正后本档为 **34.54% / 1.221**，上述增量是旧口径实测、"
            "**未重跑**（增量方向与量级不受影响，但绝对值不可与新登记值相减）。"
            "🚨 **但这两个数字是 phase=0 单点值**：21 相位逐相位配对差均值只有 **+1.39pp**"
            "（+6.48pp 是 21 个里的最大值，7 个相位为负），年度轴 **+1.66pp**（t=1.72，正 6/8 年，"
            "其中 2025 一年 +6.86pp，扣掉只剩 +0.91pp/年），跨相位安慰剂 **90 分位**"
            "（真实 24.22% vs 随机 22.69%±0.85）⇒ **增益为真，但量级是 1.5pp 级不是 6pp 级**。"
            "引用 +6.48pp **必须**注明 phase=0 单点。证据 `rtl_rebalance_timing/VARIANTS.md`。"
            "机制（**2026-11-10 已按实现修正**）：信号在 TopK 内会扎堆同一行业"
            "（同一波行情里同行业股票一起得高分；实测 8 只平均只有 5.87 个行业、"
            "92.4% 的期数有重复）。`fill_to_k=False` ⇒ **被行业挡掉的票直接踢掉、不往下补位**"
            "（旧文案「换成其他行业最强股」是错的，策略不做该替换）；"
            "「踢掉 vs 往下补第 9~16 名」逐期配对 −0.022pp/月、t=−0.03 ⇒ 换不换无质量差异。"
            "🔑 去重真正的优点是**行业权重上限**：最大单行业权重从均值 32.1%（最坏 75%）"
            "压到恒 17.1% —— 风险约束，不是 alpha。证据 `rtl_rebalance_timing/SECTOR_DEDUP.md`。"
            "🚨 **实际持仓少于 k**：TopK8 内常有 2~3 只同行业，实测平均 **5.9 只**、"
            "分布 3只×4/4只×8/5只×24/6只×24/7只×25/8只×8（93 期），最少 3 只。"
            "实投率 98.3%（利润再投入）/ 96.3%（利润取走）、8 年全正、最差年 +8.1%、"
            "滚动 IS(19-23) 33.6% / OOS(24-26) 39.4%（⚠️ 时段效应，非稳健性证据）。"
            "`min_sectors=3` 是**行业数硬下限**：在 k=8 上 8 年 93 期**从未触发**（持仓数≡行业数，"
            "最少 3 个），故所有数字与不设时逐位相同；它的价值是尾部保险 —— k=6 b1.5 上确实触发"
            "1 期（2 只→3 只），年化 +0.18pp、最差年 +10.9%→+12.1%。"
            "⚠️ 回撤 36.4%（与 focus 档同量级）—— 想要低回撤只能降仓：gross_exposure=0.75 "
            "给 28.2% 回撤 / 28.4% 年化，Sharpe 不变（线性缩放）。"
            "❌ **不要每年重选参数**：滚动重估（每年按 IS Sharpe 重选 k/buf）跑输固定 k8 1.0pp"
            "（30.02% vs 31.00%），且回撤一点没降 ⇒ 固定参数本身就是对参数不确定性的防御。"
            "🔑 **容量（产品线分界的主依据）**：单票权重中位 16.4%、持仓 ADV 中位 0.26 亿"
            "（p10 0.10 亿）⇒ 单票 ≤ADV 10% 口径下组合容量中位 **1600 万 / p10 600 万**。"
            "所以本档的资金区间是 **5 万~600 万**（p10 容量为界），不是靠收益定的 ——"
            "收益上本档在各资金档都最高（100 万 36.31%、500 万 36.36%），"
            "再往上换档换的是「装得下」，不是「赚更多」。"
            "证据 reports/focus_micro/README.md、reports/yqcore/README.md。"
        ),
    ),
}

#: 前端/产品线的**档位展示顺序**（三档，由窄到宽）。
#: ``TIERS`` 的 dict 顺序是登记顺序，与展示顺序无关；新增档位必须同步这里，
#: 否则前端（``scripts/reporting/yqcore_dashboard.py``）会漏页。
DISPLAY_ORDER = ("yqcore-focus-k8", "yqcore-focus-k15", "yqcore-breadth")


def assert_no_orphan_registration(registry: dict | None = None) -> None:
    """反向校验：登记表里不能有代码不认识的 ``family: yqcore`` 条目。

    正向（登记 → 代码）由 :func:`tier_wiring` 保证；反向没有它会静默漏：新增一档
    只写进 yaml、忘了在 ``TIERS`` 里给标签与资金边界，产品线就会少一档而无人报错。

    Args:
        registry: 显式登记表字典（测试注入用）；None = 读 ``config/baselines.yaml``。
    """
    reg = registry if registry is not None else load_baselines()
    fam = {b.get("id") for b in (reg.get("baselines") or [])
           if b.get("family") == FAMILY}
    orphans = sorted(str(x) for x in fam - set(TIERS))
    if orphans:
        raise ValueError(
            f"登记表里有 {FAMILY} 族条目未在 registry.TIERS 定义（缺标签/资金边界）：{orphans}")


assert_no_orphan_registration()


def assert_group_invariants() -> None:
    """每个方案（``group``）必须有**恰一个** ``default_variant``，版本标识不得重复。

    没有它，``get_tier("<方案名>")`` 会退化成「按字典序随便挑一个」，而挑错版本
    在参数上只差 k/约束、**不会报错** —— 属于静默失败。
    """
    groups: dict[str, list[TierSpec]] = {}
    for spec in TIERS.values():
        if spec.group:
            groups.setdefault(spec.group, []).append(spec)
    for g, specs in groups.items():
        if not any(s.default_variant for s in specs):
            raise ValueError(f"方案 {g!r} 没有 default_variant（get_tier({g!r}) 会失败）")
        if sum(s.default_variant for s in specs) > 1:
            raise ValueError(f"方案 {g!r} 有多个 default_variant")
        vs = [s.variant for s in specs]
        if None in vs or len(set(vs)) != len(vs):
            raise ValueError(f"方案 {g!r} 的 variant 缺失或重复：{vs}")


assert_group_invariants()


def group_members(group: str) -> dict[str, TierSpec]:
    """取一个方案下的全部版本（``variant`` → spec），按 variant 排序。"""
    out = {s.variant: s for s in TIERS.values() if s.group == group}
    return dict(sorted(out.items()))


def get_tier(name: str) -> TierSpec:
    """按**完整 id** 或**方案名**取档。

    ``"yqcore-focus-k8"`` → 该版本；``"yqcore-focus"`` → 该方案的
    ``default_variant``（K15）。方案名这条路径让「先说方案、再按资金选版本」的
    调用方不必关心默认是哪个 K。
    """
    if name in TIERS:
        return TIERS[name]
    members = group_members(name)
    if members:
        for spec in members.values():
            if spec.default_variant:
                return spec
        raise KeyError(
            f"方案 {name!r} 无 default_variant，可选版本 {sorted(members)}")
    groups = sorted({s.group for s in TIERS.values() if s.group})
    raise KeyError(
        f"未知档位 {name!r}；可选 id {sorted(TIERS)} 或方案名 {groups}")


def build(name: str, **overrides) -> tuple[str, object]:
    """按档位名构造策略。返回 ``(signal_key, strategy_instance)``。

    ``signal_key`` 是**本机可读**的那个键（见 :attr:`TierSpec.runnable_signal`）。
    """
    spec = get_tier(name)
    return spec.runnable_signal, spec.build(**overrides)


def _width(text: str) -> int:
    """显示宽度：东亚全角字符占 2 列。

    ``str.ljust`` 按码位补空格，表头含中文时会与数据行错位，故自己算宽度。
    """
    return sum(2 if unicodedata.east_asian_width(ch) in "WF" else 1 for ch in text)


def _pad(text: str, width: int) -> str:
    return text + " " * max(0, width - _width(text))


def list_tiers() -> str:
    head = ("档位", "信号", "持仓", "适用资金")
    rows: list[tuple[str, str, str, str]] = []
    for t in TIERS.values():
        hold = ("~610 只" if t.strategy == "BufferedTopFracLongOnly"
                else f"≤{t.params.get('k', '?')} 只（实 5.9）"
                if t.strategy == "SectorCappedBufferedTopKLongOnly"
                else f"{t.params.get('k', '?')} 只")
        cap = (f"{t.min_capital/1e4:.0f} 万以上" if t.max_capital == float("inf")
               else f"{t.min_capital/1e4:.0f}~{t.max_capital/1e4:.0f} 万")
        sig = t.signal_key + ("*" if t.signal_key_local else "")
        rows.append((t.name, sig, hold, cap))
    # 列宽**动态**算：id 加了版本后缀（-k15 / -k8）后固定 16 会挤成
    # 「yqcore-focus-k15gbdt_mid13」。最后一列（适用资金）不补空格。
    widths = [max(_width(h), max(_width(r[i]) for r in rows)) + 2
              for i, h in enumerate(head)]
    widths[-1] = 0
    lines = [f"{FAMILY} — {FAMILY_LABEL}", ""]
    head_line = "".join(_pad(v, w) for v, w in zip(head, widths))
    lines += [head_line, "-" * _width(head_line)]
    lines += ["".join(_pad(v, w) for v, w in zip(r, widths)) for r in rows]
    lines.append("\n* = 本机用重建代理复算（换数据态，非登记指纹）")
    lines.append("资金区间按**容量**划分（单票 ≤ ADV 的 10%）；收益上 `-k8` 在各资金档都最高，")
    lines.append("往上一档换的是「装得下」，不是「赚更多」。")
    return "\n".join(lines)


def describe(name: str) -> str:
    t = get_tier(name)
    return (f"[{t.name}] {t.label}\n"
            f"  信号: {t.signal_key} | 构造: {t.strategy}({t.params})\n"
            f"  {t.notes}")


__all__ = ["FAMILY", "FAMILY_LABEL", "TierSpec", "TIERS", "DISPLAY_ORDER",
           "assert_no_orphan_registration", "tier_wiring",
           "get_tier", "build", "list_tiers", "describe"]
