"""
ETF 资产池（ETF Universe）
=========================

在 DataCache 之上封装 ETF 池与价格面板构建，供 ETF 轮动策略使用。

- 候选池：宽基 + 行业/主题 + 债券/商品/跨境 ETF（2026-10-26 二次扩至 50 只，
  见 ``ETF_CANDIDATES``；扩容依据见 ``reports/docs/design/ETF轮动_研究与实施计划_2026-10-26.md``）。
- 价格面板：日频 close（可选后复权）与收益率，date × code 宽表，与项目
  既有因子/回测的 date × code 面板约定一致。
- 复权口径：动量收益用后复权价（raw close × backward_factor），避免 ETF
  分红除息在价格序列上造成的虚假回撤扭曲动量（对齐项目工程约定）。
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from data.cache import DataCache

#: 全市场 ETF 缓存表（与生产 50 只池 ``ETF_TABLE`` 隔离，池扩容 P0）。
ETF_ALL_TABLE = "etf_all"
#: 全市场 ETF 元数据（含上市日 ``list_day``）。
ETF_META_FILE = "etf_meta.parquet"

#: 家族分类规则（顺序即优先级：命中即停）。用途只有两个——池体检的相关性分组、
#: 以及「同族去重/限只数」；**不参与**选标打分。名称取当前简称，历史上改过名的
#: 标的可能归族不同（研究口径需声明这一近似）。未命中归「其他」。
_FAMILY_RULES: list[tuple[str, tuple[str, ...]]] = [
    ("货币", ("货币", "添益", "快线", "日利", "现金", "理财", "保证金")),
    ("债券", ("债", "国债", "政金", "信用", "短融", "转债", "城投", "公司债", "国开")),
    ("商品", ("黄金", "白银", "豆粕", "原油", "能源化工", "有色期货", "商品",
             "南华", "沪铜", "螺纹", "上海金", "金ETF")),
    ("跨境", ("恒生", "恒指", "港股", "香港", "港", "中概", "纳指", "纳斯达克",
             "标普", "日经", "德国", "法国", "东南亚", "印度", "越南", "沙特",
             "海外", "全球", "美国", "亚太", "中韩", "中日", "QDII", "道琼斯", "HK")),
    ("医药", ("医药", "医疗", "生物", "创新药", "中药", "疫苗", "器械", "CXO",
             "健康", "生科", "新药")),
    ("半导体", ("半导体", "半导", "芯片", "集成电路", "存储", "科芯", "芯")),
    ("新能源", ("新能源", "新能", "光伏", "电池", "储能", "风电", "锂", "碳中和", "绿色")),
    ("军工", ("军工", "国防", "航天", "航空", "兵器", "卫星")),
    ("红利", ("红利", "股息", "低波", "价值", "央企", "国企", "自由现金流",
             "现金流", "基本面50")),
    ("金融", ("证券", "券商", "银行", "保险", "金融", "非银")),
    ("地产基建", ("地产", "基建", "建筑", "建材", "REIT", "工程")),
    ("消费", ("消费", "白酒", "酒", "食品", "饮料", "家电", "旅游", "零售")),
    ("农业", ("农业", "养殖", "畜牧", "农牧", "种业")),
    ("汽车", ("汽车", "智能车", "车")),
    ("机械", ("机械", "高端装备", "装备", "制造")),
    ("公用事业", ("电力", "公用", "电网", "水务", "燃气")),
    ("资源", ("有色", "煤炭", "钢铁", "化工", "稀土", "资源", "石油", "油气",
             "能源", "矿业")),
    ("传媒游戏", ("传媒", "游戏", "动漫", "影视", "文娱")),
    ("通信", ("通信", "5G")),
    ("AI", ("AI", "人工智能", "算力", "云计算", "大数据", "数据", "机器人", "智能")),
    ("软件", ("软件", "计算机", "信息", "互联网")),
    ("宽基", ("沪深300", "中证300", "上证50", "中证500", "中证1000", "中证2000",
             "创业板", "科创50", "科创100", "科创200", "深证100", "中证100",
             "A500", "A50", "北证50", "微盘", "全指", "双创", "中小100",
             "国证2000", "上证180", "上证380", "MSCI", "科创", "创业", "上证",
             "深100", "综指", "50ETF", "300", "500", "1000")),
]


def classify_family(name: str) -> str:
    """按简称关键词归族；未命中归「其他」。"""
    s = str(name or "")
    for family, kws in _FAMILY_RULES:
        if any(k in s for k in kws):
            return family
    return "其他"


#: 主题 = 「同一个标的」口径（比 ``family`` 细）：有色期货与有色金属、能化期货与
#: 化工股都归同一主题。只用于**持仓层面**的「同主题上限」，不影响入池（2026-11-28）。
_THEME_RULES: list[tuple[str, tuple[str, ...]]] = [
    ("有色", ("有色",)),
    ("煤炭", ("煤炭",)),
    ("钢铁", ("钢铁",)),
    ("化工", ("化工", "化学")),
    ("黄金", ("黄金", "上海金", "金ETF")),
    ("白银", ("白银",)),
    ("原油", ("原油", "石油", "油气")),
    ("豆粕", ("豆粕",)),
    ("稀土", ("稀土",)),
]


def classify_theme(name: str) -> str:
    """按标的（商品/行业本身）归主题；未命中退回 ``classify_family``。"""
    s = str(name or "")
    for theme, kws in _THEME_RULES:
        if any(k in s for k in kws):
            return theme
    return classify_family(s)

# 候选池：code -> (名称, 类别)
# 2026-10-26 扩池（15 → 42）：覆盖宽基 / 行业 / 主题 / 债券 / 商品 / 跨境六类，
# 让轮动有机会在股票之外切换（债券/黄金/跨境是 2021-2024 弱市的主要避风港）。
# 2026-10-26 二次扩池（41 → 50）：低相关商品/跨境 4 只（豆粕/有色期货/能源化工/日经）
# + 高弹性行业/主题 5 只（半导体设备/创新药/电池/科创芯片/机器人）。
# 入池规则见计划文档 P0：上市满 3 年 + 近 60 日均成交额 ≥ 3000 万（流动性在
# 回测内按 PIT 掩码逐日施加，避免用未来流动性挑池）。
ETF_CANDIDATES: dict[str, tuple[str, str]] = {
    # 宽基
    "510300.SH": ("沪深300ETF", "宽基"),
    "510050.SH": ("上证50ETF", "宽基"),
    "510500.SH": ("中证500ETF", "宽基"),
    "512100.SH": ("中证1000ETF", "宽基"),
    "159915.SZ": ("创业板ETF", "宽基"),
    "588000.SH": ("科创50ETF", "宽基"),
    "159901.SZ": ("深证100ETF", "宽基"),
    "510880.SH": ("红利ETF", "宽基"),
    # 行业
    "512010.SH": ("医药ETF", "行业"),
    "512170.SH": ("医疗ETF", "行业"),
    "512690.SH": ("白酒ETF", "行业"),
    "512880.SH": ("证券ETF", "行业"),
    "512480.SH": ("半导体ETF", "行业"),
    "515030.SH": ("新能源车ETF", "行业"),
    "512400.SH": ("有色金属ETF", "行业"),
    "512660.SH": ("军工ETF", "行业"),
    "512200.SH": ("房地产ETF", "行业"),
    "512800.SH": ("银行ETF", "行业"),
    "512980.SH": ("传媒ETF", "行业"),
    "512070.SH": ("证券保险ETF", "行业"),
    "512290.SH": ("生物医药ETF", "行业"),
    "515220.SH": ("煤炭ETF", "行业"),
    "159516.SZ": ("半导体设备ETF", "行业"),
    "159992.SZ": ("创新药ETF", "行业"),
    # 主题
    "515790.SH": ("光伏ETF", "主题"),
    "159928.SZ": ("消费ETF", "主题"),
    "159949.SZ": ("创业板50ETF", "主题"),
    "159869.SZ": ("游戏ETF", "主题"),
    "516160.SH": ("新能源ETF", "主题"),
    "512760.SH": ("芯片ETF", "主题"),
    "159825.SZ": ("农业ETF", "主题"),
    "515880.SH": ("通信ETF", "主题"),
    "159755.SZ": ("电池ETF", "主题"),
    "588200.SH": ("科创芯片ETF", "主题"),
    "562500.SH": ("机器人ETF", "主题"),
    # 债券
    "511010.SH": ("国债ETF", "债券"),
    "511260.SH": ("十年国债ETF", "债券"),
    "511090.SH": ("30年国债ETF", "债券"),
    "511380.SH": ("转债ETF", "债券"),
    # 商品
    "518880.SH": ("黄金ETF", "商品"),
    "159985.SZ": ("豆粕ETF", "商品"),
    "159980.SZ": ("有色期货ETF", "商品"),
    "159981.SZ": ("能源化工ETF", "商品"),
    # 跨境
    "513100.SH": ("纳指ETF", "跨境"),
    "513500.SH": ("标普500ETF", "跨境"),
    "513050.SH": ("中概互联ETF", "跨境"),
    "159920.SZ": ("恒生ETF", "跨境"),
    "513180.SH": ("恒生科技ETF", "跨境"),
    "513330.SH": ("恒生互联网ETF", "跨境"),
    "513520.SH": ("日经ETF", "跨境"),
}

ETF_TABLE = "etf"  # 缓存表名 → daily_{pool}.parquet


class ETFUniverse:
    """ETF 资产池管理器。"""

    def __init__(self, cache: DataCache):
        self._cache = cache

    def candidate_list(self) -> list[str]:
        return list(ETF_CANDIDATES.keys())

    def label(self, code: str) -> str:
        return ETF_CANDIDATES.get(code, (code, ""))[0]

    def category(self, code: str) -> str:
        return ETF_CANDIDATES.get(code, ("", ""))[1]

    def load_close(self, adjust: bool = True) -> pd.DataFrame:
        """返回 ETF 日频收盘价面板（date × code）。

        Args:
            adjust: True 返回后复权价（raw × backward_factor）；False 返回原始价。
        """
        d = self._cache.read_daily(ETF_TABLE)
        if d is None or d.empty:
            raise RuntimeError(
                "ETF 行情缓存为空，请先运行 python -m scripts.ingest.update_etf"
            )
        close = d["close"].unstack("code").sort_index()
        # 池外代码（历史缓存里已剔除/换池的标的）不得重新进入研究池
        close = close[[c for c in ETF_CANDIDATES if c in close.columns]]

        if adjust:
            bf_raw = self._cache.get_backward_factor(self.candidate_list())
            if not bf_raw.empty:
                bf = bf_raw.reindex(index=close.index, columns=close.columns)
                close = close * bf
            # 后复权因子缺失（如初始化失败）时退回原始价，动量口径仍可用
        return close

    def load_returns(self, adjust: bool = True, fill_method: str | None = None) -> pd.DataFrame:
        """返回 ETF 日频收益率面板（date × code）。"""
        close = self.load_close(adjust=adjust)
        return close.pct_change(fill_method=fill_method)

    def load_momentum(self, n: int = 20, adjust: bool = True) -> pd.DataFrame:
        """返回 N 日动量分面板 = 后复权收盘价 pct_change(n)（date × code）。"""
        close = self.load_close(adjust=adjust)
        return close.pct_change(n)

    def load_list_day(self) -> pd.Series | None:
        """候选池上市日（来自全市场 ``etf_meta.parquet``）；缺失返回 ``None``。"""
        p = Path(str(self._cache.root)) / ETF_META_FILE
        if not p.exists():
            return None
        m = pd.read_parquet(p)
        if "code" in m.columns:
            m = m.set_index("code")
        if "list_day" not in m.columns:
            return None
        return pd.to_datetime(m["list_day"], errors="coerce").reindex(self.candidate_list())


class ETFAllUniverse:
    """全市场 ETF 池（研究用，池扩容 P0，2026-11-28）。

    与 :class:`ETFUniverse` 的区别：

      - 代码来自 ``daily_etf_all``（当前在册的全部 ETF，约 1700 只），不再手写清单；
      - 元数据带 **上市日**，用于按日施加「上市满 N 年」的 PIT 筛选；
      - 后复权因子**只读本地** ``backward_factor.parquet``，不回源（研究脚本反复调用
        不应每次重新登录 SDK 拉全量因子）。

    ⚠️ 幸存者偏差：代码表是**今天**在册的 ETF，历史上已清盘/合并的标的不在表内。
    ETF 清盘比例远低于个股，但结论里必须注明这一口径。
    """

    def __init__(self, cache: DataCache):
        self._cache = cache

    @property
    def meta(self) -> pd.DataFrame:
        """元数据：index=code，列 name/list_day/security_status/pre_close/family/theme。"""
        p = Path(str(self._cache.root)) / ETF_META_FILE
        if not p.exists():
            raise RuntimeError(
                f"缺少 {p}，请先运行 python -m scripts.ingest.update_etf --all"
            )
        m = pd.read_parquet(p)
        if "code" in m.columns:
            m = m.set_index("code")
        m.index = m.index.astype(str)
        m["name"] = m.get("name", pd.Series(index=m.index, dtype=str)).astype(str)
        if "list_day" in m.columns:
            m["list_day"] = pd.to_datetime(m["list_day"], errors="coerce")
        m["family"] = m["name"].map(classify_family)
        m["theme"] = m["name"].map(classify_theme)
        return m.sort_index()

    def _amount(self) -> pd.DataFrame:
        raw = self._cache.read_daily(ETF_ALL_TABLE)
        return raw["amount"].unstack("code").sort_index()

    def load_close(self, adjust: bool = True) -> pd.DataFrame:
        """全市场 ETF 后复权收盘价（date × code）。"""
        d = self._cache.read_daily(ETF_ALL_TABLE)
        if d is None or d.empty:
            raise RuntimeError(
                "全市场 ETF 行情为空，请先运行 python -m scripts.ingest.update_etf --all"
            )
        close = d["close"].unstack("code").sort_index()
        if adjust:
            p = Path(str(self._cache.root)) / "backward_factor.parquet"
            if p.exists():
                bf = pd.read_parquet(p)
                bf = bf.reindex(index=close.index, columns=close.columns)
                # 因子缺失的列退回原始价：只影响分红除息日的动量口径，不引入未来信息
                close = close * bf.fillna(1.0)
        return close

    def load_bundle(self) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """返回 (close 后复权, amount, meta)。"""
        return self.load_close(True), self._amount(), self.meta


def build_pit_mask(close: pd.DataFrame, amount: pd.DataFrame, meta: pd.DataFrame,
                   min_amount: float = 3e7, min_years: float = 3.0,
                   adv_window: int = 60, min_periods: int = 40,
                   exclude_families: tuple[str, ...] = ("货币",)) -> pd.DataFrame:
    """逐日 PIT 可投掩码（date × code, bool）。

    规则与生产一致并补上市日约束：

      - **上市满 min_years 年**：``date >= list_day + 3 年``（list_day 缺失 = 不可投）；
      - 近 ``adv_window`` 日均成交额 ≥ ``min_amount``（滚动窗只用当日及以前）；
      - 当日有有效收盘价；排除货币 ETF（收益近似 0 却常年高成交额，会挤占选标）。

    返回的掩码在 ``run_variant`` 里会随 ``execution_shift`` 一并下移一日 ⇒ E 日
    成交用的是 T=E−1 的掩码，无前视。
    """
    liq = amount.rolling(adv_window, min_periods=min_periods).mean() >= min_amount
    ld = meta["list_day"].reindex(close.columns)
    mature = (ld + pd.DateOffset(years=int(min_years))) if ld.notna().any() else ld
    age_ok = pd.DataFrame(
        close.index.to_numpy()[:, None] >= mature.to_numpy()[None, :],
        index=close.index, columns=close.columns)
    valid = close.notna() & (close > 0)
    fam = meta["family"].reindex(close.columns)
    keep = ~fam.isin(exclude_families)
    return (liq & age_ok & valid).loc[:, keep[keep].index]
