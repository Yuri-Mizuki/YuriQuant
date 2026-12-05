"""
可交易性 / 可执行性口径 —— 单一模块
====================================

把"这只股票这天能不能被买卖"这件事集中建模，避免向量化回测悄悄假设
涨停能买、跌停能卖、停牌能成交、ST 能持仓。

三种口径，按用途选，**不要混用**：

+------------------------------+------------------+-----------------------------+
| 函数                          | 状态取样日        | 用途 / 现有调用方            |
+==============================+==================+=============================+
| ``build_tradable_masks``      | 成交日状态        | **回测执行约束**：买不进 /   |
| （有方向 buyable / sellable）  |                  | 卖不出分别给方向掩码，引擎   |
|                              |                  | 只在不可交易时冻结该腿，     |
|                              |                  | 绝不强制平仓。``backtest.engine``|
+------------------------------+------------------+-----------------------------+
| ``build_tradable_mask``       | **T+1 日状态**    | **选股 / 标签的全集过滤**：  |
| （对称 bad 掩码）              | （前瞻一天）      | 把买不进的样本从训练、IC、   |
|                              |                  | 排名中剔除。``factor/gtja``、 |
|                              |                  | ``genetic_mining``、标签工程 |
+------------------------------+------------------+-----------------------------+
| ``build_directional_masks``   | **T 日状态**      | 盘后发布选股结果时的**信号级 |
|                              | （当日已知）      | 诊断**（BLOCKED_BUY / SELL）；|
|                              |                  | 当前无生产调用方，仅测试覆盖 |
+------------------------------+------------------+-----------------------------+

🚨 **执行口径铁律（2026-11-30 修订）**：回测里"不可交易"**不等于**"目标权重 0"。
把不可交易写成零权重 = 强制卖掉当天涨停/跌停/停牌的持仓：

  - 涨停封板只是**买不进**，卖仍可成交（不该被动平掉强势票）；
  - 跌停封板只是**卖不出**，买仍可成交（不该虚构成交躲过下跌）；
  - 停牌两头都不可成交（持仓必须原样冻结）。

正确做法：给引擎传**有方向**的 ``buyable_mask`` / ``sellable_mask``（成交日口径），
由 ``backtest.engine`` 在"当前权重 → 目标权重"的转移上做单边约束 ——
不可买则不许加仓（新票落空仓），不可卖则不许减仓（旧票继续持有），
且**不做多头重新归一化**（那会把落空的仓位摊给其它票，制造额外换手与超配）。
对称的 ``build_tradable_mask`` 只用于选股 / 标签过滤，不得拿来当持仓约束。

取样日必须与成交日一致：成交在 T+1（开盘 / VWAP）时，执行约束取**执行日
E=T+1** 的状态；成交在 T 日收盘时，信号与约束都用 T 日状态。状态表缺失的
(date, code) 视为可交易（保守补 True）。

**历史沿革（2026-09-10 收敛）**：``build_tradable_mask`` 原先住在
``data/cache_helpers.py``，与 ``data/tradability.py`` 的另一套并存 —— 同一件事
两个模块、两种口径。现全部收敛到本模块：**新增可交易性逻辑一律加在这里**。
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from config import Config

#: 判「收盘价贴住涨跌停价」的相对容差。全库唯一取值——降级推断路径
#: （``alla_daily_rank._limit_from_daily``）也必须引用它，否则状态表断更时
#: 会换一套剔除标准。
SEALED_TOL = 1e-6


# ---------------------------------------------------------------------------
# 口径一：成交日方向掩码（回测执行约束 / 选股全集过滤）
# ---------------------------------------------------------------------------

def build_tradable_masks(close_adj: pd.DataFrame,
                         bwd: pd.DataFrame | None = None,
                         cache_root: str | None = None,
                         execution_lag: int = 1) -> tuple[pd.DataFrame, pd.DataFrame]:
    """构建**有方向**的可交易掩码 ``(buyable, sellable)``（bool 宽表，True=允许）。

    - ``buyable``：当日可以买入 / 加多 / 回补空头；
    - ``sellable``：当日可以卖出 / 减多 / 加空。

    剔除规则与对称掩码一致，只是按方向拆开：

    - 停牌 / ST（取 ``execution_lag`` 指定的成交日状态）：两个方向都不可交易；
    - 收盘封涨停（``raw_close ≥ high_limited``）：``buyable=False``，仍可卖；
    - 收盘封跌停（``raw_close ≤ low_limited``）：``sellable=False``，仍可买。

    ``execution_lag`` 控制状态取哪一天：

    - ``1``（默认）：T+1 状态 —— 信号 T 日收盘产生、T+1 成交；
    - ``0``：T 日状态 —— 信号与成交同日（收盘调仓）。

    ⚠️ 回测执行约束按**成交日**取状态：``open`` / ``vwap`` 成交的执行日 E=T+1，
    引擎在 E 行读掩码 ⇒ 直接用 lag=0 的同日面板即可；``close`` 成交同样是
    lag=0。lag=1 只用于「信号行 T 就要知道成交日状态」的信号级过滤。

    封板判定需要**未复权收盘价**与状态表中的原始涨跌停价比较：
    ``raw_close = close_adj / bwd``（bwd=累积后复权因子，None 时退化为
    close_adj 本身——仅当面板未复权或无除权差异时可用，真实复权数据必须传）。

    状态表缺失的 (date, code) 视为可交易（保守补 True）；返回前 reindex 到
    ``close_adj`` 的行列。状态表不存在时返回全 True 的两个掩码（调用方日志可见）。

    Args:
        close_adj: (date, code) 复权收盘价面板，行列即输出掩码的行列。
        bwd: 累积后复权因子面板，用于还原未复权收盘价比较涨跌停价。
        cache_root: 缓存根目录，None 时取 ``Config.cache()["root"]``。
        execution_lag: 状态取样相对行号的滞后（1=T+1，0=当日）。

    Returns:
        ``(buyable, sellable)``，均为 DataFrame(index=close_adj.index,
        columns=close_adj.columns)，dtype=bool。
    """
    root = cache_root or str(Config.cache()["root"])
    p = Path(root) / "history_stock_status.parquet"
    idx, cols = close_adj.index, close_adj.columns

    def _all_true() -> tuple[pd.DataFrame, pd.DataFrame]:
        t = pd.DataFrame(True, index=idx, columns=cols)
        return t, t.copy()

    if not p.exists():
        return _all_true()

    st = pd.read_parquet(p)
    st = st[st.index.get_level_values("code").isin(cols)]
    if st.empty:
        return _all_true()

    last_state_date = st.index.get_level_values("date").max()

    def _wide(col: str, *, persist: bool = False) -> pd.DataFrame:
        if col not in st.columns:
            return pd.DataFrame(False, index=idx, columns=cols)
        w = st[col].unstack("code").reindex(index=idx, columns=cols)
        if persist:
            # ST / 停牌是**持续状态**，不是逐日独立事件。状态表断更时若直接
            # ``fillna(False)`` 等于把全市场无条件放行 —— 2026-11-10 实测：
            # 状态表止于 10-22，面板延到 11-04，从 10-23 起**全市场剔除率
            # 由 3.4~4.8% 掉到 0.0000**（静默失效，日志里没有任何提示）。
            #
            # 但**只在断更之后**沿用：全段 ffill 会把退市前最后一天的停牌状态
            # 永久延续，实测在状态表覆盖区间内多剔 1.11%（4.506%→5.620%），
            # 等于悄悄改动已经验证过的回测口径。历史区间必须逐位不变。
            tail = pd.Series(w.index > last_state_date, index=w.index)
            if bool(tail.any()):
                w = w.where(~tail, w.ffill(), axis=0)
        return w

    susp = _wide("is_suspended", persist=True).fillna(False)
    is_st = _wide("is_st", persist=True).fillna(False)
    hi_lim = _wide("high_limited")
    lo_lim = _wide("low_limited")

    # 执行日状态（默认 T+1：T 日信号 → T+1 成交；execution_lag=0 则取 T 日）
    lag = int(execution_lag)
    susp_next = susp.shift(-lag).fillna(False) if lag > 0 else susp.fillna(False)
    hi_next = hi_lim.shift(-lag)
    lo_next = lo_lim.shift(-lag)

    if bwd is not None and len(bwd):
        bwd_al = bwd.reindex(index=idx, columns=cols).ffill()
        raw_next = (close_adj / bwd_al).shift(-lag)
    else:
        raw_next = close_adj.shift(-lag)

    tol = SEALED_TOL
    sealed_up = (raw_next >= hi_next * (1 - tol)) & hi_next.notna()
    sealed_dn = (raw_next <= lo_next * (1 + tol)) & lo_next.notna()

    st_next = is_st.shift(-lag).fillna(False) if lag > 0 else is_st.fillna(False)

    # 停牌是持续状态：两个方向都冻结（T 与成交日任一为真即禁）。
    blocked_both = susp_next | susp
    # ST 只冻**买入**：交易所从未禁止卖出 ST（只限制买入资格）。此前把 ST 一并
    # 冻结卖出，导致「买入后才被 ST」的持仓永久卡在组合里——2026-12-05 实测
    # 002227.SZ（2026-04-02 建仓、04-21 变 *ST）在组合里挂了 7 个月，既不能加
    # 也不能减，回测与纸面账户都被它污染。
    blocked_buy = blocked_both | st_next | is_st
    buyable = (~blocked_buy & ~sealed_up).fillna(True).astype(bool)
    sellable = (~blocked_both & ~sealed_dn).fillna(True).astype(bool)
    return buyable, sellable


def build_st_mask(close_adj: pd.DataFrame,
                  cache_root: str | None = None) -> pd.DataFrame:
    """**当日** ST 面板（``st[T] = T 日 is_st``）——用于把 ST 从股票池中剔除。

    与方向掩码的分工：掩码管「今天能不能下单」，本函数管「这只票还算不算候选」。
    引擎对「已持有但不可买」的票按铁律保留（不强制平仓），所以 ST 必须**在候选
    层面**剔掉，否则一只变 ST 后的高分票会永远留在 TopK 里（换手率与风险都失控）。
    剔除后目标权重为 0，而 ST 的卖出已放行 ⇒ 下一个调仓日正常清仓。

    状态表缺失的 (date, code) 视为非 ST（保守，与掩码同口径）。
    """
    root = cache_root or str(Config.cache()["root"])
    p = Path(root) / "history_stock_status.parquet"
    idx, cols = close_adj.index, close_adj.columns
    if not p.exists():
        return pd.DataFrame(False, index=idx, columns=cols)
    st = pd.read_parquet(p)
    st = st[st.index.get_level_values("code").isin(cols)]
    if st.empty or "is_st" not in st.columns:
        return pd.DataFrame(False, index=idx, columns=cols)
    w = st["is_st"].astype(bool).unstack("code").reindex(index=idx, columns=cols)
    # ST 是持续状态：状态表断更时按末值沿用以外的日期不补（沿用掩码的保守口径）
    last = st.index.get_level_values("date").max()
    tail = w.index[w.index > last]
    if len(tail):
        w.loc[tail] = w.loc[last].values
    return w.fillna(False).astype(bool)


def build_tradable_mask(close_adj: pd.DataFrame,
                        bwd: pd.DataFrame | None = None,
                        cache_root: str | None = None,
                        execution_lag: int = 1) -> pd.DataFrame:
    """对称可交易掩码 ``= buyable & sellable`` —— **只用于选股 / 标签过滤**。

    即"当天既买得进也卖得出"才留下。**不要拿它当回测持仓约束**：那样会把
    卖不出的持仓写成目标权重 0（强制平仓），见模块 docstring 的执行口径铁律。
    回测执行请直接用 :func:`build_tradable_masks` 的方向掩码。

    口径 / 参数与 :func:`build_tradable_masks` 完全一致。
    """
    buyable, sellable = build_tradable_masks(
        close_adj, bwd=bwd, cache_root=cache_root, execution_lag=execution_lag)
    return buyable & sellable


# ---------------------------------------------------------------------------
# 口径二：T 日信号诊断（盘后发布场景）
# ---------------------------------------------------------------------------

def build_directional_masks(
    status_df: pd.DataFrame,
    dates: pd.DatetimeIndex,
    codes: pd.Index,
    close_panel: pd.DataFrame | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """构建**有方向的**可交易掩码 (buyable, sellable)，用于信号级约束校验。

    口径：只使用 **T 日**（信号日）已知状态——盘后发布选股结果时 T+1 尚未发生。

    比 ``build_tradable_mask`` 更细：涨停封板只是"买不进"（buyable=False），
    跌停封板只是"卖不出"（sellable=False），停牌则两者都禁。这样信号层能区分
    "想买但涨停"与"想卖但跌停"，分别标记 BLOCKED_BUY / BLOCKED_SELL。

    Args:
        status_df: get_history_stock_status 长表，列含 date, code, high_limited,
            low_limited, is_suspended。index 可以是 (date, code) 多索引或 RangeIndex。
        dates / codes: 交易日 / 代码索引。
        close_panel: (date, code) 收盘价面板，判涨停/跌停封板；None 时只按停牌过滤。
    Returns:
        (buyable, sellable)：均为 (date, code) 布尔面板，True=允许该方向。默认全 True。
    """
    buyable = pd.DataFrame(True, index=dates, columns=codes)
    sellable = pd.DataFrame(True, index=dates, columns=codes)

    if status_df is None or status_df.empty:
        return buyable, sellable

    df = status_df.copy()
    if isinstance(df.index, pd.MultiIndex):
        df = df.reset_index()
    df["date"] = pd.to_datetime(df["date"])

    if "is_suspended" in df.columns:
        susp = df.pivot_table(index="date", columns="code", values="is_suspended", aggfunc="max")
        susp = susp.reindex(index=dates, columns=codes)
        susp = susp.astype(float).fillna(0.0).astype(bool)
        buyable &= ~susp
        sellable &= ~susp

    if close_panel is not None and {"high_limited", "low_limited"}.issubset(df.columns):
        hi = df.pivot_table(index="date", columns="code", values="high_limited")
        lo = df.pivot_table(index="date", columns="code", values="low_limited")
        high_wide = hi.reindex(index=dates, columns=codes)
        low_wide = lo.reindex(index=dates, columns=codes)
        close_aligned = close_panel.reindex(index=dates, columns=codes)

        hit_up = ((close_aligned >= high_wide) & high_wide.notna()).fillna(False)
        hit_down = ((close_aligned <= low_wide) & low_wide.notna()).fillna(False)
        buyable &= ~hit_up      # 涨停封板：买不进
        sellable &= ~hit_down   # 跌停封板：卖不出

    return buyable, sellable


def estimate_limit_from_daily(
    close_raw: pd.DataFrame,
    predict_date: pd.Timestamp,
    cache_root: str | None = None,
):
    """状态表缺失时用日线行情估算涨跌停价与停牌（降级守卫）。"""
    from pathlib import Path

    from config import Config

    root = Path(cache_root or str(Config.cache()["root"]))
    daily = pd.read_parquet(root / "daily_all_a.parquet")
    daily.index = daily.index.set_levels(daily.index.levels[0].normalize(), level=0)
    dates = daily.index.get_level_values(0).unique().sort_values()
    if predict_date not in dates:
        return None
    codes = close_raw.columns
    prev_dates = dates[dates < predict_date]
    if len(prev_dates) == 0:
        return None
    cur = daily.xs(predict_date, level="date").reindex(codes)
    pre = daily.xs(prev_dates[-1], level="date").reindex(codes)
    pct = pd.Series(
        [0.30 if c.startswith(("8", "4", "92"))
         else 0.20 if c.startswith(("300", "301", "688"))
         else 0.10 for c in codes],
        index=codes,
    )
    pre_close = pre["close"].astype(float)
    hi = (pre_close * (1 + pct)).round(2)
    lo = (pre_close * (1 - pct)).round(2)
    suspended = cur["volume"].fillna(0) <= 0
    return hi, lo, suspended


def _latest_state_flag(st: pd.DataFrame, col: str, codes: pd.Index) -> pd.Series:
    """每只股票最近可得状态日的布尔标记（状态表断更时的 ST/停牌托底）。"""
    if col not in st.columns:
        return pd.Series(False, index=codes, dtype=bool)
    last = st[col].groupby(level="code").last().reindex(codes).fillna(False)
    return last.astype(bool)


def signal_day_tradable(
    close_raw: pd.DataFrame,
    predict_date: pd.Timestamp,
    cache_root: str | None = None,
    logger=None,
) -> pd.Series:
    """信号日（T 日）已知状态的可交易性估计：非停牌 / 非 ST / 收盘未封板。

    区别于回测用 ``build_tradable_mask``（行 T 取 T+1 状态）：盘后实时排名与
    纸面执行无法预知 T+1，只用 T 日状态做保守标注；状态表缺失预测日时降级用
    日线行情推断涨跌停 + 最近可得 ST/停牌托底。
    """
    import logging
    from pathlib import Path

    from config import Config

    _log = logger or logging.getLogger("data.tradability")
    codes = close_raw.columns
    p = Path(cache_root or str(Config.cache()["root"])) / "history_stock_status.parquet"
    if not p.exists():
        return pd.Series(True, index=codes, dtype=bool)
    st = pd.read_parquet(p)
    st = st[st.index.get_level_values("code").isin(codes)]
    if st.empty:
        return pd.Series(True, index=codes, dtype=bool)
    try:
        st_t = st.xs(predict_date, level="date")
    except KeyError:
        from data.status_guard import check_status_freshness

        fresh = check_status_freshness(predict_date, cache_root=cache_root, logger=_log)
        _log.warning(
            "状态表无 %s（最新 %s，缺 %d 个交易日/%s），降级用日线行情推断涨跌停 + 最近可得 ST",
            predict_date.date(),
            st.index.get_level_values("date").max().date(),
            fresh.missing_days,
            fresh.severity,
        )
        stale_st = _latest_state_flag(st, "is_st", codes)
        stale_susp = _latest_state_flag(st, "is_suspended", codes)
        est = estimate_limit_from_daily(close_raw, predict_date, cache_root)
        if est is None:
            return (~(stale_st | stale_susp)).fillna(True).astype(bool)
        hi, lo, susp = est
        raw = pd.to_numeric(close_raw.loc[predict_date], errors="coerce").reindex(codes)
        sealed_up = (raw >= hi * (1 - SEALED_TOL)) & hi.notna()
        sealed_dn = (raw <= lo * (1 + SEALED_TOL)) & lo.notna()
        bad = susp | sealed_up | sealed_dn | stale_st
        return (~bad).fillna(True).astype(bool)

    def _row(col: str, default=None):
        if col not in st_t.columns:
            return pd.Series(default, index=codes)
        return pd.to_numeric(st_t[col], errors="coerce").reindex(codes)

    susp = _row("is_suspended").fillna(False).astype(bool)
    is_st = _row("is_st").fillna(False).astype(bool)
    hi, lo = _row("high_limited"), _row("low_limited")
    raw = pd.to_numeric(close_raw.loc[predict_date], errors="coerce").reindex(codes)
    sealed_up = (raw >= hi * (1 - SEALED_TOL)) & hi.notna()
    sealed_dn = (raw <= lo * (1 + SEALED_TOL)) & lo.notna()
    bad = susp | is_st | sealed_up | sealed_dn
    return (~bad).fillna(True).astype(bool)
