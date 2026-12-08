"""调仓日历唯一真源。

此前同一件事有三套实现，且 2M 的锚点不一致：

- ``VectorBacktest._get_rebalance_days``：``to_period("M").asi8 // 2``，锚在
  **1970-01**（月序奇偶）。样本起于偶数月时会连出两个月 ⇒ 首期只有 1 个月、
  多一次换手。
- ``caliber.rebalance_dates``：同上，另加 ``phase``。
- ``rolling_grid_alla._rebalance_days_validated``：``month_firsts()[::2]``，
  锚在**样本首月**。

三者对「频率效应」给出的不是同一个实验。现在只有本模块一套：以样本内第一个
自然周/月为起点计数，``[::per_len]`` 取日。

``phase`` 语义按频率不同（沿用 2026-11-10 相位扫描的既有定义）：

- ``W`` / ``M`` / ``2W``：周期内第 ``phase`` 个交易日；该周期交易日不足时回退
  到周期最后一日（防节假日把整周丢掉）。
- ``2M`` / ``Q``：从样本首月起偏移 ``phase`` 个自然月再取日。
"""
from __future__ import annotations

import pandas as pd

#: 引擎与 caliber 共同支持的调仓频率。
REBALANCE_FREQS: tuple[str, ...] = ("D", "W", "2W", "M", "2M", "Q")


def month_firsts(idx: pd.DatetimeIndex) -> pd.DatetimeIndex:
    """每月**第一个交易日**（= 引擎 ``groupby(to_period("M")).first()``）。"""
    s = pd.Series(pd.DatetimeIndex(idx), index=pd.DatetimeIndex(idx))
    return pd.DatetimeIndex(s.groupby(s.index.to_period("M")).first().to_numpy())


def _nth_of_period(idx: pd.DatetimeIndex, freq: str, phase: int) -> pd.DatetimeIndex:
    """每个周期取第 ``phase`` 个交易日；不足则回退最后一日。"""
    s = pd.Series(idx, index=idx)
    per = idx.to_period(freq)
    if phase == 0:
        return pd.DatetimeIndex(s.groupby(per).first().to_numpy())
    pos = pd.Series(idx.to_series().groupby(per).cumcount().to_numpy(), index=idx)
    nth = s[pos == phase]
    have = set(nth.index.to_period(freq))
    last = pd.DatetimeIndex(s.groupby(per).last().to_numpy())
    tail = last[~last.to_period(freq).isin(have)]
    return pd.DatetimeIndex(sorted(set(nth.to_numpy()) | set(tail.to_numpy())))


def rebalance_days(idx: pd.DatetimeIndex, freq: str = "M",
                   phase: int = 0) -> pd.DatetimeIndex:
    """调仓**信号日**（T）列表，升序、去重。

    Args:
        idx: 全量交易日（升序）。
        freq: ``D`` / ``W`` / ``2W`` / ``M`` / ``2M`` / ``Q``。
        phase: 周期内相位（见模块文档）。

    Raises:
        KeyError: 未知频率。
        ValueError: ``phase`` 超出该频率的合法范围。
    """
    if freq not in REBALANCE_FREQS:
        raise KeyError(f"未知调仓频率 {freq!r}，可选 {list(REBALANCE_FREQS)}")
    idx = pd.DatetimeIndex(idx).sort_values()
    if freq == "D":
        return idx
    if phase < 0:
        raise ValueError(f"phase 须 >= 0，收到 {phase}")

    if freq in ("2M", "Q"):
        per_len = 2 if freq == "2M" else 3
        if phase >= per_len:
            raise ValueError(f"freq={freq!r} 的 phase 须在 [0,{per_len})，收到 {phase}")
        return month_firsts(idx)[phase::per_len]

    out = _nth_of_period(idx, freq, phase)
    if freq == "2W":
        # 锚定在固定绝对周历元（与 2019-01-02 同奇偶），消除输入起点或春节/国庆
        # 整周休市导致的双周奇偶漂移，保证离线回测与实盘日历严格对齐。
        epoch_ord = pd.Timestamp("2019-01-02").to_period("W-FRI").ordinal
        keep = ((out.to_period("W-FRI").asi8 - epoch_ord) % 2) == 0
        return out[keep]
    return out


def period_anchor(tdays, asof, freq: str = "M", phase: int = 0) -> pd.Timestamp:
    """**当期信号日** = 不晚于 ``asof`` 的最近一个调仓日（月频 = 当月首个交易日）。

    出榜与纸面账户共用这一份实现。此前 ``alla_daily_rank.period_signal_date`` 与
    ``solo_live.current_period`` 各写一遍同样的推导（两处都是「截断 + 取最后一个
    调仓日」），改一处忘一处就会让出榜期号与持仓期号错位。

    Args:
        tdays: 交易日序列（可含 ``asof`` 之后的日期，会先截断）。
        asof: 参照日。
        freq / phase: 同 :func:`rebalance_days`。

    Raises:
        KeyError: 未知频率。
        ValueError: ``asof`` 之前没有任何调仓日。
    """
    idx = pd.DatetimeIndex(tdays).sort_values()
    idx = idx[idx <= pd.Timestamp(asof)]
    days = rebalance_days(idx, freq, phase)
    if not len(days):
        raise ValueError(f"{asof} 之前没有调仓日（freq={freq!r}）")
    return pd.Timestamp(days[-1])


def next_trading_day(tdays, date) -> pd.Timestamp | None:
    """按**真实交易日历**返回 ``date`` 之后的下一个交易日（无则返回 None）。

    用于 T 收盘信号 → T+1 开盘执行的日期映射；严格锚定市场交易日历，
    禁止用信号面板行号 ``pos + 1`` 替代（信号面板缺日会把执行日静默顺延）。
    """
    idx = pd.DatetimeIndex(tdays).sort_values()
    ts = pd.Timestamp(date)
    pos = int(idx.searchsorted(ts, side="right"))
    return pd.Timestamp(idx[pos]) if pos < len(idx) else None


def prev_trading_day(tdays, date) -> pd.Timestamp | None:
    """按**真实交易日历**返回 ``date`` 之前的上一个交易日（无则返回 None）。"""
    idx = pd.DatetimeIndex(tdays).sort_values()
    ts = pd.Timestamp(date)
    pos = int(idx.searchsorted(ts, side="left")) - 1
    return pd.Timestamp(idx[pos]) if pos >= 0 else None


def map_signal_to_exec_days(tdays, signal_days) -> dict[pd.Timestamp, pd.Timestamp]:
    """把信号日集合映射到真实交易日历上的次一交易日 ``{signal_day: exec_day}``。"""
    idx = pd.DatetimeIndex(tdays).sort_values()
    out: dict[pd.Timestamp, pd.Timestamp] = {}
    for d in sorted({pd.Timestamp(x) for x in signal_days}):
        nxt = next_trading_day(idx, d)
        if nxt is not None:
            out[d] = nxt
    return out
