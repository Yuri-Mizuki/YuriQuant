"""模拟交易增量账本（PaperLedger）与真实交易日历 T+1 守卫测试。"""
from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from backtest.calendar import map_signal_to_exec_days, next_trading_day, prev_trading_day
from backtest.costs import TransactionCosts
from backtest.paper_ledger import MissingSignalError, PaperLedger
from strategy.cross_section import TopKLongOnly


def _zero_costs() -> TransactionCosts:
    return TransactionCosts(commission_rate=0.0, commission_min=0.0,
                            stamp_duty=0.0, slippage_bp=0.0)


def test_real_calendar_next_and_prev_trading_day():
    tdays = pd.DatetimeIndex(["2026-12-01", "2026-12-02", "2026-12-03", "2026-12-04"])
    assert next_trading_day(tdays, "2026-12-01") == pd.Timestamp("2026-12-02")
    assert next_trading_day(tdays, "2026-12-04") is None
    assert prev_trading_day(tdays, "2026-12-04") == pd.Timestamp("2026-12-03")
    assert prev_trading_day(tdays, "2026-12-01") is None
    mapped = map_signal_to_exec_days(tdays, ["2026-12-01", "2026-12-04"])
    assert mapped == {pd.Timestamp("2026-12-01"): pd.Timestamp("2026-12-02")}


def test_last_day_signal_generates_pending_and_executes_next_day(tmp_path: Path):
    """痛点 1 回归：数据末端（末日）命中信号日必须立即产出待执行单，下一日开盘成交。"""
    strat = TopKLongOnly(k=2)
    costs = TransactionCosts(commission_rate=0.0001, commission_min=5.0,
                             stamp_duty=0.0005, slippage_bp=10.0,
                             stamp_duty_schedule=True)
    ledger = PaperLedger(tier="test-k2", initial_capital=100_000.0, lot_size=100)

    # T 日（当前数据最后一天）：盘后生成待执行单
    r1 = ledger.advance_day(
        "2026-12-01",
        open_row=pd.Series({"A": 10.0, "B": 20.0, "C": 30.0}),
        close_row=pd.Series({"A": 10.0, "B": 20.0, "C": 30.0}),
        costs=costs,
        trigger_rebalance=True,
        signal_row=pd.Series({"A": 3.0, "B": 2.0, "C": 1.0}),
        strategy=strat,
        next_trading_day=None,
    )
    assert r1["generated_pending"] is True
    assert ledger.pending is not None
    assert ledger.pending.signal_date == "2026-12-01"
    assert set(ledger.pending.target_weights.keys()) == {"A", "B"}
    p_df = ledger.pending_orders_frame()
    assert set(p_df.index) == {"A", "B"}
    assert (p_df["side"] == "BUY").all()

    # 持久化再读回，第二天（T+1）到来时开盘成交
    p_file = ledger.save(tmp_path / "ledger.json")
    ledger2 = PaperLedger.load(p_file)
    r2 = ledger2.advance_day(
        "2026-12-02",
        open_row=pd.Series({"A": 10.0, "B": 20.0, "C": 30.0}),
        close_row=pd.Series({"A": 11.0, "B": 21.0, "C": 30.0}),
        costs=costs,
        trigger_rebalance=False,
    )
    assert ledger2.pending is None
    assert ledger2.last_exec_date == "2026-12-02"
    assert ledger2.last_signal_date == "2026-12-01"
    assert len(r2["trades"]) == 2
    assert set(ledger2.positions.keys()) == {"A", "B"}
    # 收盘价上涨 10% / 5%，权益应高于初始资金（扣完费仍有正收益）
    assert ledger2.current_equity() > 100_000.0
    assert ledger2.cash >= 0.0


def test_missing_signal_on_rebalance_day_raises_atomically_without_sliding():
    """痛点 2 回归：调仓信号日缺信号必须报错且不推进账本，绝不静默顺延到后几天。"""
    strat = TopKLongOnly(k=1)
    ledger = PaperLedger(tier="test", initial_capital=50_000.0, lot_size=100)

    # 非调仓日无信号照常估值推进
    ledger.advance_day(
        "2026-11-30",
        open_row=pd.Series({"A": 10.0}),
        close_row=pd.Series({"A": 10.0}),
        costs=_zero_costs(),
        trigger_rebalance=False,
        signal_row=None,
    )
    assert ledger.last_date == "2026-11-30"

    # 调仓日缺信号 → 抛错且账本仍停在 11-30
    with pytest.raises(MissingSignalError):
        ledger.advance_day(
            "2026-12-01",
            open_row=pd.Series({"A": 10.0}),
            close_row=pd.Series({"A": 10.0}),
            costs=_zero_costs(),
            trigger_rebalance=True,
            signal_row=None,
            strategy=strat,
        )
    assert ledger.last_date == "2026-11-30"
    assert len(ledger.equity_history) == 1


def test_history_is_immutable_when_upstream_old_data_changes(tmp_path: Path):
    """痛点 3 回归：历史已推进的日期不可被新数据或重跑改写（Append-Only）。"""
    strat = TopKLongOnly(k=1)
    ledger = PaperLedger(tier="test", initial_capital=100_000.0, lot_size=100)

    ledger.advance_day(
        "2026-12-01",
        open_row=pd.Series({"A": 10.0}),
        close_row=pd.Series({"A": 10.0}),
        costs=_zero_costs(),
        trigger_rebalance=True,
        signal_row=pd.Series({"A": 1.0}),
        strategy=strat,
    )
    ledger.advance_day(
        "2026-12-02",
        open_row=pd.Series({"A": 10.0}),
        close_row=pd.Series({"A": 10.5}),
        costs=_zero_costs(),
    )
    snap_eq = [r.nav for r in ledger.equity_history]
    snap_trades = [(t.date, t.code, t.shares, t.price) for t in ledger.trades]

    # 模拟上游历史数据被改（12-01/12-02 价格翻倍）后再次尝试推进 12-01/12-02 + 12-03
    r_old = ledger.advance_day(
        "2026-12-02",
        open_row=pd.Series({"A": 99.0}),
        close_row=pd.Series({"A": 99.0}),
        costs=_zero_costs(),
    )
    assert r_old["skipped"] is True

    ledger.advance_day(
        "2026-12-03",
        open_row=pd.Series({"A": 10.5}),
        close_row=pd.Series({"A": 11.0}),
        costs=_zero_costs(),
    )
    assert [r.nav for r in ledger.equity_history[:2]] == snap_eq
    assert [(t.date, t.code, t.shares, t.price) for t in ledger.trades] == snap_trades
    assert len(ledger.equity_history) == 3


def test_tradability_freeze_and_gap_up_cash_guard():
    """买不进留现金、卖不出保持原仓、T+1 大幅高开不穿仓（cash >= 0）。"""
    strat = TopKLongOnly(k=2)
    ledger = PaperLedger(tier="test", initial_capital=100_000.0, lot_size=100)

    # T=1: 选中 A、B（各 50%），收盘价 10 元
    ledger.advance_day(
        "2026-12-01",
        open_row=pd.Series({"A": 10.0, "B": 10.0, "C": 10.0}),
        close_row=pd.Series({"A": 10.0, "B": 10.0, "C": 10.0}),
        costs=_zero_costs(),
        trigger_rebalance=True,
        signal_row=pd.Series({"A": 3.0, "B": 2.0, "C": 1.0}),
        strategy=strat,
    )
    # T+1: B 一字涨停买不进（buyable=False），A 正常高开到 11 元（仍不穿仓）
    ledger.advance_day(
        "2026-12-02",
        open_row=pd.Series({"A": 11.0, "B": 11.0, "C": 10.0}),
        close_row=pd.Series({"A": 11.0, "B": 11.0, "C": 10.0}),
        costs=_zero_costs(),
        buyable_row=pd.Series({"A": True, "B": False, "C": True}),
        sellable_row=pd.Series({"A": True, "B": True, "C": True}),
    )
    assert "A" in ledger.positions
    assert "B" not in ledger.positions
    assert ledger.cash >= 0.0

    # T=2: 换选 C，但 T+1 时 A 跌停卖不出（sellable=False）
    ledger.advance_day(
        "2026-12-03",
        open_row=pd.Series({"A": 11.0, "B": 11.0, "C": 10.0}),
        close_row=pd.Series({"A": 11.0, "B": 11.0, "C": 10.0}),
        costs=_zero_costs(),
        trigger_rebalance=True,
        signal_row=pd.Series({"A": 0.1, "B": 0.2, "C": 5.0}),
        strategy=TopKLongOnly(k=1),
    )
    a_shares_before = ledger.positions["A"].shares
    ledger.advance_day(
        "2026-12-04",
        open_row=pd.Series({"A": 9.9, "B": 11.0, "C": 11.0}),
        close_row=pd.Series({"A": 9.9, "B": 11.0, "C": 11.0}),
        costs=_zero_costs(),
        buyable_row=pd.Series({"A": True, "B": True, "C": True}),
        sellable_row=pd.Series({"A": False, "B": True, "C": True}),
    )
    assert ledger.positions["A"].shares == a_shares_before
    assert ledger.cash >= 0.0


def test_dividends_and_bonus_shares_and_weekly_overlay_rescale():
    """除权除息入账（幂等）+ 周频 overlay 缩放只改仓位不重选股。"""
    strat = TopKLongOnly(k=1)
    ledger = PaperLedger(tier="test", initial_capital=100_000.0, lot_size=100)

    ledger.advance_day(
        "2026-12-01",
        open_row=pd.Series({"A": 10.0, "B": 10.0}),
        close_row=pd.Series({"A": 10.0, "B": 10.0}),
        costs=_zero_costs(),
        trigger_rebalance=True,
        overlay_weight=1.0,
        signal_row=pd.Series({"A": 2.0, "B": 1.0}),
        strategy=strat,
    )
    ledger.advance_day(
        "2026-12-02",
        open_row=pd.Series({"A": 10.0, "B": 10.0}),
        close_row=pd.Series({"A": 10.0, "B": 10.0}),
        costs=_zero_costs(),
    )
    assert ledger.positions["A"].shares == 10_000

    # 12-03 除权除息：每股派息 0.5 元 + 每股送 0.2 股（除权价 10 -> (10-0.5)/1.2 ≈ 7.9167）
    ledger.advance_day(
        "2026-12-03",
        open_row=pd.Series({"A": 8.0, "B": 10.0}),
        close_row=pd.Series({"A": 8.0, "B": 10.0}),
        costs=_zero_costs(),
        dividends=[("A", 0.5, 0.2)],
    )
    assert ledger.positions["A"].shares == 12_000
    assert ledger.cash == pytest.approx(5_000.0)
    # 含红利权益 = 5000 + 12000 * 8 = 101,000
    assert ledger.current_equity() == pytest.approx(101_000.0)

    # 12-04 周末触发 overlay 降仓到 0.6（不重选股，继续持有 A 并降仓到 60%）
    ledger.advance_day(
        "2026-12-04",
        open_row=pd.Series({"A": 8.0, "B": 10.0}),
        close_row=pd.Series({"A": 8.0, "B": 10.0}),
        costs=_zero_costs(),
        trigger_rebalance=False,
        trigger_overlay=True,
        overlay_weight=0.6,
    )
    assert ledger.pending is not None
    assert ledger.pending.reason == "overlay_rescale"
    assert ledger.pending.target_weights == {"A": pytest.approx(0.6)}

    ledger.advance_day(
        "2026-12-07",
        open_row=pd.Series({"A": 8.0, "B": 10.0}),
        close_row=pd.Series({"A": 8.0, "B": 10.0}),
        costs=_zero_costs(),
    )
    assert set(ledger.positions.keys()) == {"A"}
    assert ledger.positions["A"].shares < 12_000
    assert ledger.cash > 35_000.0


def test_extra_target_weights_for_cash_park_etf():
    """降仓时通过 extra_target_weights 买入停泊 ETF，且停泊代码不污染选股缓冲带。"""
    strat = TopKLongOnly(k=1)
    ledger = PaperLedger(tier="test", initial_capital=100_000.0, lot_size=100)
    px = pd.Series({"A": 10.0, "B": 10.0, "511010.SH": 100.0})

    # 12-01 建仓：股票 60% + 国债停泊 40%
    ledger.advance_day(
        "2026-12-01",
        open_row=px,
        close_row=px,
        costs=_zero_costs(),
        trigger_rebalance=True,
        overlay_weight=0.6,
        signal_row=pd.Series({"A": 2.0, "B": 1.0}),
        strategy=strat,
        extra_target_weights={"511010.SH": 0.4},
    )
    assert ledger.pending is not None
    assert ledger.pending.target_weights == {"A": pytest.approx(0.6), "511010.SH": pytest.approx(0.4)}

    ledger.advance_day("2026-12-02", open_row=px, close_row=px, costs=_zero_costs())
    assert set(ledger.positions.keys()) == {"A", "511010.SH"}
    assert ledger.positions["A"].shares == 6_000
    assert ledger.positions["511010.SH"].shares == 400
    assert ledger.cash == pytest.approx(0.0)

    # 12-04 恢复满仓：不再停泊，次日清仓国债 ETF 回满股票
    ledger.advance_day(
        "2026-12-04",
        open_row=px,
        close_row=px,
        costs=_zero_costs(),
        trigger_overlay=True,
        overlay_weight=1.0,
        extra_target_weights=None,
    )
    ledger.advance_day("2026-12-07", open_row=px, close_row=px, costs=_zero_costs())
    assert set(ledger.positions.keys()) == {"A"}
    assert ledger.positions["A"].shares == 10_000


def test_etf_codes_use_stamp_exempt_fee_rate():
    """停泊 ETF 使用独立免印花税单边费率，不按股票费率（含印花税）计费。"""
    from backtest.costs import default_costs

    strat = TopKLongOnly(k=1)
    ledger = PaperLedger(tier="test", initial_capital=100_000.0, lot_size=100)
    px = pd.Series({"A": 10.0, "511260.SH": 100.0})
    costs = default_costs()

    # 12-01 建仓：A 60% + 511260.SH 40%
    ledger.advance_day(
        "2026-12-01",
        open_row=px,
        close_row=px,
        costs=costs,
        trigger_rebalance=True,
        overlay_weight=0.6,
        signal_row=pd.Series({"A": 2.0}),
        strategy=strat,
        extra_target_weights={"511260.SH": 0.4},
        etf_codes={"511260.SH"},
        etf_cost_one_way=5e-4,
    )
    ledger.advance_day(
        "2026-12-02",
        open_row=px,
        close_row=px,
        costs=costs,
        etf_codes={"511260.SH"},
        etf_cost_one_way=5e-4,
    )
    etf_buy = [t for t in ledger.trades if t.code == "511260.SH"][0]
    stk_buy = [t for t in ledger.trades if t.code == "A"][0]
    # ETF 按单边 5bp 计费（400股×100元×0.0005 = 20元），远低于股票含印花税/滑点口径
    assert etf_buy.cost == pytest.approx(etf_buy.amount * 5e-4, rel=1e-6)
    assert stk_buy.cost / stk_buy.amount > 1e-3
