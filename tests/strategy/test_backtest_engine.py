"""
回测引擎测试
============

覆盖 VectorBacktest.run() 的 ``buyable_mask`` / ``sellable_mask`` 方向掩码：
不可买 → 不许加仓（新票落现金），不可卖 → 保持持仓（不得写成目标权重 0），
且不做多头重新归一化。不传掩码时行为与原有实现完全一致。
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from backtest.costs import ShortCostModel
from backtest.engine import VectorBacktest, _apply_tradability_constraints
from strategy.base import Strategy
from strategy.cross_section import TopKLongOnly, TopKLongShort


class EqualWeightTop2(Strategy):
    """测试用策略：等权做多因子值最大的 2 只。"""

    name = "equal_top2"

    def get_weights(self, factor_values: pd.Series) -> pd.Series:
        top = factor_values.sort_values(ascending=False).index[:2]
        return pd.Series(0.5, index=top)


class EqualWeightTop1(Strategy):
    """测试用策略：满仓做多因子值最大的 1 只。"""
    name = "equal_top1"

    def get_weights(self, factor_values: pd.Series) -> pd.Series:
        best = factor_values.sort_values(ascending=False).index[:1]
        return pd.Series(1.0, index=best)


@pytest.fixture
def small_panels():
    dates = pd.date_range("2024-01-01", periods=5, freq="D")
    codes = ["A", "B", "C"]
    factor_panel = pd.DataFrame(
        [[3, 2, 1], [3, 2, 1], [3, 2, 1], [3, 2, 1], [3, 2, 1]],
        index=dates, columns=codes, dtype=float,
    )
    returns_panel = pd.DataFrame(0.01, index=dates, columns=codes)
    return dates, codes, factor_panel, returns_panel


def test_blocked_sell_keeps_position():
    """卖不出（跌停/停牌）时目标不生效，持仓原样保留。"""
    target = np.array([0.5, 0.5, 0.0])
    current = np.array([0.5, 0.0, 0.0])
    out = _apply_tradability_constraints(
        target, current,
        buyable=np.array([True, True, True]),
        sellable=np.array([False, True, True]),
    )
    assert out[0] == pytest.approx(0.5)      # 想卖但卖不出 → 冻结
    assert out[1] == pytest.approx(0.5)      # 正常买入
    assert float(np.abs(out).sum()) == pytest.approx(1.0)


def test_blocked_buy_does_not_add():
    """买不进（涨停/停牌）时不许加仓；新票目标直接落空。"""
    target = np.array([0.4, 0.6])
    current = np.array([0.0, 0.0])
    out = _apply_tradability_constraints(
        target, current,
        buyable=np.array([False, True]),
        sellable=np.array([True, True]),
    )
    assert out[0] == pytest.approx(0.0)      # 买不进 → 不建仓
    assert out[1] == pytest.approx(0.6)      # 其余票**不归一化**，不补到 1.0


def test_no_renormalization_leaves_cash():
    """买不进留下的仓位保持现金，不得摊给其它票（旧实现会归一化到 1.0）。"""
    target = np.array([0.5, 0.5])
    current = np.zeros(2)
    out = _apply_tradability_constraints(
        target, current,
        buyable=np.array([True, False]),
        sellable=np.array([True, True]),
    )
    assert out[0] == pytest.approx(0.5)
    assert out[1] == pytest.approx(0.0)
    assert float(np.abs(out).sum()) == pytest.approx(0.5)   # 一半现金


def test_frozen_position_caps_gross_to_target():
    """卖不出导致总敞口超目标时，只缩减可减仓部分，冻结仓位不动。"""
    # 当前持有 A=0.5 卖不出；目标换成 B=C=0.5
    target = np.array([0.0, 0.5, 0.5])
    current = np.array([0.5, 0.0, 0.0])
    out = _apply_tradability_constraints(
        target, current,
        buyable=np.array([True, True, True]),
        sellable=np.array([False, True, True]),
    )
    assert out[0] == pytest.approx(0.5)      # A 冻结
    # 目标敞口 1.0，冻结 0.5 ⇒ B/C 只能共 0.5（各 0.25）
    assert out[1] == pytest.approx(0.25)
    assert out[2] == pytest.approx(0.25)
    assert float(np.abs(out).sum()) == pytest.approx(1.0)


def test_no_mask_is_identity():
    target = np.array([0.3, -0.2, 0.5])
    current = np.array([0.1, 0.0, 0.0])
    out = _apply_tradability_constraints(target, current, None, None)
    assert np.allclose(out, target)


def test_run_without_mask_matches_baseline(small_panels):
    dates, codes, factor_panel, returns_panel = small_panels
    bt = VectorBacktest(strategy=EqualWeightTop2(), rebalance_freq="D", initial_capital=1.0)
    result = bt.run(factor_panel, returns_panel)
    # A、B 权重各 0.5，C 始终 0
    assert (result.weights_history["C"] == 0).all()
    assert result.weights_history.loc[dates[0], "A"] == pytest.approx(0.5)


def test_run_does_not_liquidate_un_sellable_holding():
    """回归：当日卖不出的持仓不得被掩码强制卖出（旧实现会清零并重新归一化）。"""
    dates = pd.date_range("2024-01-01", periods=4, freq="D")
    codes = ["A", "B"]
    fp = pd.DataFrame([[3, 2]] * 4, index=dates, columns=codes, dtype=float)
    rp = pd.DataFrame(0.01, index=dates, columns=codes)
    mask = pd.DataFrame(True, index=dates, columns=codes)
    mask.loc[dates[2]:, "A"] = False          # A 从第 3 天起卖不出

    bt = VectorBacktest(strategy=EqualWeightTop1(), rebalance_freq="D",
                        initial_capital=1.0)
    res = bt.run(fp, rp, sellable_mask=mask)

    # A 是目标持仓，但即便策略想卖也不许卖 → 权重保持、换手为 0
    assert res.weights_history.loc[dates[2], "A"] == pytest.approx(1.0)
    assert res.turnover_series.loc[dates[2]] == pytest.approx(0.0)


def test_run_skips_un_buyable_candidate_for_next_rank():
    """买不进的最高分票不建仓，选股集合下沉到下一个可买标的。"""
    dates = pd.date_range("2024-01-01", periods=4, freq="D")
    codes = ["A", "B", "C"]
    fp = pd.DataFrame([[3, 2, 1], [3, 2, 1], [1, 2, 3], [1, 2, 3]],
                      index=dates, columns=codes, dtype=float)
    rp = pd.DataFrame(0.01, index=dates, columns=codes)
    buy = pd.DataFrame(True, index=dates, columns=codes)
    buy.loc[dates[2]:, "C"] = False           # 新贵 C 买不进

    bt = VectorBacktest(strategy=EqualWeightTop2(), rebalance_freq="D",
                        initial_capital=1.0)
    res = bt.run(fp, rp, buyable_mask=buy)

    # 第 3 天 C 被跳过，A/B 仍是前二 → 各 0.5；C 不建仓
    w = res.weights_history.loc[dates[2]]
    assert w["C"] == pytest.approx(0.0)
    assert w["A"] == pytest.approx(0.5)
    assert w["B"] == pytest.approx(0.5)


def test_transaction_costs_double_sided_and_zero_turnover():
    """交易成本应按双边（佣金/滑点）+ 单边卖出（印花税）计费，零换手零成本。

    回归 P0：早期实现佣金/滑点按单边、印花税按四分之一边（少算一倍），
    且零换手时仍按最低佣金扣费。
    """
    from backtest.costs import TransactionCosts

    c = TransactionCosts(commission_rate=0.0001, commission_min=5.0,
                         stamp_duty=0.001, slippage_bp=5.0)
    # 零换手 → 零成本
    assert c.calc(np.zeros(3), np.zeros(3), 0.0, 1_000_000.0) == 0.0

    # turnover=0.1 单边, capital=1e6 → 买入额=卖出额=1e5, 双边=2e5
    cost = c.calc(np.zeros(3), np.array([0.1, 0.0, 0.0]), 0.1, 1_000_000.0)
    expected_commission = max(2e5 * 0.0001, 5.0)   # 20
    expected_stamp = 1e5 * 0.001                    # 100
    expected_slip = 2e5 * 5.0 / 10000               # 10
    assert cost == pytest.approx(expected_commission + expected_stamp + expected_slip)


def test_daily_returns_net_of_cost():
    """daily_returns 应为净收益（扣成本），与 equity_curve 一致。

    回归 P0：早期实现 daily_returns 只存毛收益、成本仅从 capital 扣，
    导致 Sharpe / 年化 / 最大回撤系统性虚高。
    注：引擎对齐修复（2026-07-30）后，调仓日先建仓再赚当日收益，故首日
    既有建仓成本又有收益，净收益 = 毛收益(0.01) - 成本 < 0.01。
    """
    dates = pd.date_range("2024-01-01", periods=4, freq="D")
    codes = ["A", "B"]
    # 因子恒定 → 每个调仓日权重不变，仅首日建仓有换手有成本
    factor_panel = pd.DataFrame([[3, 2]] * 4, index=dates, columns=codes, dtype=float)
    returns_panel = pd.DataFrame(0.01, index=dates, columns=codes)

    bt = VectorBacktest(strategy=EqualWeightTop2(), rebalance_freq="D", initial_capital=1_000_000.0)
    res = bt.run(factor_panel, returns_panel)

    # 首日建仓产生成本 → 首日净收益低于毛收益 0.01（成本拖累）
    assert res.daily_returns.iloc[0] < 0.01
    # 之后权重不变 → 换手 0 → 无成本，净收益等于毛收益 0.01
    assert res.daily_returns.iloc[1] == pytest.approx(0.01)
    assert res.daily_returns.iloc[2] == pytest.approx(0.01)
    # equity_curve 与 daily_returns 自洽：(1+r).cumprod() ≈ equity
    recon = (1 + res.daily_returns).cumprod()
    assert np.allclose(recon.values, res.equity_curve.values, rtol=1e-6, atol=1e-9)


# ===========================================================================
# 空头腿成本（借券费 / 保证金占用）
# ===========================================================================
def _ls1_panels():
    """A 因子最高、B 最低 → TopKLongShort(k=1) 多 A 空 B，多空各 1 倍权重。"""
    dates = pd.date_range("2024-01-01", periods=4, freq="D")
    codes = ["A", "B"]
    factor_panel = pd.DataFrame([[3.0, 1.0]] * 4, index=dates, columns=codes)
    returns_panel = pd.DataFrame(0.01, index=dates, columns=codes)
    return dates, codes, factor_panel, returns_panel


def test_short_borrow_fee_charged_daily_and_net_of_cost():
    """多空策略空头腿按日计提借券费；净收益自洽；首日净收益低于毛收益（成本拖累）。

    回归：旧引擎只计交易成本，空头持仓的借券费被完全忽略 → 多空收益虚高。
    """
    dates, codes, fp, rp = _ls1_panels()
    bt = VectorBacktest(strategy=TopKLongShort(k=1), rebalance_freq="D",
                        initial_capital=1_000_000.0,
                        short_costs=ShortCostModel(borrow_rate=0.08, margin_ratio=1.0))
    res = bt.run(fp, rp)

    # 每日借券费非零（空头 1 倍名义持续持有）
    assert (res.borrow_fee_series > 0).all()
    # 毛收益 = 1.0×0.01 + (-1.0)×0.01 = 0 → 首日净收益为负（交易成本 + 借券费拖累）
    assert res.daily_returns.iloc[0] < 0
    # 净收益与净值自洽（daily_returns 已是扣借券费后的净收益）
    recon = (1 + res.daily_returns).cumprod()
    assert np.allclose(recon.values, res.equity_curve.values, rtol=1e-6, atol=1e-9)
    # metrics 并入敞口/借券费指标（每日实际敞口口径：全年多空各 1 倍 → 敞口 1.0、占用 2.0）
    m = res.metrics()
    assert m["avg_short_exposure"] == pytest.approx(1.0)
    assert m["avg_margin_usage"] == pytest.approx(2.0)
    assert m["borrow_fee_total"] == pytest.approx(res.borrow_fee_series.sum())
    assert m["borrow_fee_drag_annual"] > 0


def test_borrow_fee_amount_daily_accrual():
    """借券费金额 = 空头名义(1.0) × 当日资金 × 年化费率/252；非调仓日无交易成本干扰。"""
    dates, codes, fp, rp = _ls1_panels()
    bt = VectorBacktest(strategy=TopKLongShort(k=1), rebalance_freq="M",  # 月调仓：仅首日换手
                        initial_capital=1_000_000.0,
                        short_costs=ShortCostModel(borrow_rate=0.08, margin_ratio=1.0))
    res = bt.run(fp, rp)
    fee1 = res.borrow_fee_series.iloc[1]
    capital_after_day0 = res.equity_curve.iloc[0] * 1_000_000.0
    assert fee1 == pytest.approx(capital_after_day0 * 0.08 / 252)


def test_no_borrow_fee_for_long_only():
    """纯多头无空头 → 借券费恒为 0，保证金占用 = 1 倍。"""
    dates, codes, fp, rp = _ls1_panels()
    bt = VectorBacktest(strategy=TopKLongOnly(k=1), rebalance_freq="D",
                        short_costs=ShortCostModel(borrow_rate=0.08, margin_ratio=1.0))
    res = bt.run(fp, rp)
    assert (res.borrow_fee_series == 0).all()
    assert res.margin_usage_series.iloc[0] == pytest.approx(1.0)


def test_margin_usage_reports_two_x_for_long_short():
    """多空各满仓 1 倍 → 保证金占用 = 1 + 1×保证金比例(1.0) = 2（隐含 2 倍资金需求）。"""
    dates, codes, fp, rp = _ls1_panels()
    bt = VectorBacktest(strategy=TopKLongShort(k=1), rebalance_freq="D",
                        short_costs=ShortCostModel(borrow_rate=0.08, margin_ratio=1.0))
    res = bt.run(fp, rp)
    assert res.margin_usage_series.iloc[0] == pytest.approx(2.0)
    assert res.metrics()["max_margin_usage"] == pytest.approx(2.0)


def test_deleverage_caps_margin_usage_at_one():
    """1 倍资金约束：原权重 [1, -1]（保证金需求 2）→ 缩放为 [0.5, -0.5]，占用 ≤ 1。"""
    dates, codes, fp, rp = _ls1_panels()
    bt = VectorBacktest(strategy=TopKLongShort(k=1), rebalance_freq="D",
                        short_costs=ShortCostModel(borrow_rate=0.08, margin_ratio=1.0),
                        deleverage=True)
    res = bt.run(fp, rp)
    assert res.weights_history.iloc[0]["A"] == pytest.approx(0.5)
    assert res.weights_history.iloc[0]["B"] == pytest.approx(-0.5)
    assert res.margin_usage_series.iloc[0] == pytest.approx(1.0)
    assert (res.margin_usage_series <= 1.0 + 1e-9).all()


def test_short_costs_disabled_matches_old_behavior():
    """borrow_rate=0（或显式关闭）→ 借券费恒 0，与旧口径一致。"""
    dates, codes, fp, rp = _ls1_panels()
    bt = VectorBacktest(strategy=TopKLongShort(k=1), rebalance_freq="D",
                        short_costs=ShortCostModel(borrow_rate=0.0))
    res = bt.run(fp, rp)
    assert (res.borrow_fee_series == 0).all()
    assert res.metrics().get("borrow_fee_total", 0.0) == 0.0


# ===========================================================================
# 回归测试（2026-08-27 引擎修复）：h>1 区间结算 / avg_turnover / 口径守卫
# ===========================================================================

class _BuyAndHoldA(Strategy):
    """恒定满仓 A（用于对账的确定性策略）。"""

    name = "hold_a"

    def get_weights(self, factor_values: pd.Series) -> pd.Series:
        return pd.Series(1.0, index=["A"])


def _zero_costs():
    from backtest.costs import TransactionCosts
    return TransactionCosts(commission_rate=0, commission_min=0,
                            stamp_duty=0, slippage_bp=0)


def test_h1_accounting_matches_manual_compound():
    """h=1 主路径：无成本下净值必须精确等于手工逐日复利。"""
    dates = pd.bdate_range("2024-01-01", periods=10)
    rp = pd.DataFrame({"A": [0.01] * 10}, index=dates)
    fp = pd.DataFrame({"A": [1.0] * 10}, index=dates)
    bt = VectorBacktest(_BuyAndHoldA(), rebalance_freq="M",
                        costs=_zero_costs(),
                        short_costs=ShortCostModel(borrow_rate=0))
    res = bt.run(fp, rp, horizon=1)
    # 首日建仓，自次日起赚 9 天
    expected = 1.01 ** 9 - 1
    assert res.equity_curve.iloc[-1] - 1 == pytest.approx(expected)


def test_hGreaterThan1_settles_every_day_not_only_rebalance_day():
    """BUG-1 回归：h>1 时区间内每个交易日都必须有均摊复利收益。

    修复前只在调仓日乘一次 (1+seg)^(1/span)，区间中间日收益为 0，
    长持有期净值被压缩成近似持平。
    """
    dates = pd.bdate_range("2024-01-01", periods=15)
    rp = pd.DataFrame({"A": [0.02] * 15}, index=dates)
    fwd5 = (1 + rp).rolling(5).apply(np.prod, raw=True).shift(-5) - 1
    fp = pd.DataFrame({"A": [1.0] * 15}, index=dates)
    rb = set(dates[::5])  # 每 5 天调仓，跨度恰为 horizon
    bt = VectorBacktest(_BuyAndHoldA(), rebalance_freq="M",
                        costs=_zero_costs(),
                        short_costs=ShortCostModel(borrow_rate=0))
    res = bt.run(fp, fwd5, horizon=5, rebalance_days=rb)

    # 完整区间（前两段）内每日收益都应等于段收益的几何日均摊 ≈ 每日 2%
    active_days = res.daily_returns.iloc[:10]
    assert (active_days.abs() > 1e-9).all(), "h>1 区间中间日不应出现零收益"
    daily_equiv = (1.02 ** 5) ** (1 / 5) - 1
    assert active_days.iloc[0] == pytest.approx(daily_equiv, abs=1e-9)

    # 全程复利精确等于手工：3 个完整结算段 × (1+seg)^...；尾段因 forward
    # 值缺失（数据截断）不产生收益——前 10 天 = 2 个完整段的逐日摊派
    expected = ((1.02 ** 5) ** (10 / 5))  # 两段每段 5 日、每日均摊后复合
    assert res.equity_curve.iloc[9] == pytest.approx(expected, rel=1e-9)


def test_avg_turnover_uses_rebalance_events_not_weight_diff():
    """BUG-2 回归：avg_turnover 必须按调仓事件平均，不被非调仓日稀释。

    月频 2 个月：建仓（0.5）+ 第二月调仓换手 0 → 平均 0.25。
    修复前 weights_history 只有调仓行有值，diff 口径被 43 行零稀释。
    """
    dates = pd.bdate_range("2024-01-01", "2024-02-28")
    rp = pd.DataFrame({"A": [0.01] * len(dates)}, index=dates)
    fp = pd.DataFrame({"A": [1.0] * len(dates)}, index=dates)
    bt = VectorBacktest(_BuyAndHoldA(), rebalance_freq="M",
                        costs=_zero_costs(),
                        short_costs=ShortCostModel(borrow_rate=0))
    res = bt.run(fp, rp, horizon=1)
    m = res.metrics()
    assert m["avg_turnover"] == pytest.approx(0.25)


def test_weights_history_records_daily_positions():
    """weights_history 现在每日记录真实持仓（非调仓日不再是假 0）。"""
    dates = pd.bdate_range("2024-01-01", periods=6)
    rp = pd.DataFrame({"A": [0.01] * 6}, index=dates)
    fp = pd.DataFrame({"A": [1.0] * 6}, index=dates)
    bt = VectorBacktest(_BuyAndHoldA(), rebalance_freq="M",
                        costs=_zero_costs(),
                        short_costs=ShortCostModel(borrow_rate=0))
    res = bt.run(fp, rp, horizon=1)
    # day0 收盘建仓起每天都应持有 A
    assert (res.weights_history["A"] == 1.0).all()


def test_h1_shifted_panel_is_rejected():
    """BUG-3 回归：h=1 传 shift(-1) 前视面板必须报错。"""
    dates = pd.bdate_range("2024-01-01", periods=30)
    rp = pd.DataFrame({"A": [0.01] * 30}, index=dates)
    fp = pd.DataFrame({"A": [1.0] * 30}, index=dates)
    bt = VectorBacktest(_BuyAndHoldA(), rebalance_freq="M",
                        costs=_zero_costs(),
                        short_costs=ShortCostModel(borrow_rate=0))
    with pytest.raises(ValueError, match="错位一天"):
        bt.run(fp, rp.shift(-1), horizon=1)


def test_h1_plain_panel_passes_guard():
    """未 shift 的正常 pct_change 面板不应被口径守卫误伤。"""
    dates = pd.bdate_range("2024-01-01", periods=30)
    rp = pd.DataFrame({"A": [0.01] * 30}, index=dates)
    fp = pd.DataFrame({"A": [1.0] * 30}, index=dates)
    bt = VectorBacktest(_BuyAndHoldA(), rebalance_freq="M",
                        costs=_zero_costs(),
                        short_costs=ShortCostModel(borrow_rate=0))
    bt.run(fp, rp, horizon=1)  # 不抛错即通过


def test_hGreater1_horizon_shorter_than_interval_still_raises():
    """既有守卫保持：h>1 且调仓区间跨度 < horizon 必须拦截重复结算。"""
    dates = pd.bdate_range("2024-01-01", periods=10)
    rp = pd.DataFrame({"A": [0.02] * 10}, index=dates)
    fwd5 = (1 + rp).rolling(5).apply(np.prod, raw=True).shift(-5) - 1
    fp = pd.DataFrame({"A": [1.0] * 10}, index=dates)
    bt = VectorBacktest(_BuyAndHoldA(), rebalance_freq="D",
                        costs=_zero_costs(),
                        short_costs=ShortCostModel(borrow_rate=0))
    with pytest.raises(ValueError, match="跨度"):
        bt.run(fp, fwd5, horizon=5)  # D 频跨度 1 < 5


def _last_day_panels():
    """末日恰为调仓日的最小面板（A 先强后弱，末日换到 B）。"""
    dates = pd.bdate_range("2024-01-01", periods=6)
    fp = pd.DataFrame({"A": [3, 3, 3, 3, 3, 1], "B": [1, 1, 1, 1, 1, 3],
                       "C": [0, 0, 0, 0, 0, 0]}, index=dates, dtype=float)
    rp = pd.DataFrame(0.01, index=dates, columns=["A", "B", "C"])
    return dates, fp, rp


def test_last_day_rebalance_skipped_by_default():
    """默认口径：末日调仓跳过（回测里新权重没有后续收益可检验）。"""
    dates, fp, rp = _last_day_panels()
    bt = VectorBacktest(EqualWeightTop1(), rebalance_freq="M",
                        costs=_zero_costs(), short_costs=ShortCostModel(borrow_rate=0))
    res = bt.run(fp, rp, rebalance_days={dates[-1]})
    assert res.turnover_series.dropna().empty
    assert float(res.weights_history.loc[dates[-1], "B"]) == 0.0


def test_allow_last_rebalance_fills_end_of_window_snapshot():
    """纸面账户口径：末日调仓必须落地，否则账户永远停在上一期。

    2026-12-06 事故：月频 K8 的 12-04 调仓被末日规则静默跳过，页面整月显示
    11-03 建仓。这里锁住开关的行为：末行权重换成新目标、换手与成本照常记账。
    """
    dates, fp, rp = _last_day_panels()
    bt = VectorBacktest(EqualWeightTop1(), rebalance_freq="M",
                        costs=_zero_costs(), short_costs=ShortCostModel(borrow_rate=0))
    # 倒数第三个交易日建 A，末日换 B
    res = bt.run(fp, rp, rebalance_days={dates[-3], dates[-1]},
                 allow_last_rebalance=True)
    assert float(res.weights_history.loc[dates[-1], "B"]) == pytest.approx(1.0)
    assert float(res.weights_history.loc[dates[-1], "A"]) == pytest.approx(0.0)
    assert float(res.turnover_series.loc[dates[-1]]) == pytest.approx(1.0)
    # 全仓 A→B 的当日：旧权重 A 赚 1%（无执行价拆分面板时走收盘口径）
    assert res.daily_returns.iloc[-1] == pytest.approx(0.01)
    assert float(res.weights_history.loc[dates[-1]].sum()) == pytest.approx(1.0)
