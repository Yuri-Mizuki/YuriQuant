"""次日执行价模式单测：build_execution_split + 引擎 execution_split 结算。"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from backtest.costs import TransactionCosts
from backtest.engine import VectorBacktest, build_execution_split
from strategy.cross_section import TopFracLongOnly

ZERO_COSTS = TransactionCosts(commission_rate=0.0, stamp_duty=0.0, slippage_bp=0.0, commission_min=0.0)  # 含最低佣金一并置零


def _panels():
    """3 只股票 × 4 天的手工价量面板（open/close），便于手算校验。"""
    days = pd.to_datetime(["2024-01-02", "2024-01-03", "2024-01-04", "2024-01-05"])
    cols = ["A", "B", "C"]
    close = pd.DataFrame(
        [[10.0, 20.0, 30.0], [11.0, 19.0, 33.0],
         [12.0, 18.0, 36.0], [11.0, 21.0, 34.0]],
        index=days, columns=cols)
    open_ = pd.DataFrame(
        [[10.0, 20.0, 30.0], [10.5, 20.5, 31.0],
         [11.5, 19.5, 34.0], [12.0, 20.0, 35.0]],
        index=days, columns=cols)
    return close, open_


def test_build_execution_split_values():
    close, open_ = _panels()
    rb = {pd.Timestamp("2024-01-02")}          # 信号日 01-02，执行日 01-03
    on, idr = build_execution_split(open_, close, rb)
    # 执行日 01-03：隔夜 = O/C(-1)-1 = 10.5/10-1；日内 = C/O-1 = 11/10.5-1
    assert on.loc["2024-01-03", "A"] == pytest.approx(10.5 / 10.0 - 1)
    assert idr.loc["2024-01-03", "A"] == pytest.approx(11.0 / 10.5 - 1)
    # 非执行日：隔夜 = cc，日内 = 0
    assert on.loc["2024-01-04", "A"] == pytest.approx(12.0 / 11.0 - 1)
    assert idr.loc["2024-01-04", "A"] == 0.0
    # 调仓日当天（01-02）不受影响：隔夜 = NaN（首日）
    assert pd.isna(on.loc["2024-01-02", "A"])


def test_engine_next_open_matches_manual():
    """正确配方：信号 shift(1) + 调仓日=执行日。手算对账。"""
    close, open_ = _panels()
    signal = pd.DataFrame({"A": [1.0, np.nan, np.nan, np.nan],
                           "B": [np.nan] * 4, "C": [np.nan] * 4},
                          index=close.index)
    # 信号 01-02 收盘产生 → shift(1) 后在 01-03（执行日）生效
    sig_lag = signal.shift(1)
    exec_day = pd.Timestamp("2024-01-03")
    rb = {exec_day}
    on, idr = build_execution_split(open_, close, {pd.Timestamp("2024-01-02")})

    bt = VectorBacktest(strategy=TopFracLongOnly(frac=1.0, weight_mode="equal"),
                        rebalance_freq="M", initial_capital=1_000_000.0,
                        costs=ZERO_COSTS)
    res = bt.run(sig_lag, close / close.shift(1) - 1.0, horizon=1,
                 rebalance_days=rb, check_convention=False,
                 execution_split=(on, idr))
    eq = res.equity_curve
    # 01-02: 未执行（信号次日生效）→ 空仓
    assert eq.loc["2024-01-02"] == pytest.approx(1.0)
    # 01-03: 开盘 1.0 全仓 A（fill=开盘价 10.5）→ 日内 11/10.5-1
    assert eq.loc["2024-01-03"] == pytest.approx(11.0 / 10.5)
    # 01-04: 收盘持有 12/11
    assert eq.loc["2024-01-04"] == pytest.approx(12.0 / 10.5)
    # 01-05: 11（回吐 01-04 的涨幅）
    assert eq.loc["2024-01-05"] == pytest.approx(11.0 / 10.5)


def test_engine_next_open_vs_close_fill_gap_priced_in():
    """开盘买入价高于信号收盘价时，隔夜缺口被如实计入（对比收盘成交口径）。"""
    close, open_ = _panels()
    signal = pd.DataFrame({"A": [1.0, np.nan, np.nan, np.nan],
                           "B": [np.nan] * 4, "C": [np.nan] * 4},
                          index=close.index)
    rb_signal = {pd.Timestamp("2024-01-02")}
    on, idr = build_execution_split(open_, close, rb_signal)

    # T 收盘成交：01-02 收盘以 10.0 买入 → 01-03 净值 = 11/10
    bt_close = VectorBacktest(strategy=TopFracLongOnly(frac=1.0, weight_mode="equal"),
                              rebalance_freq="M", initial_capital=1.0, costs=ZERO_COSTS)
    r_close = bt_close.run(signal, close / close.shift(1) - 1.0, horizon=1,
                           rebalance_days=rb_signal, check_convention=False)
    # T+1 开盘成交：01-03 以开盘价 10.5 买入 → 净值 = 11/10.5
    bt_open = VectorBacktest(strategy=TopFracLongOnly(frac=1.0, weight_mode="equal"),
                             rebalance_freq="M", initial_capital=1.0, costs=ZERO_COSTS)
    r_open = bt_open.run(signal.shift(1), close / close.shift(1) - 1.0, horizon=1,
                         rebalance_days={pd.Timestamp("2024-01-03")},
                         check_convention=False,
                         execution_split=(on, idr))
    c_close = r_close.equity_curve.loc["2024-01-03"]
    c_open = r_open.equity_curve.loc["2024-01-03"]
    assert c_close == pytest.approx(11.0 / 10.0)          # 收盘成交：赚满 10→11
    assert c_open == pytest.approx(11.0 / 10.5)           # 开盘成交：缺口 10→10.5 未吃，
                                                          # 只赚开盘 10.5→收盘 11 的日内段
    assert c_open < c_close                               # 隔夜缺口被计入


def test_execution_split_rejects_horizon_gt1():
    days = pd.to_datetime([f"2024-01-{d:02d}" for d in range(2, 13)])   # 10 个交易日
    close = pd.DataFrame(100.0, index=days, columns=["A", "B"])
    open_ = close.copy()
    signal = pd.DataFrame(1.0, index=days, columns=["A", "B"])
    on, idr = build_execution_split(open_, close, {days[0]})
    bt = VectorBacktest(strategy=TopFracLongOnly(frac=1.0, weight_mode="equal"),
                        rebalance_freq="M", initial_capital=1.0, costs=ZERO_COSTS)
    with pytest.raises(NotImplementedError, match="仅支持 horizon=1"):
        bt.run(signal, close / close.shift(1) - 1.0, horizon=5,
               rebalance_days={days[0]}, check_convention=False,
               execution_split=(on, idr))


# ---------------------------------------------------------------------------
# 适配层配对守卫（2026-10-19 审计 P0-1）
# ---------------------------------------------------------------------------
def test_caliber_run_once_buys_at_next_open():
    """caliber 适配层：build 收信号日 T、run 收执行日 E=T+1，成交价必须生效。

    回归背景：2026-10-19 审计发现 9 处调用把「执行日 E」同时传给
    ``build_execution_split``，fill 被写到 E+1，open 臂退化为 T+1 收盘成交。
    本测试直接驱动 ``caliber.run_once``（白盒口径对拍），
    断言执行日净值 = Close(E)/Fill(E)，而不是 1.0 或 Close(E)/Close(T)。
    """
    import pandas as pd

    from backtest.costs import TransactionCosts
    from backtest.engine import VectorBacktest
    from scripts.evaluation import caliber

    close, open_ = _panels()
    days = close.index
    pred = pd.DataFrame({"A": [1.0, np.nan, np.nan, np.nan],
                         "B": [np.nan] * 4, "C": [np.nan] * 4}, index=days)
    mask = pd.DataFrame(True, index=days, columns=close.columns)
    fwd = close.pct_change(fill_method=None)
    ones = pd.DataFrame(1.0, index=days, columns=close.columns)
    ctx = caliber.CaliberContext(
        window="prod", signal="test", begin=str(days[0].date()),
        pred=pred, close=close, fwd=fwd, mask=mask, mask_same_day=mask,
        amt=ones, vol60=ones,
        ret_hist=fwd, fingerprint="unit-test", execution="open", fill=open_)
    bt = VectorBacktest(strategy=TopFracLongOnly(frac=1.0, weight_mode="equal"),
                        rebalance_freq="M", initial_capital=1.0,
                        costs=TransactionCosts(commission_rate=0.0,
                                               stamp_duty=0.0,
                                               slippage_bp=0.0,
                                               commission_min=0.0))
    eq = caliber.run_once(bt, ctx, "open").equity_curve
    # 信号 T=01-02 → 执行日 E=01-03 以开盘 10.5 买入：净值 = 11/10.5
    assert eq.loc[days[0]] == pytest.approx(1.0)
    assert eq.loc[days[1]] == pytest.approx(11.0 / 10.5)
    assert eq.loc[days[2]] == pytest.approx(12.0 / 10.5)


def test_run_once_close_uses_same_day_mask():
    """close 路径必须用 ``mask_same_day``。

    ``mask[T]``（T+1 口径）要求「T+1 也可交易」，用它做 T 日收盘成交 = 拿未来
    状态剔股。构造：A 在 day0 可交易、day1 不可交易（mask_t1[day0]=False）；
    同日掩码 day0=True。若用错掩码，day0 不会建仓 ⇒ 净值停在 1.0。
    """
    import pandas as pd

    from backtest.costs import TransactionCosts
    from backtest.engine import VectorBacktest
    from scripts.evaluation import caliber

    days = pd.bdate_range("2024-01-01", periods=3)
    close = pd.DataFrame({"A": [10.0, 11.0, 11.0]}, index=days)
    fwd = close.pct_change(fill_method=None).fillna(0.0)
    pred = pd.DataFrame({"A": [1.0, 1.0, 1.0]}, index=days)
    mask_t1 = pd.DataFrame({"A": [False, True, True]}, index=days)
    mask_same = pd.DataFrame({"A": [True, True, True]}, index=days)
    ones = pd.DataFrame(1.0, index=days, columns=close.columns)
    ctx = caliber.CaliberContext(
        window="prod", signal="test", begin=str(days[0].date()),
        pred=pred, close=close, fwd=fwd, mask=mask_t1, mask_same_day=mask_same,
        amt=ones, vol60=ones, ret_hist=fwd, fingerprint="unit-test",
        execution="close", fill=None)
    bt = VectorBacktest(strategy=TopFracLongOnly(frac=1.0, weight_mode="equal"),
                        rebalance_freq="M", initial_capital=1.0,
                        costs=TransactionCosts(commission_rate=0.0,
                                               stamp_duty=0.0,
                                               slippage_bp=0.0,
                                               commission_min=0.0))
    eq = caliber.run_once(bt, ctx, "close").equity_curve
    assert eq.loc[days[1]] == pytest.approx(1.1)


def test_all_build_execution_split_callers_pass_signal_days():
    """静态守卫：调用 ``build_execution_split`` 时不得传「执行日」集合。

    审计 P0-1 的根因是 9 个调用都把 ``rb_exec``（E）传进 build。这里用 AST
    扫描全部入库调用，要求最后一个位置参数名不含 ``exec``（约定：
    ``rb_signal`` / ``signal_days`` / 字面量信号日集合）。
    """
    import ast
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    bad: list[str] = []
    for p in sorted((root / "scripts").rglob("*.py")):
        src = p.read_text(encoding="utf-8")
        if "build_execution_split(" not in src:
            continue
        tree = ast.parse(src)
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            fn = node.func
            name = fn.attr if isinstance(fn, ast.Attribute) else getattr(fn, "id", "")
            if name != "build_execution_split" or not node.args:
                continue
            arg = ast.get_source_segment(src, node.args[-1]) or ""
            if "exec" in arg:
                bad.append(f"{p.relative_to(root)}:{node.lineno} -> {arg}")
    assert not bad, "build_execution_split 收到执行日集合（应传信号日 T）:\n" + "\n".join(bad)
