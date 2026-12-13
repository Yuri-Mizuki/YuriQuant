"""过热降仓 overlay（``research.topping_overlay``）单元测试。"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from research.topping_overlay import (
    apply_cash_park,
    cash_park_spec,
    live_weight,
    overlay_spec,
    park_weights_at,
    raw_target_weights,
    weights_from_styles,
)


def _synth_styles(n: int = 40) -> pd.DataFrame:
    idx = pd.date_range("2020-01-03", periods=n, freq="W-FRI")
    base = np.linspace(0.0, 0.01, n)
    return pd.DataFrame(
        {
            "liquidity": base,
            "nl_size": np.zeros(n),
            "momentum": np.zeros(n),
            "beta": np.zeros(n),
        },
        index=idx,
    )


def test_binary_mode_when_extreme_weight_absent():
    styles = _synth_styles(40)
    spec = {
        "trigger_styles": ["liquidity", "nl_size", "momentum", "beta"],
        "quantile": 0.90,
        "weight": 0.80,
    }
    raw = raw_target_weights(styles, spec, lookback=4, min_periods=10)
    # 单调递增 ⇒ 扩张分位恒为 1.0 > 0.90，但未设 extreme_weight 时只降到 0.80
    assert set(raw.iloc[15:].unique()) == {0.80}
    w = weights_from_styles(styles, spec, lookback=4, min_periods=10)
    assert w.iloc[0] == 1.0
    # 严格 PIT 移位：t 期结果由 t-1 期决定
    pd.testing.assert_series_equal(w.iloc[1:], raw.iloc[:-1].set_axis(w.index[1:]))


def test_tiered_mode_triggers_80_and_60():
    idx = pd.date_range("2020-01-03", periods=35, freq="W-FRI")
    rng = np.random.default_rng(42)
    styles = pd.DataFrame(
        {
            "liquidity": rng.normal(0.0, 0.01, len(idx)),
            "nl_size": rng.normal(0.0, 0.01, len(idx)),
            "momentum": rng.normal(0.0, 0.01, len(idx)),
            "beta": rng.normal(0.0, 0.01, len(idx)),
        },
        index=idx,
    )
    # 构造两个明确极端事件：单风格拉满(>0.95) → 0.60；双风格拉高(>0.90) → 0.60
    styles.iloc[25, 0] = 0.50
    styles.iloc[30, 1] = 0.50
    styles.iloc[30, 2] = 0.50

    spec = {
        "trigger_styles": ["liquidity", "nl_size", "momentum", "beta"],
        "quantile": 0.90,
        "weight": 0.80,
        "extreme_quantile": 0.95,
        "extreme_min_styles": 2,
        "extreme_weight": 0.60,
    }
    raw = raw_target_weights(styles, spec, lookback=2, min_periods=10)
    assert raw.iloc[25] == pytest.approx(0.60)
    assert raw.iloc[30] == pytest.approx(0.60)

    w = weights_from_styles(styles, spec, lookback=2, min_periods=10)
    # 严格 PIT：第 25 期末过热 ⇒ 第 26 期生效
    assert w.iloc[26] == pytest.approx(0.60)
    assert w.iloc[31] == pytest.approx(0.60)


def test_live_weight_handles_friday_close_to_next_monday(monkeypatch):
    styles = _synth_styles(40)
    spec = {
        "freq": "W",
        "trigger_styles": ["liquidity", "nl_size", "momentum", "beta"],
        "lookback_months": 1,   # ~4 weeks
        "min_periods": 3,       # ~13 weeks
        "quantile": 0.90,
        "weight": 0.80,
        "extreme_quantile": 0.95,
        "extreme_min_styles": 2,
        "extreme_weight": 0.60,
    }
    monkeypatch.setattr("research.topping_overlay.overlay_spec", lambda _id="topping-guard": spec)
    monkeypatch.setattr("research.topping_overlay.style_weekly", lambda: styles)

    last_fri = styles.index[-1]
    next_mon = last_fri + pd.Timedelta(days=3)
    w, per = live_weight(next_mon)
    assert w == pytest.approx(0.60)
    assert per == next_mon.to_period("W-FRI")


def test_registered_topping_guard_has_tiered_params():
    spec = overlay_spec("topping-guard")
    assert spec["weight"] == pytest.approx(0.80)
    assert spec["extreme_weight"] == pytest.approx(0.60)
    assert spec["extreme_quantile"] == pytest.approx(0.95)
    assert spec["extreme_min_styles"] == 2
    cp = cash_park_spec("topping-guard")
    assert cp is not None
    assert cp["mode"] == "bond_10y"
    assert cp["bond_code"] == "511260.SH"


def test_park_weights_and_apply_cash_park_pit(monkeypatch):
    """黄金上穿/下穿均线切换 50/50 债金 vs 100% 国债，且严格 PIT（T-1 判定 T 开盘执行）。"""
    from backtest.engine import BacktestResult

    idx = pd.bdate_range("2025-01-01", periods=10)
    # 构造 10 天 ETF 价格：黄金前 5 天下跌（< MA3），后 5 天上涨（> MA3）
    bond = pd.Series(100.0 * (1.001 ** np.arange(10)), index=idx)
    gold = pd.Series([100, 99, 98, 97, 96, 102, 105, 108, 110, 112], index=idx, dtype=float)
    etf_close = pd.DataFrame({"BOND": bond, "GOLD": gold}, index=idx)
    etf_open = etf_close.copy()

    spec = {
        "freq": "W",
        "cash_park": {
            "mode": "def_bond_gold",
            "bond_code": "BOND",
            "gold_code": "GOLD",
            "gold_ma": 3,
            "etf_cost_bp": 5.0,
        },
    }
    w_weekly = pd.Series(0.60, index=idx.to_period("W-FRI").unique())
    monkeypatch.setattr("research.topping_overlay.overlay_spec", lambda _id="topping-guard": spec)
    monkeypatch.setattr("research.topping_overlay.weekly_weights", lambda _id="topping-guard": w_weekly)

    # 满仓不停泊
    assert park_weights_at(idx[4], 1.0, etf_close=etf_close) == {}
    # 第 5 天（idx[4]）黄金 < MA3 → 全配国债 0.40
    assert park_weights_at(idx[4], 0.60, etf_close=etf_close) == {"BOND": pytest.approx(0.40)}
    # 第 7 天（idx[6]）黄金 > MA3 → 债金各半 0.20 / 0.20
    assert park_weights_at(idx[6], 0.60, etf_close=etf_close) == {
        "BOND": pytest.approx(0.20),
        "GOLD": pytest.approx(0.20),
    }

    dr0 = pd.Series(0.0, index=idx)
    res0 = BacktestResult(
        daily_returns=dr0,
        weights_history=pd.DataFrame(index=idx),
        equity_curve=pd.Series(1000.0, index=idx),
        turnover_series=pd.Series(0.0, index=idx),
        cost_series=pd.Series(0.0, index=idx),
    )
    res1 = apply_cash_park(res0, "topping-guard", etf_open=etf_open, etf_close=etf_close)
    # 停泊腿整体正收益且扣除了换仓 ETF 成本
    assert float(res1.equity_curve.iloc[-1]) > 1000.0
    assert float(res1.cost_series.sum()) > 0.0
