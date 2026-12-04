"""集中组合层变换（``research.focus_portfolio``）单测：面板版与单日版逐位一致 + dynA 校验。"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from research.focus_portfolio import (
    apply_focus_gates_and_tilt,
    apply_focus_gates_and_tilt_day,
)


def _sample_panels(n_days: int = 4, n_stocks: int = 40):
    rng = np.random.default_rng(7)
    idx = pd.date_range("2024-01-02", periods=n_days, freq="W-FRI")
    cols = [f"{i:06d}" for i in range(n_stocks)]
    sig = pd.DataFrame(rng.normal(size=(n_days, n_stocks)), index=idx, columns=cols)
    mcap = pd.DataFrame(rng.uniform(1e9, 1e11, size=(n_days, n_stocks)), index=idx, columns=cols)
    slow = pd.DataFrame(rng.normal(size=(n_days, n_stocks)), index=idx, columns=cols)
    return sig, mcap, slow


def test_panel_and_day_versions_match_bit_for_bit():
    sig, mcap, slow = _sample_panels()
    ov = pd.Series([1.0, 0.8, 0.6, 1.0], index=sig.index.to_period("W-FRI"))

    for dyn in (False, True):
        panel_out = apply_focus_gates_and_tilt(
            sig, mcap=mcap, slow_score=slow,
            drop_mcap_pct=0.05, drop_slow_pct=0.30,
            size_tilt=0.15, dynamic_size_tilt=dyn, overlay_weights=ov,
        )
        for i, d in enumerate(sig.index):
            day_out = apply_focus_gates_and_tilt_day(
                sig.loc[d], mcap=mcap.loc[d], slow_score=slow.loc[d],
                drop_mcap_pct=0.05, drop_slow_pct=0.30,
                size_tilt=0.15, dynamic_size_tilt=dyn, overlay_weight=float(ov.iloc[i]),
            )
            pd.testing.assert_series_equal(
                panel_out.loc[d].astype("float64"),
                day_out.astype("float64"),
                check_names=False, rtol=1e-5, atol=1e-5,
            )


def test_gates_drop_bottom_mcap_and_bottom_slow():
    codes = [f"{i:06d}" for i in range(100)]
    scores = pd.Series(np.linspace(1.0, 0.0, 100), index=codes)
    mcap = pd.Series(np.arange(1.0, 101.0), index=codes)       # 000000..000002 在后 3%
    slow = pd.Series(np.arange(100.0, 0.0, -1.0), index=codes) # 000071..000099 在后 30%

    out = apply_focus_gates_and_tilt_day(
        scores, mcap=mcap, slow_score=slow,
        drop_mcap_pct=0.03, drop_slow_pct=0.30, size_tilt=0.15,
    )
    # 000000/000001 (rank_pct 0.01/0.02 < 0.03) 必须被剔
    assert pd.isna(out["000000"]) and pd.isna(out["000001"])
    # 000099 (slow rank_pct 0.01 < 0.30) 必须被剔
    assert pd.isna(out["000099"])
    # 中间正常股保留
    assert pd.notna(out["000020"])


def test_dynamic_size_tilt_turns_off_tilt_on_hot_week():
    codes = [f"{i:06d}" for i in range(20)]
    scores = pd.Series(np.linspace(1.0, 0.0, 20), index=codes)
    mcap = pd.Series(np.linspace(100.0, 1.0, 20), index=codes)  # 高分是大盘，低分是小盘

    normal = apply_focus_gates_and_tilt_day(
        scores, mcap=mcap, drop_mcap_pct=0.0, drop_slow_pct=0.0,
        size_tilt=0.15, dynamic_size_tilt=True, overlay_weight=1.0,
    )
    hot = apply_focus_gates_and_tilt_day(
        scores, mcap=mcap, drop_mcap_pct=0.0, drop_slow_pct=0.0,
        size_tilt=0.15, dynamic_size_tilt=True, overlay_weight=0.80,
    )
    # 过热周 size_tilt 降为 0 ⇒ 退回纯信号百分位秩（大盘最高分 000000 排第一且等于 1.0）
    pd.testing.assert_series_equal(hot, scores.rank(pct=True))
    assert not np.allclose(normal.to_numpy(), hot.to_numpy())
