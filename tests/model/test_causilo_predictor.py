"""CausiloPredictor 与 ICL 分层 context 抽样单测。"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from model.predictor import (
    PREDICTORS,
    CausiloPredictor,
    _stratified_context_sample,
)


def _panels(days: int = 30, codes: int = 20, seed: int = 0):
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2025-01-01", periods=days)
    cols = [f"c{i:03d}" for i in range(codes)]
    feats = {
        "f1": pd.DataFrame(rng.normal(size=(days, codes)), index=dates, columns=cols),
        "f2": pd.DataFrame(rng.normal(size=(days, codes)), index=dates, columns=cols),
    }
    y = pd.DataFrame(
        0.8 * feats["f1"].values + rng.normal(scale=0.2, size=(days, codes)),
        index=dates, columns=cols)
    return feats, y, dates, cols


def test_registered_in_predictors():
    assert PREDICTORS["causilo"] is CausiloPredictor


def test_stratified_sample_covers_all_days():
    """20k 上限下应按日分层，而不是只取最近几天。"""
    dates = np.repeat(np.arange(60), 30)
    X = np.column_stack([dates, np.zeros(len(dates))])
    y = np.arange(len(dates), dtype=float)
    Xs, ys = _stratified_context_sample(X, y, dates, 600, seed=42)
    assert Xs.shape[0] == ys.shape[0] == 600
    assert len(np.unique(Xs[:, 0])) == 60


def test_stratified_sample_fewer_than_days():
    """max_samples < 日数时，随机保留 max_samples 个交易日、每日 1 行。"""
    dates = np.repeat(np.arange(60), 30)
    X = np.column_stack([dates, np.zeros(len(dates))])
    y = np.arange(len(dates), dtype=float)
    Xs, _ = _stratified_context_sample(X, y, dates, 10, seed=42)
    assert Xs.shape[0] == 10
    assert len(np.unique(Xs[:, 0])) == 10


def test_fit_predict_recovers_signal():
    pytest.importorskip("causilo", reason="causilo 未安装")
    feats, y, dates, cols = _panels()
    m = CausiloPredictor(max_context_samples=300, device="cpu",
                         n_estimators=1, chunk_size=200)
    m.fit(feats, y)
    pred = m.predict(feats)
    assert pred.shape == (len(dates), len(cols))
    from research.factor_analysis import calc_ic_series
    ic = calc_ic_series(pred, y).dropna()
    assert float(ic.mean()) > 0.3
    assert m.n_samples_ <= 300
