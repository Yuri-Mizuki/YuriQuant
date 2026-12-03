"""精简监控层单测：因子健康指标 / 告警规则 / JSON 巡检 / 生产实盘 IC 与前端载荷。"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from monitoring.alerts import attach_alerts, evaluate_alerts, rollup_status
from monitoring.metrics import (
    MonitorMetrics,
    compute_factor_metrics,
    data_lag_days,
    load_close_panel,
    load_style_covariates,
    load_trading_calendar,
    quantile_monotonicity,
)
from monitoring.production_ic import (
    MIN_SAMPLES,
    build_production_ic_payload,
    compute_metrics,
    daily_rank_ic,
    evaluate_production_alerts,
    summarize,
)
from monitoring.runner import load_ic_series, run_monitoring

CFG = {
    "window": 60,
    "window_long": 252,
    "max_stale_days": 7,
    "min_coverage": 0.5,
    "warn_ic_retention": 0.5,
    "min_monotonicity": 0.8,
    "min_t_nw_recent": 1.0,
    "ledger_root": "reports/monitoring",
}


def _panel(days: int = 200, codes: int = 35, seed: int = 0) -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2025-01-01", periods=days)
    cols = [f"c{i:03d}" for i in range(codes)]
    close = pd.DataFrame(
        100 + rng.normal(0, 1, (days, codes)).cumsum(axis=0), index=dates, columns=cols
    )
    rets = close.pct_change(fill_method=None).shift(-1)
    return close, rets


def _score_panel(days: int = 40, codes: int = 60, seed: int = 7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    return pd.DataFrame(
        rng.normal(0, 1, (days, codes)),
        index=pd.bdate_range("2025-01-01", periods=days),
        columns=[f"c{i:03d}" for i in range(codes)],
    )


def _ic_series(days: int, head_ic: float, tail_ic: float, tail: int = 60, seed: int = 1) -> pd.Series:
    rng = np.random.default_rng(seed)
    tail = min(tail, days)
    vals = np.concatenate([
        head_ic + rng.normal(0, 0.15, days - tail),
        tail_ic + rng.normal(0, 0.15, tail),
    ])
    return pd.Series(vals, index=pd.bdate_range("2025-01-01", periods=days), name="ic")


def _snap(**kw) -> MonitorMetrics:
    base = dict(
        name="x",
        ic_mean_full=0.05,
        ic_mean_recent=0.03,
        recent_n_days=60,
        coverage_recent=0.9,
        monotonicity_recent=0.9,
        ic_t_nw_recent=2.0,
        stale_days=0,
        expected_ic=float("nan"),
    )
    base.update(kw)
    return MonitorMetrics(**base)


# ---------------------------------------------------------------------------
# 因子级指标与告警规则
# ---------------------------------------------------------------------------
def test_quantile_monotonicity_directional():
    _close, rets = _panel(seed=3)
    factor = rets.rank(pct=True, axis=1) - 0.5
    mono, ls = quantile_monotonicity(factor, rets)
    assert mono > 0.9 and ls > 0
    mono_inv, ls_inv = quantile_monotonicity(-factor, rets)
    assert mono_inv < -0.9 and ls_inv < 0


def test_compute_factor_metrics_flip_and_model_baseline():
    close, rets = _panel(days=200)
    panel = pd.DataFrame(1.0, index=close.index, columns=close.columns)
    ic = _ic_series(200, head_ic=0.06, tail_ic=-0.03)
    as_of = ic.index[-1]

    row = pd.Series({"kind": "raw", "ic_mean": 0.05, "note": "model_id=123"})
    m = compute_factor_metrics("gp_factor", row, panel, ic, rets, as_of, window=60)
    assert m.category == "factor"
    assert m.ic_mean_full > 0.01 and m.ic_mean_recent < 0 and m.ic_retention < 0
    assert m.coverage_recent > 0.95 and m.stale_days == 0

    mm = compute_factor_metrics("model:gbdt_h1", row, panel, ic, rets, as_of, window=60)
    assert mm.category == "model" and mm.model_id == "123" and mm.expected_ic == pytest.approx(0.05)


def test_frozen_baseline_and_dual_window():
    close, rets = _panel(days=200)
    panel = pd.DataFrame(1.0, index=close.index, columns=close.columns)
    ic = _ic_series(200, head_ic=0.06, tail_ic=-0.03, tail=60)
    row = pd.Series({"kind": "raw", "ic_mean": 0.05, "note": ""})
    m = compute_factor_metrics(
        "f1", row, panel, ic, rets, ic.index[-1], window=60, window_long=252, registry_baseline="all"
    )
    assert m.frozen_baseline == pytest.approx(0.05)
    assert m.ic_mean_recent < 0 and m.ic_mean_recent_252 > 0
    assert m.ic_retention_252 == pytest.approx(m.ic_mean_recent_252 / 0.05)

    mf = compute_factor_metrics("f3", row, panel, ic, rets, ic.index[-1], window=60)
    assert mf.expected_ic != mf.expected_ic


def test_alert_rules_and_dual_window_confirmation():
    assert "stale_data" in {a["rule"] for a in evaluate_alerts(_snap(stale_days=10), CFG)}
    assert "coverage_drop" in {a["rule"] for a in evaluate_alerts(_snap(coverage_recent=0.3), CFG)}

    flip = {a["rule"]: a for a in evaluate_alerts(_snap(ic_mean_recent=-0.02), CFG)}
    assert flip["ic_decay"]["level"] == "critical"

    obs = {
        a["rule"]: a
        for a in evaluate_alerts(
            _snap(ic_mean_recent=0.01, ic_mean_recent_252=0.04, recent_n_days_252=252), CFG
        )
    }
    assert obs["ic_decay"]["level"] == "warning" and "观察中" in obs["ic_decay"]["message"]

    conf = {
        a["rule"]: a
        for a in evaluate_alerts(
            _snap(ic_mean_recent=0.01, ic_mean_recent_252=0.01, recent_n_days_252=252), CFG
        )
    }
    assert "予以确认" in conf["ic_decay"]["message"]

    m = attach_alerts(_snap(stale_days=10, ic_mean_recent=-0.02), CFG)
    assert m.status == "critical" and rollup_status([]) == "normal"


def test_weak_factor_flip_and_style_rotation_downgrade():
    weak = MonitorMetrics(name="weak", ic_mean_full=0.003, ic_mean_recent=-0.002, recent_n_days=60)
    assert "ic_decay" not in {a["rule"] for a in evaluate_alerts(weak, CFG)}

    rot = MonitorMetrics(
        name="f", ic_mean_full=0.02, ic_mean_recent=-0.01, recent_n_days=60,
        ic_neutral_mean_full=0.018, ic_neutral_mean_recent=0.012,
        ic_neutral_drift=-0.006, style_exposure_ratio=0.10,
    )
    got = evaluate_alerts(rot, CFG)
    assert not any(a["rule"] == "ic_decay" and a["level"] == "critical" for a in got)
    assert any(a["rule"] == "style_rotation" for a in got)


def test_data_helpers_and_style_covariates(tmp_path: Path):
    today = pd.Timestamp("2026-09-18")
    assert data_lag_days(pd.Timestamp("2026-09-11"), today) == 5
    assert data_lag_days(pd.Timestamp("2026-09-25"), today) == 0
    assert len(load_trading_calendar(tmp_path)) == 0

    pd.DataFrame({"date": [20260916, 20260917, 20260918]}).to_parquet(tmp_path / "calendar.parquet")
    assert load_trading_calendar(tmp_path)[-1] == pd.Timestamp("2026-09-18")

    close, _ = _panel(days=30, codes=5)
    base = tmp_path / "base"
    base.mkdir()
    close.to_parquet(base / "close_adj.parquet")
    cache = tmp_path / "cache"
    cache.mkdir()
    long_close = (close * 3.0).stack().rename("close")
    long_close.index = long_close.index.set_names(["date", "code"])
    long_close.to_frame().to_parquet(cache / "daily_all_a.parquet")
    pd.testing.assert_frame_equal(load_close_panel(cache, pool="all_a", base_dir=base), close.sort_index(), check_freq=False)

    days, codes = 120, 12
    rng = np.random.default_rng(3)
    dates = pd.bdate_range("2025-01-01", periods=days)
    cols = [f"c{i:03d}" for i in range(codes)]
    c2 = pd.DataFrame(100 + rng.normal(0, 1, (days, codes)).cumsum(axis=0), index=dates, columns=cols)
    vol = pd.DataFrame(rng.uniform(1e5, 1e6, (days, codes)), index=dates, columns=cols)
    long2 = c2.stack().rename("close").to_frame()
    long2["volume"] = vol.stack()
    long2.index = long2.index.set_names(["date", "code"])
    long2.to_parquet(cache / "daily_hs300.parquet")
    pd.DataFrame({"code": cols, "change_date": pd.Timestamp("2020-01-01"),
                  "tot_share": 10000.0, "float_share": 5000.0}).to_parquet(cache / "equity_structure.parquet")
    cov = load_style_covariates(cache, c2, pool="hs300")
    assert {"size", "mom", "vol", "turn"}.issubset(cov)


def test_ic_series_prefers_board_cache(tmp_path: Path):
    board = tmp_path / "board"
    board.mkdir()
    idx = pd.bdate_range("2025-01-01", periods=10)
    pd.DataFrame({"ic": np.linspace(0.1, 0.2, 10)}, index=idx).to_parquet(board / "f1.parquet")

    class _Lib:
        def __init__(self):
            self.called = False

        def _resolve_eval_path(self, row):
            self.called = True
            return None

    lib = _Lib()
    got = load_ic_series("f1", lib, pd.Series(dtype=object), board, "auto")
    assert len(got) == 10 and got.iloc[-1] == pytest.approx(0.2) and lib.called is False
    empty = load_ic_series("absent", lib, pd.Series(dtype=object), board, "auto")
    assert empty.empty and lib.called is True


# ---------------------------------------------------------------------------
# 端到端：精简 JSON 巡检
# ---------------------------------------------------------------------------
def test_run_monitoring_e2e_json(tmp_path: Path):
    from research.factor_library import FactorLibrary

    days, codes = 170, 35
    rng = np.random.default_rng(7)
    dates = pd.bdate_range("2025-01-01", periods=days)
    cols = [f"c{i:03d}" for i in range(codes)]
    close = pd.DataFrame(100 + rng.normal(0, 1, (days, codes)).cumsum(axis=0), index=dates, columns=cols)
    rets = close.pct_change(fill_method=None).shift(-1)

    cache_root = tmp_path / "cache"
    cache_root.mkdir()
    long_close = close.stack().rename("close")
    long_close.index = long_close.index.set_names(["date", "code"])
    long_close.to_frame().to_parquet(cache_root / "daily_all_a.parquet")

    lib_root = tmp_path / "flib"
    lib = FactorLibrary(root=lib_root, dataset="testds")
    good = rets.rank(pct=True, axis=1) - 0.5
    sign = pd.Series(1.0, index=dates)
    sign.iloc[110:] = -1.0
    lib.register("good_factor", good, rets, kind="raw", formula="good", source="gp:test")
    lib.register("decay_factor", good.mul(sign, axis=0), rets, kind="raw", formula="decay", source="alpha101:test")

    out_dir = tmp_path / "mon"
    summary = run_monitoring(
        dataset="testds", window=60, factor_root=lib_root, cache_root=cache_root,
        ledger_root=out_dir, cfg=CFG, base_dir=tmp_path / "nonexistent_base",
    )
    assert summary["n_factors"] == 2
    assert summary["n_critical"] >= 1
    assert summary["data_stale"] is True
    payload = json.loads((out_dir / "factor_health.json").read_text(encoding="utf-8"))
    assert payload["n_factors"] == 2 and len(payload["top_alerts"]) >= 1
    assert {r["source_group"] for r in payload["by_source"]} == {"gp", "alpha101"}
    assert (out_dir / "snapshots.csv").exists()


# ---------------------------------------------------------------------------
# 生产实盘 IC / 风格漂移监控 & 前端载荷
# ---------------------------------------------------------------------------
def test_production_ic_and_payload():
    score = _score_panel(days=60, codes=80)
    close = (1 + score * 0).add(100) + _score_panel(days=60, codes=80, seed=3).cumsum() * 0.01
    mkt = _score_panel(days=60, codes=80, seed=11).abs() + 1.0

    # Spearman 对单调变换不变
    a = daily_rank_ic(score, mkt)
    b = daily_rank_ic(score, np.log(mkt))
    assert np.allclose(a.dropna(), b.dropna(), atol=1e-12)

    # 端到端 compute_metrics + buffer 持仓优先
    d0 = score.index[0]
    top2 = score.loc[d0].nlargest(2).index
    holdings = pd.DataFrame(False, index=score.index, columns=score.columns)
    holdings.loc[d0, top2] = True

    out = compute_metrics(score, close, {"size": mkt}, out_path=None, holdings=holdings)
    assert "signal_mktcap_spearman" in out.columns
    row0 = out[out["predict_date"] == d0].iloc[0]
    assert row0["holdings_source"] == "buffer" and row0["n_hold"] == 2

    s = summarize(out, window=20)
    assert "mktcap_drift_full" in s and isinstance(s["mktcap_drift_yearly"], dict)

    payload = build_production_ic_payload(out, window=20)
    assert payload["available"] is True
    assert payload["status"] in ("normal", "warning", "critical")
    assert len(payload["series"]["dates"]) == len(out)
    assert len(payload["recent"]) > 0

    # 缺 size 协变量时兼容不炸
    out_nosize = compute_metrics(score, close, {}, out_path=None)
    assert out_nosize["signal_mktcap_spearman"].isna().all()


def test_evaluate_production_alerts_flags_drift_and_decay():
    dates = pd.bdate_range("2026-01-01", periods=100)
    df = pd.DataFrame({
        "predict_date": dates,
        "source": "live",
        "ic_raw": [0.06] * 60 + [-0.02] * 40,
        "ic_neutral": [0.04] * 60 + [-0.01] * 40,
        "signal_mktcap_spearman": [-0.05] * 60 + [-0.32] * 40,
        "top_excess": [0.002] * 60 + [-0.003] * 40,
    })
    alerts = evaluate_production_alerts(df, window=40)
    rules = {a["rule"]: a["level"] for a in alerts}
    assert rules["ic_decay"] == "critical"
    assert rules["neutral_ic_decay"] == "critical"
    assert rules["mktcap_drift"] == "warning"
    assert rules["top_excess_negative"] == "warning"
