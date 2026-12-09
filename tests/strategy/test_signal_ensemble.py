"""evaluation.signal_ensemble 与 evaluation.horizon_mix 离线逐位对拍单测。"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from evaluation.horizon_mix import load as load_pred
from evaluation.signal_ensemble import build_signal_panel
from research import alla_common as AC


def _write_pred_dir(tmp_path: Path) -> tuple[Path, dict[str, pd.DataFrame]]:
    rng = np.random.default_rng(42)
    idx = pd.DatetimeIndex(pd.bdate_range("2024-01-02", periods=6), freq=None)
    cols = [f"00000{i}.SZ" for i in range(1, 9)]
    pred_dir = tmp_path / "run"
    (pred_dir / "pred").mkdir(parents=True)
    panels: dict[str, pd.DataFrame] = {}
    for h in (1, 5, 10, 20):
        df = pd.DataFrame(rng.normal(size=(len(idx), len(cols))), index=idx, columns=cols)
        if h == 5:
            df.iloc[1, 2] = np.nan
        df.to_parquet(pred_dir / "pred" / f"gbdt__h{h}.parquet")
        panels[f"h{h}"] = df
    return pred_dir, panels


def test_horizon_mix_load_reads_pred_parquet(tmp_path: Path):
    pred_dir, panels = _write_pred_dir(tmp_path)
    got = load_pred(pred_dir, "gbdt__h1")
    pd.testing.assert_frame_equal(got, panels["h1"])


def test_build_signal_panel_h1h5_matches_rank_average(tmp_path: Path):
    pred_dir, panels = _write_pred_dir(tmp_path)
    # 删掉 h10/h20 以断言 h1h5 分支绝不读取慢 horizon 面板
    (pred_dir / "pred" / "gbdt__h10.parquet").unlink()
    (pred_dir / "pred" / "gbdt__h20.parquet").unlink()

    sentinel_base = {"tag": "offline"}
    sig, base = build_signal_panel(pred_dir, variant="h1h5", base=sentinel_base)
    exp = AC.rank_average([panels["h1"], panels["h5"]])

    assert base is sentinel_base
    pd.testing.assert_frame_equal(sig, exp)


def test_build_signal_panel_h1020_matches_rank_average(tmp_path: Path):
    pred_dir, panels = _write_pred_dir(tmp_path)
    sentinel_base = {"tag": "offline"}
    sig, base = build_signal_panel(pred_dir, variant="h1020", base=sentinel_base)
    exp = AC.rank_average([panels["h1"], panels["h5"], panels["h10"], panels["h20"]])

    assert base is sentinel_base
    pd.testing.assert_frame_equal(sig, exp)


def test_build_signal_panel_defv_blends_half_slow_and_forwards_exclude(
    tmp_path: Path, monkeypatch,
):
    import evaluation.fundamental_blend as fb

    pred_dir, panels = _write_pred_dir(tmp_path)
    h1020 = AC.rank_average([panels["h1"], panels["h5"], panels["h10"], panels["h20"]])
    rng = np.random.default_rng(7)
    slow_panel = pd.DataFrame(
        rng.normal(size=h1020.shape), index=h1020.index, columns=h1020.columns,
    )
    seen: dict = {}

    def _fake_slow(base_data, oos_days, ic_m, emb_m, min_cov, min_m,
                   *, exclude_family=None, log=None):
        seen["base"] = base_data
        seen["oos_days"] = oos_days
        seen["args"] = (ic_m, emb_m, min_cov, min_m)
        seen["exclude_family"] = exclude_family
        return slow_panel, slow_panel, pd.DataFrame()

    monkeypatch.setattr(fb, "build_slow_panel", _fake_slow)

    sentinel_base = {"tag": "offline"}
    excl = {"ln_mktcap", "float_ratio"}
    sig, base = build_signal_panel(
        pred_dir, variant="defv", base=sentinel_base, exclude_slow=excl,
    )
    exp = 0.5 * h1020.rank(axis=1, pct=True) + 0.5 * slow_panel.rank(axis=1, pct=True)

    assert base is sentinel_base
    assert seen["base"] is sentinel_base
    assert seen["args"] == (24, 2, 0.5, 12)
    assert seen["exclude_family"] == excl
    pd.testing.assert_frame_equal(sig, exp)
