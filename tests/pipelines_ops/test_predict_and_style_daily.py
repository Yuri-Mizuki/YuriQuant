"""日频增量预测、风格收益守卫刷新与日更编排守卫测试。"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from scripts.pipelines import daily_close, predict_daily, refresh_style_returns


def test_upsert_pred_rows_preserves_history_and_appends_new(tmp_path: Path):
    """日频增量写预测面板只追加/覆盖新日期行，历史行逐位不变。"""
    p = tmp_path / "gbdt__h1.parquet"
    old_idx = pd.DatetimeIndex(["2026-11-28", "2026-11-30"])
    old = pd.DataFrame({"A": [1.0, 2.0], "B": [3.0, 4.0]}, index=old_idx, dtype=np.float32)
    old.to_parquet(p)

    new_idx = pd.DatetimeIndex(["2026-12-01", "2026-12-02"])
    new = pd.DataFrame({"A": [5.0, 6.0], "B": [7.0, 8.0]}, index=new_idx, dtype=np.float32)
    predict_daily._upsert_pred_rows(p, new)

    got = pd.read_parquet(p)
    assert list(got.index) == list(old_idx.append(new_idx))
    pd.testing.assert_frame_equal(got.loc[old_idx], old, check_freq=False)
    pd.testing.assert_frame_equal(got.loc[new_idx], new, check_freq=False)


def test_missing_dates_map_short_circuits_when_covered(tmp_path: Path):
    tdays = pd.DatetimeIndex(["2026-11-30", "2026-12-01", "2026-12-02"])
    for m in ("gbdt", "ridge"):
        for h in (1, 5):
            pd.DataFrame({"A": [1.0]}, index=pd.DatetimeIndex(["2026-12-02"])).to_parquet(
                tmp_path / f"{m}__h{h}.parquet"
            )
    mm = predict_daily._missing_dates_map(tmp_path, tdays, ("gbdt", "ridge"), (1, 5))
    assert all(len(ds) == 0 for ds in mm.values())

    # 模拟 ridge__h5 滞后一天 → 只返回缺失的 12-02
    pd.DataFrame({"A": [1.0]}, index=pd.DatetimeIndex(["2026-12-01"])).to_parquet(
        tmp_path / "ridge__h5.parquet"
    )
    mm2 = predict_daily._missing_dates_map(tmp_path, tdays, ("gbdt", "ridge"), (1, 5))
    assert list(mm2[("ridge", 5)]) == [pd.Timestamp("2026-12-02")]
    assert len(mm2[("gbdt", 1)]) == 0


def test_completed_week_and_month_end_targets():
    # 2026-12-04 是周五 → 当周已完成
    td_fri = pd.DatetimeIndex(["2026-11-27", "2026-11-30", "2026-12-01", "2026-12-04"])
    assert refresh_style_returns._completed_week_end(td_fri) == pd.Timestamp("2026-12-04")
    assert refresh_style_returns._completed_month_end(td_fri) == pd.Timestamp("2026-11-30")

    # 2026-12-02 是周三 → 周频目标回退到上一周最后交易日 11-27
    td_wed = pd.DatetimeIndex(["2026-11-27", "2026-11-30", "2026-12-01", "2026-12-02"])
    assert refresh_style_returns._completed_week_end(td_wed) == pd.Timestamp("2026-11-27")


def test_daily_close_contains_full_automated_chain_in_order():
    keys = [s.key for s in daily_close.STEPS]
    expected_order = [
        "update_data", "base_prep", "style_returns",
        "predict_daily", "signal_daily", "daily_rank",
        "yqcore_live", "etf_live", "inc_pure_live", "site_data",
    ]
    positions = [keys.index(k) for k in expected_order]
    assert positions == sorted(positions), f"日更链顺序错乱：{keys}"
