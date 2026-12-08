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
        "update_data", "status_table", "min5_daily", "base_prep", "style_returns",
        "predict_daily", "signal_daily", "daily_rank",
        "yqcore_live", "etf_live", "inc_pure_live", "site_data",
    ]
    positions = [keys.index(k) for k in expected_order]
    assert positions == sorted(positions), f"日更链顺序错乱：{keys}"


def test_fold_anchor_aligns_with_offline_schedule():
    """h<10 走自然季，h>=10 走半年度（对齐离线 N_FOLDS_LONG=2）。"""
    assert predict_daily._fold_anchor(pd.Timestamp("2026-11-15"), 1) == ("2026Q4", pd.Timestamp("2026-10-01"))
    assert predict_daily._fold_anchor(pd.Timestamp("2026-11-15"), 5) == ("2026Q4", pd.Timestamp("2026-10-01"))
    assert predict_daily._fold_anchor(pd.Timestamp("2026-05-15"), 10) == ("2026H1", pd.Timestamp("2026-01-01"))
    assert predict_daily._fold_anchor(pd.Timestamp("2026-11-15"), 20) == ("2026H2", pd.Timestamp("2026-07-01"))


def test_select_train_days_enforces_embargo_and_is_invariant_to_tail_extension():
    """训练日必须严格扣减 embargo（t+horizon < fold_start），且折初与折中训练集合逐日一致。"""
    from model.labels import build_labels

    idx_full = pd.bdate_range("2024-01-02", "2026-12-04")
    close_full = pd.DataFrame(
        {"A": np.linspace(10.0, 20.0, len(idx_full)), "B": np.linspace(20.0, 15.0, len(idx_full))},
        index=idx_full,
    )
    fold_start = pd.Timestamp("2026-10-01")
    horizon = 20

    # 折中（12-04）训练：close 覆盖 Q4，标签在 9 月底非空，但 embargo 必须剔除末尾 20 个交易日
    lbl_mid, emb = build_labels(close_full, horizon=horizon, mode="rank", tradable_mask=None)
    tr_mid = predict_daily._select_train_days(close_full, lbl_mid, fold_start, emb, window=500)
    pre_days = idx_full[idx_full < fold_start]
    assert len(tr_mid) == 500
    assert tr_mid[-1] == pre_days[-horizon - 1]
    # 确认最后一个训练日 t 的 t+horizon 仍在 fold_start 之前
    pos_last = int(idx_full.get_loc(tr_mid[-1]))
    assert idx_full[pos_last + horizon] < fold_start

    # 折初（10-08）训练：close 仅延伸至季初几天，结果必须与折中完全逐日一致（无双重扣减）
    close_early = close_full.loc[:pd.Timestamp("2026-10-08")]
    lbl_early, emb2 = build_labels(close_early, horizon=horizon, mode="rank", tradable_mask=None)
    tr_early = predict_daily._select_train_days(close_early, lbl_early, fold_start, emb2, window=500)
    assert list(tr_early) == list(tr_mid)


def test_data_contract_selection_freshness_catches_stale_and_offline_features(tmp_path: Path):
    """data_contract.check_selection_freshness 必须检出停更/无在线路径/缺失面板。"""
    import json
    from research.data_contract import check_selection_freshness

    ds = tmp_path / "ds"
    (ds / "panels_neu").mkdir(parents=True)
    (ds / "panels_neu_fundind").mkdir(parents=True)
    sdir = tmp_path / "selection"
    sdir.mkdir()

    def _wp(sub: str, name: str, end: str) -> None:
        pd.DataFrame({"A": [1.0]}, index=pd.DatetimeIndex([end]), dtype=np.float32).to_parquet(
            ds / sub / f"{name}.parquet"
        )

    _wp("panels_neu", "bp", "2026-11-30")
    _wp("panels_neu_fundind", "bp", "2026-11-30")
    _wp("panels_neu", "alpha158_VMA60", "2026-11-30")
    _wp("panels_neu", "analyst_rating_mean_60d", "2025-12-31")

    # 1) 全新鲜且可日更 → ok
    (sdir / "y2026__h1.json").write_text(json.dumps(["bp", "alpha158_VMA60"]), encoding="utf-8")
    r_ok = check_selection_freshness(ds=ds, selection_dir=sdir)
    assert r_ok.status == "ok"

    # 2) 含停更纯离线因子 → 默认 warn，strict=True 升级 fail
    (sdir / "y2026__h1.json").write_text(json.dumps(["bp", "analyst_rating_mean_60d"]), encoding="utf-8")
    r_warn = check_selection_freshness(ds=ds, selection_dir=sdir, strict=False)
    assert r_warn.status == "warn"
    assert r_warn.metrics["n_stale"] == 1
    assert r_warn.metrics["n_offline_only"] == 1
    r_fail = check_selection_freshness(ds=ds, selection_dir=sdir, strict=True)
    assert r_fail.status == "fail"

    # 3) 面板缺失 → 恒判 fail
    (sdir / "y2026__h1.json").write_text(json.dumps(["bp", "ghost_factor"]), encoding="utf-8")
    r_miss = check_selection_freshness(ds=ds, selection_dir=sdir, strict=False)
    assert r_miss.status == "fail"
    assert r_miss.metrics["n_missing"] == 1


def test_update_sdk_events_norm_and_cast_handles_dataframe_and_int64_ann_date():
    """update_sdk_events 对 DataFrame 返回必须注入 code，且把 int64 ann_date 转为微秒时间戳。"""
    from scripts.ingest import update_sdk_events as use

    raw_df = pd.DataFrame({
        "MARKET_CODE": ["000001.SZ", "600000.SH"],
        "REPORTING_PERIOD": [20260930, 20260930],
        "ANN_DATE": [20261128, 20261129],
        "FIRST_ANN_DATE": [20261128, None],
    })
    normed = use._norm(raw_df)
    assert list(normed["code"]) == ["000001.SZ", "600000.SH"]

    cache = pd.DataFrame({
        "code": pd.Series(["000001.SZ"], dtype="object"),
        "report_period": pd.Series([pd.Timestamp("2026-06-30")], dtype="datetime64[us]"),
        "ann_date": pd.Series([1780000000000000], dtype="int64"),
        "first_ann_date": pd.Series([1780000000000000], dtype="int64"),
    })
    mapped = use._map_columns(normed, list(cache.columns))
    casted = use._cast_to_cache(mapped, cache, "report_period")
    assert casted["code"].isna().sum() == 0
    assert (casted["ann_date"] > 1_700_000_000_000_000).all()
    assert pd.to_datetime(casted["ann_date"], unit="us").dt.strftime("%Y%m%d").tolist() == [
        "20261128", "20261129",
    ]


def test_registry_load_long_tables_filters_consolidated_cumulative(tmp_path: Path, monkeypatch):
    """在线 load_long_tables 必须与离线 load_panels 同口径过滤合并累计主序列。"""
    from config import Config
    from scripts.builders import registry

    bal = pd.DataFrame({
        "code": ["000001.SZ", "000001.SZ", "000001.SZ"],
        "ann_date": pd.to_datetime(["2026-04-20", "2026-04-20", "2026-04-20"]),
        "report_period": pd.to_datetime(["2025-12-31", "2025-12-31", "2025-12-31"]),
        "statement_type": ["1", "6", "4"],
        "INV": [100.0, 10.0, 120.0],
    })
    bal.to_parquet(tmp_path / "balance_sheet.parquet", index=False)
    monkeypatch.setattr(Config, "cache", classmethod(lambda cls: {"root": str(tmp_path)}))

    loaded = registry.load_long_tables(["balance"])["balance"]
    assert list(loaded["statement_type"]) == ["1"]
    assert float(loaded["INV"].iloc[0]) == 100.0


def test_online_allowlist_and_dispatch_reject_offline_families():
    """精确在线白名单应放行 17 族（含 5 分钟因子）、拦截全部纯离线族，dispatch 不再把未知因子兜底塞进基本面。"""
    from research.factor_pool import is_offline_only, is_online_computable
    from scripts.builders.registry import dispatch_feature_names

    for on in (
        "bp", "alpha101_001", "lhb_net_buy", "inv_rev_gap", "suspend_count_60d",
        "fd_csad21", "fd_umr_tr", "fd_attn_spill",
        "fd_jump", "fd_ent30", "fd_hf_cs", "im_ret_max", "im_rv_20d",
    ):
        assert is_online_computable(on)
        assert not is_offline_only(on)

    for off in (
        "lhb_inst_net_20d", "analyst_rating_mean_60d", "fund_hold_ratio",
        "fe_ep_fresh", "cf_net_op_in", "alt_news_cnt_5d", "sh_north_pct",
    ):
        assert is_offline_only(off)
        assert not is_online_computable(off)

    with pytest.raises(KeyError):
        dispatch_feature_names(["bp", "analyst_rating_mean_60d"])


def test_minute_panel_store_append_long_updates_and_preserves_history(tmp_path: Path):
    """MinutePanelStore.append_long 应原子追加新日期并保持既有历史逐位不变。"""
    from data.intraday import MinutePanelStore

    idx1 = pd.MultiIndex.from_tuples(
        [(pd.Timestamp("2026-11-20 09:35:00"), "000001.SZ"),
         (pd.Timestamp("2026-11-20 09:40:00"), "000001.SZ")],
        names=["kline_time", "code"],
    )
    df1 = pd.DataFrame(
        {"open": [10.0, 10.1], "high": [10.2, 10.3], "low": [9.9, 10.0],
         "close": [10.1, 10.2], "volume": [100.0, 120.0], "amount": [1010.0, 1224.0]},
        index=idx1,
    )
    store = MinutePanelStore.build(df1, period=5, pool="test", cache_root=tmp_path)
    assert store.all_days() == [20261120]

    idx2 = pd.MultiIndex.from_tuples(
        [(pd.Timestamp("2026-11-23 09:35:00"), "000001.SZ"),
         (pd.Timestamp("2026-11-23 09:40:00"), "000001.SZ")],
        names=["kline_time", "code"],
    )
    df2 = pd.DataFrame(
        {"open": [10.5, 10.6], "high": [10.7, 10.8], "low": [10.4, 10.5],
         "close": [10.6, 10.7], "volume": [200.0, 220.0], "amount": [2120.0, 2354.0]},
        index=idx2,
    )
    n_added = store.append_long(df2)
    assert n_added == 1
    assert store.all_days() == [20261120, 20261123]
    c = store.load(("close",))["close"]
    assert np.isclose(c[0, 0, 0], 10.1)
    assert np.isclose(c[1, 1, 0], 10.7)


def test_build_hybrid_features_aligns_columns(monkeypatch):
    """_build_hybrid_features 传入 columns 时应对齐列集合，防止 grid_of 静默裁股。"""
    tdays = pd.bdate_range("2026-11-25", periods=5)
    narrow = pd.DataFrame({"A": np.arange(5, dtype=np.float32)}, index=tdays)
    monkeypatch.setattr(predict_daily, "_load_offline_feature", lambda name, keep: narrow)

    feats, n_on, n_off = predict_daily._build_hybrid_features(
        ["bp"], tdays[:3], tdays[3:], tdays, columns=pd.Index(["A", "B"]),
    )
    assert n_on == 0 and n_off == 0
    assert list(feats["bp"].columns) == ["A", "B"]
    assert feats["bp"]["B"].isna().all()


def test_live_scoring_train_and_predict_enforces_embargo_on_backfill():
    """live_scoring.train_and_predict_model 回溯历史 predict_date 时必须扣减 embargo，不泄漏未来标签。"""
    from research.live_scoring import train_and_predict_model

    tdays = pd.bdate_range("2025-01-02", periods=320)
    rng = np.random.default_rng(7)
    close = pd.DataFrame(
        10.0 * np.exp(np.cumsum(rng.normal(0, 0.01, (len(tdays), 12)), axis=0)),
        index=tdays, columns=[f"S{i:02d}" for i in range(12)],
    )
    feats = {
        "bp": pd.DataFrame(rng.normal(0, 1, close.shape), index=tdays, columns=close.columns),
        "roe_ttm": pd.DataFrame(rng.normal(0, 1, close.shape), index=tdays, columns=close.columns),
    }
    predict_date = tdays[280]
    horizon = 10
    _pred, meta, _model = train_and_predict_model(
        feats, close, predict_date=predict_date, window=260, horizon=horizon, model_type="ridge",
    )
    # 最后一个训练日下标必须 <= 280 - 1 - 10 = 269（标签 [t+1..t+10] 严格早于 predict_date）
    train_end_pos = tdays.get_loc(pd.Timestamp(meta["train_end"]))
    assert train_end_pos == 280 - 1 - horizon


def test_data_contract_event_cache_code_integrity(tmp_path: Path):
    """data_contract.check_event_cache_code_integrity 必须检出事件缓存尾段 code=NaN 脏写入。"""
    from research.data_contract import check_event_cache_code_integrity

    pd.DataFrame({"code": ["000001.SZ", "600000.SH"], "trade_date": [1, 2]}).to_parquet(
        tmp_path / "long_hu_bang.parquet", index=False
    )
    assert check_event_cache_code_integrity(cache_root=tmp_path).status == "ok"

    pd.DataFrame({"code": ["000001.SZ", None], "trade_date": [1, 2]}).to_parquet(
        tmp_path / "long_hu_bang.parquet", index=False
    )
    res = check_event_cache_code_integrity(cache_root=tmp_path)
    assert res.status == "fail"
    assert res.metrics["corrupt"] == {"long_hu_bang": 1}
