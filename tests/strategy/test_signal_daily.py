"""信号构造与出榜解耦的守卫（2026-12-06 重构）。

三件事必须锁住：
1. 单日构造 == 全历史物化的当日行（逐位），否则"每日写一行"会让面板漂移；
2. 出榜脚本**不再写**信号面板（否则展示功能又会握着账户信号的命）；
3. ``load_panel_row`` 缺行要报错，不能悄悄自算一份。
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from research.focus_portfolio import (
    P2_HORIZONS,
    P2_META_KEYS,
    P2_MODEL_WEIGHTS,
    apply_focus_rerank_day,
    apply_focus_rerank_panel,
    build_p2_g80r20_panel,
    load_focus_rerank_weights,
    quarter_key,
    upsert_daily_panel,
)
from research.signal_daily import build_p2_g80r20_row, load_panel_row

ROOT = Path(__file__).resolve().parents[2]


def _fake_pred_dir(tmp_path: Path, n_days: int = 5, n_stocks: int = 30) -> Path:
    """造 8 份最小预测面板（gbdt/ridge × h1..h20），末行日期为 ``2024-01-08``。"""
    rng = np.random.default_rng(11)
    idx = pd.bdate_range("2024-01-02", periods=n_days)
    cols = [f"{i:06d}.SZ" for i in range(n_stocks)]
    pdir = tmp_path / "pred"
    pdir.mkdir(parents=True)
    for mdl in P2_MODEL_WEIGHTS:
        for h in P2_HORIZONS:
            v = rng.normal(size=(n_days, n_stocks))
            pd.DataFrame(v, index=idx, columns=cols).to_parquet(
                pdir / f"{mdl}__h{h}.parquet")
    return tmp_path


def test_single_day_row_matches_full_panel_bit_for_bit(tmp_path):
    """单日秩融合必须与全历史物化的当日行完全一致（同一天的两个算法）。"""
    pred_dir = _fake_pred_dir(tmp_path)
    panel = build_p2_g80r20_panel(pred_dir)
    d = panel.index[-1]

    row, meta = build_p2_g80r20_row(d, pred_dir)

    assert meta["panel_date"] == str(d.date())
    assert meta["panel_lag"] is False
    ref = panel.loc[d]
    j = ref.dropna().index.intersection(row.dropna().index)
    assert len(j) == int(ref.notna().sum())          # 集合相同，不是子集
    assert float((ref.reindex(j) - row.reindex(j)).abs().max()) < 1e-6


def test_meta_ridge_single_day_row_matches_full_panel_bit_for_bit(tmp_path):
    """启用 meta_ridge_3e-3 落盘权重时，单日构造与全历史面板必须逐位一致且严格无前视。"""
    rng = np.random.default_rng(23)
    idx = pd.bdate_range("2024-01-02", periods=140)
    cols = [f"{i:06d}.SZ" for i in range(250)]
    pdir = tmp_path / "pred"
    pdir.mkdir(parents=True)
    for mdl in P2_MODEL_WEIGHTS:
        for h in P2_HORIZONS:
            v = rng.normal(size=(len(idx), len(cols)))
            pd.DataFrame(v, index=idx, columns=cols, dtype=np.float32).to_parquet(
                pdir / f"{mdl}__h{h}.parquet"
            )
    open_adj = pd.DataFrame(
        10.0 * np.exp(np.cumsum(rng.normal(0, 0.01, size=(len(idx), len(cols))), axis=0)),
        index=idx, columns=cols, dtype=np.float32,
    )

    panel = build_p2_g80r20_panel(tmp_path, open_adj=open_adj, save_weights=True)
    assert (pdir / "meta_ridge_weights.json").exists()
    d = panel.index[-1]  # 2024Q3（已有 >60 历史有效日，命中 meta_ridge 分支）
    row, meta = build_p2_g80r20_row(d, tmp_path)

    assert meta["fusion_mode"].startswith("meta_ridge@")
    assert meta["panel_lag"] is False
    ref = panel.loc[d]
    j = ref.dropna().index.intersection(row.dropna().index)
    assert len(j) == int(ref.notna().sum())
    assert float((ref.reindex(j) - row.reindex(j)).abs().max()) < 1e-6


def test_row_fusion_uses_latest_available_row(tmp_path):
    """任一份面板落后时照常出分，但要标记 ``panel_lag``（混日融合不得静默）。"""
    pred_dir = _fake_pred_dir(tmp_path)
    fp = pred_dir / "pred" / "gbdt__h20.parquet"
    df = pd.read_parquet(fp)
    df.iloc[:-1].to_parquet(fp)                       # 末行砍掉 → 落后一天

    last = df.index[-1]
    row, meta = build_p2_g80r20_row(last, pred_dir)
    assert row.notna().any()
    assert meta["panel_lag"] is True
    assert meta["panel_dates"]["gbdt_h20"] != meta["panel_date"]


def test_out_rank_script_does_not_write_signal_panel():
    """出榜只能是下游消费者：源码里不得再出现 upsert_daily_panel。"""
    src = (ROOT / "scripts" / "pipelines" / "alla_daily_rank.py").read_text(encoding="utf-8")
    assert "upsert_daily_panel" not in src
    assert "apply_focus_gates_and_tilt_day" not in src


def test_upsert_overwrites_same_day_and_keeps_others(tmp_path):
    """同日重写覆盖、其他日期不动 —— 面板写入的语义基础。"""
    p = tmp_path / "p2_focus_a15__h1.parquet"
    d1, d2 = pd.Timestamp("2024-01-02"), pd.Timestamp("2024-01-03")
    uid = ["000001.SZ", "000002.SZ"]
    upsert_daily_panel(d1, pd.Series([0.1, 0.9], index=uid), path=p)
    upsert_daily_panel(d2, pd.Series([0.5, 0.5], index=uid), path=p)
    upsert_daily_panel(d1, pd.Series([0.3, 0.7], index=uid), path=p)

    df = pd.read_parquet(p)
    assert list(df.index) == [d1, d2]
    assert df.loc[d1].tolist() == pytest.approx([0.3, 0.7])
    assert df.loc[d2].tolist() == pytest.approx([0.5, 0.5])


def test_load_panel_row_errors_when_no_row(tmp_path):
    """请求日之前没有任何行 → 抛错（出榜据此提示先跑 signal_daily）。"""
    pdir = tmp_path / "pred"
    pdir.mkdir()
    pd.DataFrame(
        np.zeros((1, 2)), index=[pd.Timestamp("2024-01-02")],
        columns=["000001.SZ", "000002.SZ"],
    ).to_parquet(pdir / "p2_focus_a15__h1.parquet")

    with pytest.raises(ValueError, match="非空行"):
        load_panel_row(pd.Timestamp("2023-12-01"), "p2_focus_a15", tmp_path)


def test_focus_rerank_single_day_matches_full_panel_bit_for_bit(tmp_path):
    """二阶段 Top-N 8 维精排：单日 apply_focus_rerank_day 与全历史面板必须逐位一致。"""
    rng = np.random.default_rng(37)
    idx = pd.bdate_range("2024-01-02", periods=140)
    cols = [f"{i:06d}.SZ" for i in range(220)]
    pdir = tmp_path / "pred"
    pdir.mkdir(parents=True)
    raw_dfs = {}
    for mdl in P2_MODEL_WEIGHTS:
        for h in P2_HORIZONS:
            df = pd.DataFrame(rng.normal(size=(len(idx), len(cols))), index=idx, columns=cols, dtype=np.float32)
            df.to_parquet(pdir / f"{mdl}__h{h}.parquet")
            raw_dfs[(mdl, h)] = df
    open_adj = pd.DataFrame(
        10.0 * np.exp(np.cumsum(rng.normal(0, 0.01, size=(len(idx), len(cols))), axis=0)),
        index=idx, columns=cols, dtype=np.float32,
    )
    focus_s1 = build_p2_g80r20_panel(tmp_path, open_adj=open_adj, save_weights=True)
    panel = apply_focus_rerank_panel(focus_s1, tmp_path, open_adj=open_adj, save_weights=True)
    assert (pdir / "focus_rerank_weights.json").exists()

    d = panel.index[-1]
    w_vec = load_focus_rerank_weights(tmp_path)[quarter_key(d)]
    raw_rows = {k: raw_dfs[k].loc[d] for k in P2_META_KEYS}
    row = apply_focus_rerank_day(focus_s1.loc[d], raw_rows, w_vec)
    ref = panel.loc[d]
    assert float((ref - row).abs().max()) < 1e-6


def test_focus_rerank_cross_quarter_first_day_auto_fits(tmp_path):
    """跨季首日（月频调仓日）：旧面板尚无新季行时，fit_focus_rerank_weights(target_date=ts)
    必须自动拟合出新季 PIT 权重，并与离线整段面板逐位一致（绝不静默退化为 off）。
    """
    from research.focus_portfolio import fit_focus_rerank_weights

    rng = np.random.default_rng(73)
    # 跨越 2024Q2 → 2024Q3 首日（2024-07-01）
    idx = pd.bdate_range("2024-01-02", "2024-07-05")
    cols = [f"{i:06d}.SZ" for i in range(200)]
    pdir = tmp_path / "pred"
    pdir.mkdir(parents=True)
    for mdl in P2_MODEL_WEIGHTS:
        for h in P2_HORIZONS:
            df = pd.DataFrame(rng.normal(size=(len(idx), len(cols))), index=idx, columns=cols, dtype=np.float32)
            df.to_parquet(pdir / f"{mdl}__h{h}.parquet")
    open_adj = pd.DataFrame(
        10.0 * np.exp(np.cumsum(rng.normal(0, 0.01, size=(len(idx), len(cols))), axis=0)),
        index=idx, columns=cols, dtype=np.float32,
    )
    focus_s1 = build_p2_g80r20_panel(tmp_path, open_adj=open_adj, save_weights=False)

    # 离线全量拟合（含 2024Q3 首日）
    full_w = fit_focus_rerank_weights(
        focus_s1, tmp_path, open_adj=open_adj, min_days=40, save=False,
    )
    q3_first = idx[idx >= pd.Timestamp("2024-07-01")][0]
    assert "2024Q3" in full_w

    # 实盘跨季首日场景：磁盘面板只到 Q2 末日（< q3_first），但传入 target_date=q3_first
    hist_s1 = focus_s1.loc[focus_s1.index < q3_first]
    live_w = fit_focus_rerank_weights(
        hist_s1, tmp_path, open_adj=open_adj, min_days=40, target_date=q3_first, save=False,
    )
    assert "2024Q3" in live_w
    np.testing.assert_allclose(live_w["2024Q3"], full_w["2024Q3"], atol=1e-7)
