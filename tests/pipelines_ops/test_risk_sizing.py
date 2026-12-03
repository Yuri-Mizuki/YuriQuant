"""风险档位旋钮：``gross_exposure`` 必须真的降敞口，且不能被 ``capital`` 冒充。

2026-11-13 P0：起因是要把「目标回撤 → 仓位」做成可执行流程，先验证两件事：
① ``solo_weights`` 的 ``gross_exposure`` 确实把权重和压到目标值；
② 减 ``capital`` **不等于**降仓（策略权重恒归一到满仓，减资金只改整手颗粒度）。
第 ② 条在回测里实测过：10 万→5 万，年化 24.67%/回撤 41.91%，不是真降仓的
12.58%/23.09%（t=−21）。这条测试钉住「权重和只由 gross 决定」这一半。
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from scripts.live.solo_live import lot_sizing, solo_weights


def _ranking(n: int = 30, n_sector: int = 12) -> pd.DataFrame:
    codes = [f"{i:06d}" for i in range(1, n + 1)]
    return pd.DataFrame(
        {
            "score": np.linspace(1.0, 0.0, n),
            "industry_l1": [f"I{i % n_sector}" for i in range(n)],
            "tradable": True,
        },
        index=pd.Index(codes, name="code"),
    )


DATE = pd.Timestamp("2026-09-01")


@pytest.mark.parametrize("gross", [1.0, 0.85, 0.75, 0.5])
def test_gross_scales_weight_sum(gross):
    w = solo_weights(_ranking(), DATE, prev=None, gross_exposure=gross)
    assert w.sum() == pytest.approx(gross, abs=1e-12)
    # 只数不受影响：降仓不是「少买几只」
    assert (w > 0).sum() == 8


def test_default_is_full_position():
    """缺省必须等于登记表（1.0），否则实盘口径会被静默改掉。"""
    assert solo_weights(_ranking(), DATE).sum() == pytest.approx(1.0, abs=1e-12)


def test_capital_does_not_change_exposure():
    """减资金只改整手颗粒度，不降敞口 —— 与回测实测（t=−21）同一断言。"""
    w = solo_weights(_ranking(), DATE)
    px = pd.Series(20.0, index=w.index)
    big = lot_sizing(w, px, 100_000, lot=100)
    small = lot_sizing(w, px, 50_000, lot=100)
    assert big.attrs["gross_target"] == pytest.approx(1.0)
    assert small.attrs["gross_target"] == pytest.approx(1.0)
    assert small.attrs["invest"] > 0.9       # 5 万仍是「满仓」，只是每票整手更粗


def test_gross_survives_lot_rounding():
    """g=0.5 时实投应接近 0.5（整手只往下扣，不会超）。"""
    w = solo_weights(_ranking(), DATE, gross_exposure=0.5)
    px = pd.Series(20.0, index=w.index)
    s = lot_sizing(w, px, 100_000, lot=100)
    assert 0.4 <= s.attrs["invest"] <= 0.5


def test_min_holdings_caps_single_stock_weight():
    """行业撞车导致只剩 3 只时，min_holdings=5 把单票上限锁在 ≤20%（余下留现金）。"""
    df = _ranking(n=10, n_sector=3)   # 只有 3 个行业 → 最多选 3 只
    w_uncapped = solo_weights(df, DATE, k=8, max_per_sector=1)
    assert len(w_uncapped) == 3 and w_uncapped.max() == pytest.approx(1 / 3)
    w_capped = solo_weights(df, DATE, k=8, max_per_sector=1, min_holdings=5)
    assert len(w_capped) == 3 and w_capped.max() == pytest.approx(0.20)
    assert w_capped.sum() == pytest.approx(0.60)


def test_min_adv_filters_illiquid_candidates():
    """min_adv > 0 时低成交额股票在选股前被剔除。"""
    df = _ranking(n=20, n_sector=12)
    adv = pd.Series(5.0e7, index=df.index)
    adv.iloc[0] = 5.0e6   # 第 1 名成交额不足 2000 万
    w = solo_weights(df, DATE, adv20=adv, min_adv=2.0e7)
    assert df.index[0] not in w.index


def test_build_risk_flags_detects_low_adv_heavy_weight_pledge_unlock(tmp_path):
    """排雷体检列能捕获低流动、单票超 20%、司法冻结/高质押与 30 天内解禁。"""
    from scripts.live.solo_live import build_risk_flags

    pd.DataFrame([
        {"code": "000001", "ann_date": pd.Timestamp("2026-06-01"),
         "IS_DISFROZEN": 0.0, "FREEZE_TYPE": 2.0, "fro_shr_to_total_ratio": 18.5},
        # 未来公告不应触发（防前视）
        {"code": "000002", "ann_date": pd.Timestamp("2026-09-10"),
         "IS_DISFROZEN": 0.0, "FREEZE_TYPE": 2.0, "fro_shr_to_total_ratio": 30.0},
    ]).to_parquet(tmp_path / "equity_pledge_freeze.parquet")
    pd.DataFrame([
        {"code": "000001", "list_date": pd.Timestamp("2026-09-20"), "share_ratio": 8.0},
        {"code": "000002", "list_date": pd.Timestamp("2026-11-20"), "share_ratio": 12.0},
    ]).to_parquet(tmp_path / "equity_restricted.parquet")

    wt = pd.Series({"000001": 0.25, "000002": 0.125})
    adv = pd.Series({"000001": 1.2e7, "000002": 8.0e7})
    rf = build_risk_flags(["000001", "000002"], DATE, wt, adv20_yuan=adv, cache_root=tmp_path)
    f1 = rf.loc["000001", "risk_flags"]
    assert "LOW_ADV" in f1 and "HEAVY_W" in f1 and "JUDICIAL_FREEZE" in f1
    assert "HIGH_PLEDGE" in f1 and "UNLOCK_30D" in f1
    assert rf.loc["000002", "risk_flags"] == ""
