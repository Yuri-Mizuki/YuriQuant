"""P0 增量因子构建器（analyst / lhb_seat / intraday 5m）纯函数单测。"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest


def test_analyst_builder_pit_alignment_and_surprise():
    from scripts.builders.build_alla_analyst_factors import build_panels

    cal = pd.bdate_range("2024-01-02", periods=10)
    codes = pd.Index(["000001.SZ", "600000.SH"])
    close_raw = pd.DataFrame(10.0, index=cal, columns=codes)

    # 2024-01-06 是周六 → 必须映射到周一 2024-01-08（严格 PIT，不得回填到周五）
    em = pd.DataFrame([
        {"pub_date": "2024-01-06", "code": "000001", "org_name": "中金",
         "rating_value": 3.0, "last_rating_value": 2.0, "rating_change_raw": "0",
         "target_price": 15.0},
    ])
    ths = pd.DataFrame([
        {"date": "2024-01-03", "code": "000001.SZ", "org": "中信",
         "rating": "买入", "title": "业绩大超预期，盈利加速", "summary": "景气度持续上调"},
        {"date": "2024-01-03", "code": "600000.SH", "org": "国泰",
         "rating": "中性", "title": "业绩不及预期承压", "summary": "利润下滑放缓"},
    ])

    out = build_panels(cal, codes, em=em, ths=ths, close_raw=close_raw)
    # 周六研报在周五 01-05 不得提前出现
    assert pd.isna(out["analyst_tp_upside_60d"].loc["2024-01-05", "000001.SZ"])
    # 周一 01-08 生效：target_price=15 / close=10 - 1 = +0.50
    assert out["analyst_tp_upside_60d"].loc["2024-01-08", "000001.SZ"] == pytest.approx(0.50)
    assert out["analyst_upgrade_net_60d"].loc["2024-01-08", "000001.SZ"] == pytest.approx(1.0)
    # 文本超预期净分：正向 > 0，负向 < 0
    assert out["analyst_ths_surprise_60d"].loc["2024-01-03", "000001.SZ"] > 0.5
    assert out["analyst_ths_surprise_60d"].loc["2024-01-03", "600000.SH"] < -0.5


def test_lhb_seat_builder_dedup_and_inst_vs_lasa():
    from scripts.builders.build_alla_lhb_seat_factors import build_panels

    cal = pd.bdate_range("2024-01-02", periods=5)
    codes = pd.Index(["000001.SZ", "600000.SH"])
    mcap = pd.DataFrame(1.0e9, index=cal, columns=codes)
    # 故意构造重复行（同日多上榜理由）验证去重
    rows = [
        {"code": "000001.SZ", "trade_date": "2024-01-03", "TRADER_NAME": "机构专用",
         "flow_mark": 1, "buy_amount": 5e7, "sell_amount": 1e7},
        {"code": "000001.SZ", "trade_date": "2024-01-03", "TRADER_NAME": "机构专用",
         "flow_mark": 1, "buy_amount": 5e7, "sell_amount": 1e7},
        {"code": "000001.SZ", "trade_date": "2024-01-03",
         "TRADER_NAME": "东方财富证券股份有限公司拉萨团结路第二证券营业部",
         "flow_mark": 2, "buy_amount": 2e7, "sell_amount": 1e7},
    ]
    out = build_panels(cal, codes, pd.DataFrame(rows), mcap=mcap)
    # 去重后机构净买 = 4e7 / 1e9 = 0.04；拉萨净买 = 1e7 / 1e9 = 0.01；差 = 0.03
    assert out["lhb_inst_net_20d"].loc["2024-01-03", "000001.SZ"] == pytest.approx(0.04, abs=1e-6)
    assert out["lhb_lasa_net_20d"].loc["2024-01-03", "000001.SZ"] == pytest.approx(0.01, abs=1e-6)
    assert out["lhb_inst_minus_lasa_20d"].loc["2024-01-03", "000001.SZ"] == pytest.approx(0.03, abs=1e-6)
    # 01-02 无前视
    assert pd.isna(out["lhb_inst_net_20d"].loc["2024-01-02", "000001.SZ"])


def test_intraday_compute_block_features_sanity():
    from scripts.builders.build_alla_intraday_factors import compute_block_features

    D, N, B = 2, 3, 48
    # 股票 0 单调上涨且放量，股票 1 单调下跌，股票 2 停牌（全 NaN）
    prices_up = np.linspace(10.0, 10.5, B, dtype=np.float32)
    prices_dn = np.linspace(10.5, 10.0, B, dtype=np.float32)
    open_ = np.full((D, N, B), np.nan, dtype=np.float32)
    C = np.full((D, N, B), np.nan, dtype=np.float32)
    V = np.full((D, N, B), np.nan, dtype=np.float32)
    A = np.full((D, N, B), np.nan, dtype=np.float32)

    for d in range(D):
        open_[d, 0, :] = prices_up
        C[d, 0, :] = prices_up * 1.001
        V[d, 0, :] = np.linspace(1000.0, 5000.0, B)
        A[d, 0, :] = V[d, 0, :] * C[d, 0, :]

        open_[d, 1, :] = prices_dn
        C[d, 1, :] = prices_dn * 0.999
        V[d, 1, :] = np.full(B, 2000.0)
        A[d, 1, :] = V[d, 1, :] * C[d, 1, :]

    feats = compute_block_features(open_, C, V, A)
    # 股票 0 全部正收益 ⇒ RSJ == +1, up_vol_ratio == 1, pv_corr > 0.95
    assert feats["rsj"][0, 0] == pytest.approx(1.0, abs=1e-5)
    assert feats["up_vol_ratio"][0, 0] == pytest.approx(1.0, abs=1e-5)
    assert feats["pv_corr"][0, 0] > 0.95
    assert feats["ret_intra"][0, 0] > 0.04
    # 股票 1 全部负收益 ⇒ RSJ == -1, ret_intra < -0.04
    assert feats["rsj"][0, 1] == pytest.approx(-1.0, abs=1e-5)
    assert feats["ret_intra"][0, 1] < -0.04
    # 停牌股票 2 必须全 NaN
    assert np.isnan(feats["rv"][0, 2]) and np.isnan(feats["smart_money"][0, 2])
