"""P1 机构持仓 / 北向十大股东 / 股票回购预案因子纯函数单测。"""
from __future__ import annotations

import numpy as np
import pandas as pd

from data.altdata.source_inst_em import pit_effective_date
from scripts.builders.build_alla_inst_hold_factors import (
    build_em_inst_panels,
    build_repurchase_panels,
    build_shareholder_class_panels,
)


def _cal(start: str = "2023-01-03", periods: int = 400) -> pd.DatetimeIndex:
    return pd.bdate_range(start, periods=periods)


def test_pit_effective_date_statutory_deadlines():
    assert pit_effective_date("20240331", "fund") == pd.Timestamp("2024-05-01")
    assert pit_effective_date("20240630", "fund") == pd.Timestamp("2024-09-01")
    assert pit_effective_date("20240930", "fund") == pd.Timestamp("2024-11-01")
    assert pit_effective_date("20231231", "fund") == pd.Timestamp("2024-04-01")
    # 上市公司年报最晚 4 月底 -> 非基金主力 5 月 1 日
    assert pit_effective_date("20231231", "social") == pd.Timestamp("2024-05-01")


def test_build_em_inst_panels_same_basis_yoy_and_no_lookahead():
    cal = _cal("2023-01-03", 520)
    codes = pd.Index(["000001.SZ", "000002.SZ"])
    mcap = pd.DataFrame(1.0e10, index=cal, columns=codes)

    inst = pd.DataFrame([
        # 2023Q2 全量（09-01 生效）
        {"code": "000001.SZ", "report_date": "2023-06-30", "pit_date": "2023-09-01",
         "inst_type": "fund", "holder_cnt": 100, "hold_mv": 5.0e8, "chg_ratio": 10.0},
        # 2023Q3 重仓（11-01 生效）— 不应与 Q2 全量跨口径做差
        {"code": "000001.SZ", "report_date": "2023-09-30", "pit_date": "2023-11-01",
         "inst_type": "fund", "holder_cnt": 20, "hold_mv": 1.0e8, "chg_ratio": -5.0},
        # 2023Q4 全量（2024-04-01 生效）-> 与 2023Q2 同口径半年度环比 = 0.08 - 0.05 = +0.03
        {"code": "000001.SZ", "report_date": "2023-12-31", "pit_date": "2024-04-01",
         "inst_type": "fund", "holder_cnt": 150, "hold_mv": 8.0e8, "chg_ratio": 60.0},
        # 2024Q2 全量（2024-09-01 生效）-> 与 2023Q2 同比 = 0.10 - 0.05 = +0.05
        {"code": "000001.SZ", "report_date": "2024-06-30", "pit_date": "2024-09-01",
         "inst_type": "fund", "holder_cnt": 200, "hold_mv": 10.0e8, "chg_ratio": 25.0},
        {"code": "000001.SZ", "report_date": "2024-06-30", "pit_date": "2024-09-01",
         "inst_type": "social", "holder_cnt": 2, "hold_mv": 2.0e8, "chg_ratio": 0.0},
    ])
    panels = build_em_inst_panels(cal, codes, inst, mcap)
    # PIT 生效日前严格 NaN
    assert pd.isna(panels["fund_hold_ratio"].loc["2023-08-31", "000001.SZ"])
    assert np.isclose(panels["fund_hold_ratio"].loc["2023-09-01", "000001.SZ"], 0.05)
    # Q4 全量与 Q2 全量同口径半年度环比 = +0.03
    assert np.isclose(panels["fund_hold_semichg"].loc["2024-04-01", "000001.SZ"], 0.03)
    # 2024Q2 与 2023Q2 同比 = +0.05
    assert np.isclose(panels["fund_hold_yoy"].loc["2024-09-02", "000001.SZ"], 0.05)
    # 多样性 = 2（fund + social）
    assert np.isclose(panels["em_inst_diversity"].loc["2024-09-02", "000001.SZ"], 2.0)


def test_build_shareholder_class_panels_pit_and_zero_to_nan():
    cal = _cal("2023-01-03", 260)
    codes = pd.Index(["000001.SZ", "000002.SZ"])
    sh = pd.DataFrame([
        {"code": "000001.SZ", "ann_date": "2023-04-20", "holder_end_date": "2023-03-31",
         "holder_name": "香港中央结算有限公司", "holder_pct": 4.0},
        {"code": "000001.SZ", "ann_date": "2023-04-20", "holder_end_date": "2023-03-31",
         "holder_name": "全国社保基金一零一组合", "holder_pct": 1.5},
        {"code": "000001.SZ", "ann_date": "2023-08-25", "holder_end_date": "2023-06-30",
         "holder_name": "香港中央结算有限公司", "holder_pct": 6.5},
        # 000002 只有自然人股东 -> 北向/聪明钱应保持 NaN 而非 0（防 MAD 塌缩）
        {"code": "000002.SZ", "ann_date": "2023-04-20", "holder_end_date": "2023-03-31",
         "holder_name": "张三", "holder_pct": 15.0},
    ])
    panels = build_shareholder_class_panels(cal, codes, sh)
    assert pd.isna(panels["sh_north_pct"].loc["2023-04-19", "000001.SZ"])
    assert np.isclose(panels["sh_north_pct"].loc["2023-04-20", "000001.SZ"], 4.0)
    assert np.isclose(panels["sh_smart_pct"].loc["2023-04-20", "000001.SZ"], 5.5)
    assert np.isclose(panels["sh_north_chg"].loc["2023-08-25", "000001.SZ"], 2.5)
    assert pd.isna(panels["sh_north_pct"].loc["2023-04-20", "000002.SZ"])


def test_build_repurchase_panels_strict_latest_ann_date_and_1d_lag():
    cal = _cal("2023-01-03", 100)
    codes = pd.Index(["000001.SZ", "000002.SZ"])
    mcap = pd.DataFrame(1.0e10, index=cal, columns=codes)
    close_raw = pd.DataFrame(10.0, index=cal, columns=codes)
    rep = pd.DataFrame([
        {"code": "000001.SZ", "start_date": "2023-01-10", "latest_ann_date": "2023-02-01",
         "plan_amt_max": 5.0e8, "plan_pct_max": 3.0, "plan_price_max": 14.0,
         "exec_amt": 4.9e8, "progress": "完成实施"},
    ])
    panels = build_repurchase_panels(cal, codes, rep, mcap, close_raw)
    # 严禁在 start_date (2023-01-10) 或 latest_ann_date (2023-02-01) 当日泄露；仅 latest_ann_date+1d 生效
    assert pd.isna(panels["repurch_plan_yield_250d"].loc["2023-01-11", "000001.SZ"])
    assert pd.isna(panels["repurch_plan_yield_250d"].loc["2023-02-01", "000001.SZ"])
    assert np.isclose(panels["repurch_plan_yield_250d"].loc["2023-02-02", "000001.SZ"], 0.05)
    assert np.isclose(panels["repurch_plan_pct_250d"].loc["2023-02-02", "000001.SZ"], 0.03)
    assert np.isclose(panels["repurch_price_prem_120d"].loc["2023-02-02", "000001.SZ"], 0.40)
    # 无回购股票为 NaN
    assert pd.isna(panels["repurch_plan_yield_250d"].loc["2023-02-02", "000002.SZ"])
