"""fundamental_common 单元测试（2026-09-11 随双实现收敛建立）。

背景：add_single_quarter / add_ttm_yoy 曾在 HS300 与全A 两个 builder 各持
一份拷贝（同名同职），收敛前用合成季报长表探针证实两版逐位等价
（max|Δ|=0）后合一。本文件把探针固化为回归测试，并覆盖两个口径要点：
Q1 单季 = 累计本身（上年 Q4 不扣减）、跨年 Q2 = 上季累计扣减。
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from data.fundamental import add_single_quarter, add_ttm_yoy


def _quarterly_frame() -> pd.DataFrame:
    """2 码 × 8 季报的合成利润表长表（含缺失）。"""
    rng = np.random.default_rng(7)
    rows = []
    for code in ("000001.SZ", "600519.SH"):
        for y in (2023, 2024):
            for q in (1, 2, 3, 4):
                rows.append({
                    "code": code,
                    "ann_date": pd.Timestamp(f"{y}-{[4, 7, 10, 12][q - 1]}-15"),
                    "report_period": pd.Timestamp(f"{y}-{[3, 6, 9, 12][q - 1]}-30"),
                    "OPERA_REV": float(rng.uniform(1e8, 5e8)) * (1 + 0.1 * q),
                })
    df = pd.DataFrame(rows)
    df.loc[df.sample(5, random_state=1).index, "OPERA_REV"] = np.nan
    return df


def test_single_quarter_q1_equals_cumulative():
    """Q1 单季 = 累计本身（不扣上年 Q4）。"""
    df = _quarterly_frame()
    out = add_single_quarter(df, "OPERA_REV", "sq")
    q1 = out[out["report_period"].dt.month == 3].dropna(subset=["sq"])
    merged = q1.merge(df[["code", "report_period", "OPERA_REV"]],
                      on=["code", "report_period"], suffixes=("", "_cum"))
    assert np.allclose(merged["sq"], merged["OPERA_REV"], equal_nan=True)


def test_single_quarter_q2_deducts_previous_quarter():
    """同年 Q2 单季 = 半年累计 - Q1 累计。"""
    df = _quarterly_frame()
    out = add_single_quarter(df, "OPERA_REV", "sq")
    cum = df.set_index(["code", "report_period"])["OPERA_REV"]
    q2 = out[(out["report_period"].dt.month == 6)].set_index(["code", "report_period"])
    expected = q2.index.map(lambda k: cum.loc[k] - cum.loc[(k[0], pd.Timestamp(f"{k[1].year}-03-30"))])
    assert np.allclose(q2["sq"].values, np.asarray(expected, dtype=float), equal_nan=True)


def test_ttm_and_yoy_present():
    """TTM 列恒有值（累计口径自洽），yoy 列按参数生成。"""
    df = _quarterly_frame()
    out = add_ttm_yoy(df, "OPERA_REV", "ttm", "yoy")
    assert "ttm" in out.columns and "yoy" in out.columns
    base = out.dropna(subset=["ttm"])
    assert len(base) > 0 and base["yoy"].notna().any()
    # 无 yoy 列时不出该列
    out2 = add_ttm_yoy(df, "OPERA_REV", "ttm", None)
    assert "ttm" in out2.columns and "yoy" not in out2.columns


def test_missing_field_returns_original():
    """字段缺失时原样返回并告警（不抛异常）。"""
    df = _quarterly_frame()
    out = add_single_quarter(df, "NOT_EXIST", "sq")
    assert list(out.columns) == list(df.columns)
    out2 = add_ttm_yoy(df, "NOT_EXIST", "ttm", None)
    assert list(out2.columns) == list(df.columns)


def test_normalize_financial_preserves_statement_types_and_same_day_periods():
    """_normalize_financial 不得按 (code, ann_date) 丢弃 st=1 合并累计或同日年报。"""
    from data.datasource import AmazingDataSource

    ds = object.__new__(AmazingDataSource)
    raw = pd.DataFrame([
        # 2018-04-28 同日披露年报+一季报，且 st=1 在前、st=6 母公司在后
        {"MARKET_CODE": "600519.SH", "ACTUAL_ANN_DATE": "20180428",
         "REPORTING_PERIOD": "20171231", "STATEMENT_TYPE": "1",
         "REPORT_TYPE": "4", "OPERA_REV": 582e8},
        {"MARKET_CODE": "600519.SH", "ACTUAL_ANN_DATE": "20180428",
         "REPORTING_PERIOD": "20180331", "STATEMENT_TYPE": "1",
         "REPORT_TYPE": "1", "OPERA_REV": 175e8},
        {"MARKET_CODE": "600519.SH", "ACTUAL_ANN_DATE": "20180428",
         "REPORTING_PERIOD": "20180331", "STATEMENT_TYPE": "6",
         "REPORT_TYPE": "1", "OPERA_REV": 60e8},
        {"MARKET_CODE": "600519.SH", "ACTUAL_ANN_DATE": "20180428",
         "REPORTING_PERIOD": "20180331", "STATEMENT_TYPE": "7",
         "REPORT_TYPE": "1", "OPERA_REV": 60e8},
    ])
    out = ds._normalize_financial(raw)
    assert len(out) == 4
    st1 = out[out["statement_type"] == "1"]
    assert len(st1) == 2
    assert set(st1["report_period"]) == {pd.Timestamp("2017-12-31"), pd.Timestamp("2018-03-31")}


def test_ttm_and_sq_filter_consolidated_cumulative_and_block_st4_lookahead():
    """TTM 与单季拆解只用合并累计(1/5)，屏蔽母公司(6/7)、单季(2)与次年重述(4)。"""
    from data.fundamental import select_consolidated_cumulative

    rows = [
        # 2023 Q1..Q4 合并累计 st=1（单调累加 100/220/350/500）
        {"code": "A", "ann_date": pd.Timestamp("2023-04-20"), "report_period": pd.Timestamp("2023-03-31"), "statement_type": "1", "OPERA_REV": 100.0},
        {"code": "A", "ann_date": pd.Timestamp("2023-08-20"), "report_period": pd.Timestamp("2023-06-30"), "statement_type": "1", "OPERA_REV": 220.0},
        {"code": "A", "ann_date": pd.Timestamp("2023-10-20"), "report_period": pd.Timestamp("2023-09-30"), "statement_type": "1", "OPERA_REV": 350.0},
        {"code": "A", "ann_date": pd.Timestamp("2024-04-20"), "report_period": pd.Timestamp("2023-12-31"), "statement_type": "1", "OPERA_REV": 500.0},
        # 污染行：同日母公司累计 st=6、合并单季 st=2、以及 2024 年重述 2023Q1 的 st=4（若误用会污染 TTM）
        {"code": "A", "ann_date": pd.Timestamp("2023-04-20"), "report_period": pd.Timestamp("2023-03-31"), "statement_type": "6", "OPERA_REV": 30.0},
        {"code": "A", "ann_date": pd.Timestamp("2023-08-20"), "report_period": pd.Timestamp("2023-06-30"), "statement_type": "2", "OPERA_REV": 120.0},
        {"code": "A", "ann_date": pd.Timestamp("2024-04-25"), "report_period": pd.Timestamp("2023-03-31"), "statement_type": "4", "OPERA_REV": 999.0},
        # 2024 Q1 合并累计 st=1 = 130 → TTM 应为 130 + 500 - 100 = 530（不是 130+500-999）
        {"code": "A", "ann_date": pd.Timestamp("2024-04-25"), "report_period": pd.Timestamp("2024-03-31"), "statement_type": "1", "OPERA_REV": 130.0},
        # 纯母公司无合并报表的标的 B → 允许回退到 st=6
        {"code": "B", "ann_date": pd.Timestamp("2023-04-20"), "report_period": pd.Timestamp("2023-03-31"), "statement_type": "6", "OPERA_REV": 50.0},
    ]
    df = pd.DataFrame(rows)
    filtered = select_consolidated_cumulative(df)
    assert set(filtered.loc[filtered["code"] == "A", "statement_type"]) == {"1"}
    assert set(filtered.loc[filtered["code"] == "B", "statement_type"]) == {"6"}

    out = add_ttm_yoy(filtered, "OPERA_REV", "ttm", "yoy")
    q1_24 = out[(out["code"] == "A") & (out["report_period"] == pd.Timestamp("2024-03-31"))]
    assert np.isclose(q1_24["ttm"].iloc[0], 530.0)
    assert np.isclose(q1_24["yoy"].iloc[0], 0.30)

    out_sq = add_single_quarter(filtered, "OPERA_REV", "sq")
    q2_23 = out_sq[(out_sq["code"] == "A") & (out_sq["report_period"] == pd.Timestamp("2023-06-30"))]
    assert np.isclose(q2_23["sq"].iloc[0], 120.0)


def test_build_pit_panel_prefers_st1_and_latest_period_on_same_ann_date():
    """同日多报表时 build_pit_panel 优先最新 report_period 与合并累计 st=1。"""
    from data.financials import build_pit_panel

    df = pd.DataFrame([
        # 同日披露年报 st=1 (500) 与一季报 st=1 (130) 与一季报母公司 st=6 (999 故意更大测不靠字段大小蒙混)
        {"code": "A", "ann_date": pd.Timestamp("2024-04-25"), "report_period": pd.Timestamp("2023-12-31"), "statement_type": "1", "V": 500.0},
        {"code": "A", "ann_date": pd.Timestamp("2024-04-25"), "report_period": pd.Timestamp("2024-03-31"), "statement_type": "1", "V": 130.0},
        {"code": "A", "ann_date": pd.Timestamp("2024-04-25"), "report_period": pd.Timestamp("2024-03-31"), "statement_type": "6", "V": 999.0},
    ])
    cal = pd.bdate_range("2024-04-24", "2024-04-26")
    panel = build_pit_panel(df, cal, "V")
    assert np.isnan(panel.loc[pd.Timestamp("2024-04-24"), "A"])
    assert np.isclose(panel.loc[pd.Timestamp("2024-04-25"), "A"], 130.0)
