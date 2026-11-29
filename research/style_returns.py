"""Barra 风格收益时序（月频 / 周频）—— 唯一真源。

把「日频收益 → 月/周频复利」与「13 风格组合收益」收敛到一处，供
``scripts.portfolio.style_attribution``（归因）、``scripts.portfolio.breadth_alpha``
（公平基准）、``research.topping_overlay``（过热降仓择时）共用。

口径：风格收益来自 :func:`research.barra.run_factor_returns` 的逐日 WLS 截面因子
收益（申万一级哑变量并入回归 ⇒ 已行业中性），日频复利到月/周。缓存落
``reports/``，缺失时现场重算（月频约 3~5 分钟，周频同）。
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from research.barra import (
    STYLE_VARS,
    load_barra_inputs,
    run_factor_returns,
)

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports" / "style_attribution"
FR_MONTHLY = OUT / "factor_returns_monthly.csv"
FR_WEEKLY = ROOT / "reports" / "topping_risk" / "factor_returns_weekly.csv"


def month_last(idx: pd.DatetimeIndex) -> pd.Series:
    """每个自然月的**实际最后交易日**（``resample("ME")`` 给的是日历月末，会错位）。"""
    per = idx.to_period("M")
    return pd.Series(idx, index=per).groupby(level=0).last()


def week_last(idx: pd.DatetimeIndex) -> pd.Series:
    """每个自然周（``W-FRI``）的**实际最后交易日**（节假日短周也对齐到真实末日）。"""
    per = idx.to_period("W-FRI")
    return pd.Series(idx, index=per).groupby(level=0).last()


def to_monthly(daily: pd.Series) -> pd.Series:
    """日收益 → 月收益，索引换成实际最后交易日。"""
    per = daily.index.to_period("M")
    m = (1 + daily.fillna(0.0)).groupby(per).prod() - 1
    m.index = pd.DatetimeIndex(month_last(daily.index).reindex(m.index).to_numpy())
    return m


def to_weekly(daily: pd.Series) -> pd.Series:
    """日收益 → 周收益（周内复利），索引换成该周实际最后交易日。"""
    per = daily.index.to_period("W-FRI")
    w = (1 + daily.fillna(0.0)).groupby(per).prod() - 1
    w.index = pd.DatetimeIndex(week_last(daily.index).reindex(w.index).to_numpy())
    return w


def _style_factor_returns() -> pd.DataFrame:
    """逐日 WLS 因子收益（``sty:*`` 列，已行业中性）及其回归 meta。"""
    inputs = load_barra_inputs()
    fr = run_factor_returns(inputs, begin="2018-12-01")
    sty_cols = [c for c in fr.columns if c.startswith("sty:")]
    if len(sty_cols) != len(STYLE_VARS):
        raise RuntimeError(
            f"风格因子列缺失：{set(STYLE_VARS) - {c[4:] for c in sty_cols}}")
    return fr


def style_monthly(rebuild: bool = False) -> pd.DataFrame:
    """13 个风格的月度组合收益（Barra WLS 因子收益 → 月频复利）。"""
    if FR_MONTHLY.exists() and not rebuild:
        return pd.read_csv(FR_MONTHLY, index_col=0, parse_dates=True)

    fr = _style_factor_returns()
    sty_cols = [c for c in fr.columns if c.startswith("sty:")]
    out = pd.DataFrame({c[4:]: to_monthly(fr[c]) for c in sty_cols})
    meta = fr.attrs.get("meta")
    if meta is not None:
        OUT.mkdir(parents=True, exist_ok=True)
        meta.to_csv(OUT / "factor_regression_meta.csv")
    OUT.mkdir(parents=True, exist_ok=True)
    out.to_csv(FR_MONTHLY)
    return out


def style_weekly(rebuild: bool = False) -> pd.DataFrame:
    """13 个风格的**周频**组合收益（Barra WLS 日频因子收益 → 周内复利）。

    与 :func:`style_monthly` 同源（逐日 WLS、已行业中性），只换聚合频率。
    缓存 ``reports/topping_risk/factor_returns_weekly.csv``（重算约 3~5 分钟）。
    """
    if FR_WEEKLY.exists() and not rebuild:
        return pd.read_csv(FR_WEEKLY, index_col=0, parse_dates=True)

    fr = _style_factor_returns()
    sty_cols = [c for c in fr.columns if c.startswith("sty:")]
    out = pd.DataFrame({c[4:]: to_weekly(fr[c]) for c in sty_cols})
    FR_WEEKLY.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(FR_WEEKLY)
    return out
