"""
预计算权重策略
==============

把一张「调仓日 × code」的目标权重表适配成 :class:`strategy.base.Strategy`。

用途：凡权重不是由本仓库现算、而是外部给定的场景（组合优化结果、历史持仓
回放、对照臂），都通过本类进 :class:`backtest.VectorBacktest`，无需改造引擎。
本类**不产生观点**，也不读任何配置——纯查表。
"""
from __future__ import annotations

import pandas as pd

from strategy.base import Strategy


class PrecomputedWeightsStrategy(Strategy):
    """按调仓日回放预计算的目标权重；无该日记录则沿用最近一期（持仓）。

    适配语义：查表命中该日则用该行目标权重，否则沿用最近一期（调仓日之间
    持仓不动）；不在表内的 code 权重置 0（含新上市 / 已退出的标的）。
    """

    name = "precomputed_weights"

    def __init__(self, target: pd.DataFrame):
        self.target = target

    def get_weights(self, factor_values: pd.Series) -> pd.Series:
        idx = factor_values.index
        if not len(self.target):
            return pd.Series(0.0, index=idx, dtype=float)
        if factor_values.name in self.target.index:
            row = self.target.loc[factor_values.name]
        else:
            row = self.target.iloc[-1]
        return row.reindex(idx).fillna(0.0).astype(float)
