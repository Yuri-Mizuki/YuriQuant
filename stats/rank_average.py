"""截面秩平均 —— 复合信号与集成臂的唯一实现（2026-11-29 收敛）。

此前有 4 份同类实现：``research.alla_common.rank_average``（逐日循环、等权）、
``evaluation.caliber.weighted_rank_average``（向量化、加权）、
``evaluation.horizon_mix.weighted_rank_average``（逐日循环、加权）与
``scripts.pipelines.alla_daily_rank._rank_average_single_day``（单日截面）。
口径相同但各写一份，曾靠「逐位对拍」测试互相锁死。现收敛到本模块：

- :func:`weighted_rank_average`：面板级（date × code），向量化；
- :func:`rank_average_single_day`：单日截面（生产链只需要预测日一行）。

口径：``Σ w_k · rank_pct_k / Σ w_k``，仅在**所有有效（权重 > 0）分量都有值**
的格上输出（取交集）；``min_panels`` 约束当日实际参与的面板数。
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def weighted_rank_average(panels: list[pd.DataFrame],
                          weights: list[float] | None = None,
                          min_panels: int = 1) -> pd.DataFrame:
    """多面板**加权**截面秩平均（``Σ w_k·rank_pct_k / Σ w_k``，交集内输出）。

    Args:
        panels: 同形面板列表（date × code）。
        weights: 与 ``panels`` 对齐；``None`` = 等权。零权重分量不参与、也不约束交集。
        min_panels: 当日至少要有几个面板**出现在自己的索引里**才输出该日
            （缺省 1 = 只要有数据就输出；实验侧集成臂用 2）。

    Raises:
        ValueError: 面板为空、权重长度/符号非法，或全部权重为 0。
    """
    if not panels:
        raise ValueError("weighted_rank_average 需要至少一份面板")
    w = np.ones(len(panels)) if weights is None else np.asarray(weights, float)
    if len(w) != len(panels):
        raise ValueError(f"权重数 {len(w)} 与面板数 {len(panels)} 不一致")
    if np.any(w < 0) or not np.any(w > 0):
        raise ValueError(f"权重须非负且不全为 0：{w}")

    base = panels[0]
    ranks: list[pd.DataFrame] = []
    valid: pd.DataFrame | None = None
    present = pd.Series(0, index=base.index, dtype=int)
    wsum = 0.0
    for p, wi in zip(panels, w):
        if wi == 0:                        # 零权重分量不参与，也不该约束交集
            continue
        q = p.reindex(index=base.index, columns=base.columns)
        ranks.append(wi * q.rank(axis=1, pct=True))
        v = q.notna()
        valid = v if valid is None else (valid & v)
        present = present + base.index.isin(p.index).astype(int)
        wsum += float(wi)
    if not ranks:
        raise ValueError("所有分量权重都是 0，无法构造复合信号")
    out = sum(ranks) / wsum
    out = out.where(valid)
    if int(min_panels) > 1:
        out.loc[present < int(min_panels)] = np.nan
    return out.astype("float32")


def rank_average_single_day(panels: list[pd.DataFrame],
                            min_panels: int = 2,
                            weights: list[float] | None = None) -> pd.Series:
    """单日截面（加权）秩平均（集成臂 h1+h5 合成）。

    对每只股票取其在各模型预测中的截面百分位秩，仅在**有效模型数 >= min_panels**
    且该股在所有入选模型里都有预测（取交集）时求均值，否则不输出。返回与
    ``panels[0].columns`` 同形的 Series（未入选者 NaN）。
    """
    pairs = []
    for p, wgt in zip(panels, weights if weights is not None
                      else [None] * len(panels)):
        row = p.iloc[0] if len(p) else None
        if row is None:
            continue
        r = row.rank(pct=True)
        r = r[~row.isna()]
        pairs.append((r, wgt))
    valid_codes = None
    ranks = []
    for r, _w in pairs:
        ranks.append(r)
        valid_codes = r.index if valid_codes is None else valid_codes.intersection(r.index)
    out = pd.Series(np.nan, index=panels[0].columns, dtype="float32")
    if len(ranks) < min_panels or valid_codes is None or not len(valid_codes):
        return out
    ws = ([w for _r, w in pairs] if weights is not None else None)
    sub = pd.concat([r.reindex(valid_codes) for r in ranks], axis=1).dropna(axis=0)
    if ws is None or len(set(ws)) == 1:
        out.loc[sub.index] = sub.mean(axis=1).astype(np.float32)
    else:
        wv = np.asarray(ws, dtype=float)
        out.loc[sub.index] = ((sub.to_numpy() * wv).sum(axis=1) / wv.sum()
                              ).astype(np.float32)
    return out
