"""在市掩码 —— 非量价因子前向填充不得越出上市区间。

PIT 展开（财报 / 股东 / 事件 / 两融…）按 ``ann_date`` 前向填充到交易日，
天然会把最后一条记录一路填到样本末端：退市股在退市之后仍然"有值"，上市前
也可能被更早的记录填上。这些格子既没有行情也没有前瞻收益，却会：

- 把``coverage``（原始非空率）抬高，让覆盖率看起来健康；
- 让回测在无行情的退市票上留下冻结权重；
- 污染中性化 / 行业对齐。

「在市」定义 = ``daily_all_a`` 中该代码的首个交易日 ≤ 当日 ≤ 末个交易日
（末行近似退市/长期停牌边界）。不在该表里的代码（测试合成代码、非股票列）
一律视为在市，避免误伤。

本模块只做 IO 与对齐，不修改因子语义；调用方在 ffill 之后 ``where(mask)``。
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from config import Config

#: 按 cache root 缓存上市区间（code → first/last），进程内只读一次
_BOUNDS_CACHE: dict[str, pd.DataFrame | None] = {}


def load_listing_bounds(cache_root: str | Path | None = None) -> pd.DataFrame | None:
    """代码 → (first, last) 交易区间；缓存缺失返回 None。"""
    root = Path(str(cache_root or Config.cache()["root"]))
    key = str(root)
    if key in _BOUNDS_CACHE:
        return _BOUNDS_CACHE[key]

    p = root / "daily_all_a.parquet"
    if not p.exists():
        _BOUNDS_CACHE[key] = None
        return None
    try:
        idx = pd.read_parquet(p, columns=[]).index
    except Exception:  # noqa: BLE001  少数 pandas 版本不接受空 columns
        idx = pd.read_parquet(p).index
    if not isinstance(idx, pd.MultiIndex) or idx.nlevels < 2:
        _BOUNDS_CACHE[key] = None
        return None

    dates = pd.DatetimeIndex(idx.get_level_values(0)).normalize()
    codes = pd.Index(idx.get_level_values(1))
    g = pd.DataFrame({"date": dates.to_numpy(), "code": codes.to_numpy()}) \
        .groupby("code")["date"].agg(["min", "max"])
    g.columns = ["first", "last"]
    _BOUNDS_CACHE[key] = g
    return g


def in_market_mask(index, columns, cache_root: str | Path | None = None
                   ) -> pd.DataFrame | None:
    """(date, code) 在市布尔面板；bounds 不可用时返回 None。

    未知代码（不在 ``daily_all_a``）保持 True —— 测试合成池 / 非股票列不应被
    掩成空面板。
    """
    bounds = load_listing_bounds(cache_root)
    if bounds is None or bounds.empty:
        return None

    idx = pd.DatetimeIndex(index).normalize()
    cols = pd.Index(columns)
    mask = pd.DataFrame(True, index=idx, columns=cols)
    known = cols.intersection(bounds.index)
    if len(known) == 0:
        return mask

    first = bounds.loc[known, "first"].to_numpy()
    last = bounds.loc[known, "last"].to_numpy()
    d = idx.to_numpy()
    sub = (d[:, None] >= first[None, :]) & (d[:, None] <= last[None, :])
    mask.loc[:, known] = sub
    return mask


__all__ = ["in_market_mask", "load_listing_bounds"]
