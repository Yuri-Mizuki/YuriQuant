"""行情面板的库层构建入口（2026-11-29 自 scripts/builders/common.py 下沉）。

``load_close_adj`` 是全A复权收盘面板的**唯一**构建入口：此前它在入口层
``scripts.builders.common``，而 ``data.fundamental`` 等库层模块也要用它，
形成「库 → 入口」倒挂。本模块只依赖 ``config`` 与 numpy/pandas，供库层与
入口层共同消费；``scripts.builders.common`` 仅做同名重导出。
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

#: 因子面板/IC 的统一起点（11 个 builder 曾各自复制同一字面量）
KEEP_FROM = "2016-07-01"


def load_close_adj(with_raw: bool = False):
    """全A 复权收盘面板（date×code，float32，KEEP_FROM 起）——builder 唯一构建入口。

    Returns:
        ``close_adj``；``with_raw=True`` 时返回 ``(close_adj, close_raw)``。
    """
    from config import Config

    cache_root = Path(str(Config.cache()["root"]))
    daily = pd.read_parquet(cache_root / "daily_all_a.parquet")
    daily.index = daily.index.set_levels(daily.index.levels[0].normalize(), level=0)
    k0 = pd.Timestamp(KEEP_FROM)
    daily = daily[daily.index.get_level_values(0) >= k0]

    bf = pd.read_parquet(cache_root / "backward_factor.parquet")
    bf.index = bf.index.normalize()
    bf = bf.loc[bf.index >= k0]

    close_raw = daily["close"].unstack()
    # 只保留股票交集：bf 宽表含基金等非股票列，按 bf.columns 反向扩张会把
    # 财务表里的基金一并带进因子面板（2026-09-07 清理 32 只 ETF 列的根源）
    cols = close_raw.columns.intersection(bf.columns)
    close_raw = close_raw.reindex(close_raw.index.intersection(bf.index), columns=cols)
    bf = bf.reindex(index=close_raw.index, columns=close_raw.columns)
    close_adj = (close_raw * bf).astype(np.float32)
    return (close_adj, close_raw) if with_raw else close_adj
