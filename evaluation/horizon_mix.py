"""horizon 混合口径工具（库层）。

CLI 消融入口已迁至 :mod:`scripts.evaluation.horizon_mix`。
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd


def load(pred_dir: Path, name: str) -> pd.DataFrame:
    """读取指定预测目录下的 ``pred/{name}.parquet`` 宽表面板。"""
    return pd.read_parquet(pred_dir / "pred" / f"{name}.parquet")
