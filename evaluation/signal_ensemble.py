"""定版/多周期融合信号面板构造器（库层）。

CLI 入口已迁至 :mod:`scripts.evaluation.signal_ensemble`。
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from config.log import setup_logging

log = setup_logging("signal_ensemble")


def build_signal_panel(
    pred_dir: Path | str,
    variant: str = "h1020",
    base: dict | None = None,
    exclude_slow: set[str] | None = None,
) -> tuple[pd.DataFrame, dict]:
    """构造定版/多周期融合信号面板（未 shift，收盘可得口径）。

    variant:
        - ``h1h5``: gbdt h1 + h5 等权秩平均
        - ``h1020``: gbdt h1 + h5 + h10 + h20 等权秩平均
        - ``defv``: 0.5·rank(h1020) + 0.5·rank(slow)（定版 h1020⊕s0.5）
    """
    from evaluation.horizon_mix import load
    from research import alla_common as AC

    pred_dir = Path(pred_dir)
    h1, h5 = load(pred_dir, "gbdt__h1"), load(pred_dir, "gbdt__h5")
    if variant == "h1h5":
        sig = AC.rank_average([h1, h5])
    else:
        h10, h20 = load(pred_dir, "gbdt__h10"), load(pred_dir, "gbdt__h20")
        sig = AC.rank_average([h1, h5, h10, h20])

    base_data = base if base is not None else AC.load_base()
    if variant == "defv":
        from evaluation.fundamental_blend import build_slow_panel

        slow, _slow_max, _w = build_slow_panel(
            base_data, sig.index, 24, 2, 0.5, 12,
            exclude_family=exclude_slow or None, log=print)
        sig = 0.5 * sig.rank(axis=1, pct=True) + 0.5 * slow.rank(axis=1, pct=True)
        log.info("定版变体：h1020⊕s0.5 构造完成（slow 面板 %d 日）", slow.shape[0])
    return sig, base_data
