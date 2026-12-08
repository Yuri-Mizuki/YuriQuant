"""基本面慢信号库层入口（转导出 :mod:`research.slow_signal`）。

CLI 消融入口已迁至 :mod:`scripts.evaluation.fundamental_blend`。
"""
from __future__ import annotations

from research.slow_signal import build_slow_panel, load_family_slices, month_lasts

__all__ = ["build_slow_panel", "load_family_slices", "month_lasts"]
