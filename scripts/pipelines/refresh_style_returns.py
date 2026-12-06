"""Barra 风格收益周/月频守卫刷新（供 ``topping-guard`` 过热降仓使用）。

背景
----
``research.style_returns.style_weekly()`` 默认只要 CSV 存在就直接读缓存，此前没有任何
调度任务传 ``rebuild=True``，也没有任务续算 ``panels_barra/*.parquet``，导致
``factor_returns_weekly.csv`` 长期停留在手工构建日，周频过热降仓静默失效。

守卫逻辑
--------
- 周频目标日 = 行情中「最近一个已完成自然周（W-FRI）」的最后交易日：
  若最新交易日是周五则含本周，否则取上一周的最后一个交易日；
- 月频目标日 = 行情中「最近一个已完成自然月」的最后交易日；
- 若缓存 CSV 已覆盖目标日 → 0 秒跳过；
- 若落后 → 先检查 ``panels_barra`` 是否覆盖目标日（不足则调用
  ``scripts.builders.build_alla_barra_styles --force`` 续算），再重建周/月频 CSV。

用法::

    python -m scripts.pipelines.refresh_style_returns
    python -m scripts.pipelines.refresh_style_returns --dry-run
    python -m scripts.pipelines.refresh_style_returns --force
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config import Config  # noqa: E402
from data.atomic_io import parquet_last_timestamp, parquet_unique_dates  # noqa: E402
from research.alla_common import BASE_DIR  # noqa: E402
from research.barra import DATASET, STYLE_VARS  # noqa: E402
from research.style_returns import FR_MONTHLY, FR_WEEKLY, style_monthly, style_weekly  # noqa: E402
from scripts.common.cli_common import setup_logging  # noqa: E402

log = setup_logging("refresh_style_returns")


def _completed_week_end(tdays: pd.DatetimeIndex) -> pd.Timestamp:
    """最近一个已完成自然周（W-FRI）的最后交易日。"""
    last = pd.Timestamp(tdays[-1])
    if last.weekday() >= 4:
        return last
    cur_per = last.to_period("W-FRI")
    prev = tdays[tdays.to_period("W-FRI") < cur_per]
    return pd.Timestamp(prev[-1]) if len(prev) else last


def _completed_month_end(tdays: pd.DatetimeIndex) -> pd.Timestamp:
    """最近一个已完成自然月的最后交易日。"""
    last = pd.Timestamp(tdays[-1])
    cur_per = last.to_period("M")
    prev = tdays[tdays.to_period("M") < cur_per]
    return pd.Timestamp(prev[-1]) if len(prev) else last


def _csv_last_date(path: Path) -> pd.Timestamp | None:
    if not path.exists():
        return None
    df = pd.read_csv(path, index_col=0, parse_dates=True)
    if df.empty:
        return None
    return pd.Timestamp(df.index.max()).normalize()


def _barra_panels_last_date() -> pd.Timestamp | None:
    root = Path(str(Config.get()["factor_library"]["root"])) / DATASET / "panels_barra"
    if not root.is_dir():
        return None
    dates: list[pd.Timestamp] = []
    for var in STYLE_VARS:
        ts = parquet_last_timestamp(root / f"{var}.parquet")
        if ts is None:
            return None
        dates.append(ts)
    return min(dates) if dates else None


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Barra 风格收益周/月频守卫刷新")
    ap.add_argument("--force", action="store_true", help="忽略守卫强制刷新")
    ap.add_argument("--dry-run", action="store_true", help="仅检查状态，不重算")
    a = ap.parse_args(argv)

    tdays = parquet_unique_dates(BASE_DIR / "close_adj.parquet")
    if len(tdays) == 0:
        log.error("_base/close_adj.parquet 为空")
        return 2

    target_w = _completed_week_end(tdays)
    target_m = _completed_month_end(tdays)
    cur_w = _csv_last_date(FR_WEEKLY)
    cur_m = _csv_last_date(FR_MONTHLY)

    # Barra 截面回归用 t→t+1 前瞻收益，因此周/月表末行日期比行情末日早 1 交易日
    # （如行情到周五 12-04，周表末行落在 12-03，仍同属 W-FRI 本周）⇒ 按 Period 判覆盖。
    need_w = a.force or cur_w is None or cur_w.to_period("W-FRI") < target_w.to_period("W-FRI")
    need_m = a.force or cur_m is None or cur_m.to_period("M") < target_m.to_period("M")
    if not need_w and not need_m:
        log.info("Barra 风格收益已最新（周频 %s 覆盖 %s，月频 %s 覆盖 %s），跳过",
                 cur_w.date(), target_w.to_period("W-FRI"),
                 cur_m.date(), target_m.to_period("M"))
        return 0

    log.info("需要刷新 Barra 风格收益：周频 %s→%s (%s) | 月频 %s→%s (%s)",
             cur_w.date() if cur_w else "无", target_w.date(), "刷" if need_w else "免",
             cur_m.date() if cur_m else "无", target_m.date(), "刷" if need_m else "免")
    if a.dry_run:
        return 0

    target_max = max(target_w, target_m)
    barra_last = _barra_panels_last_date()
    if a.force or barra_last is None or barra_last < target_max:
        log.info("panels_barra 止于 %s < %s，先运行 build_alla_barra_styles --force ...",
                 barra_last.date() if barra_last else "无", target_max.date())
        cmd = [sys.executable, "-m", "scripts.builders.build_alla_barra_styles", "--force"]
        rc = subprocess.call(cmd, cwd=str(ROOT))
        if rc != 0:
            log.error("build_alla_barra_styles 失败（rc=%d）", rc)
            return rc

    if need_w:
        w_df = style_weekly(rebuild=True)
        log.info("周频风格收益已刷新 → %s（末日 %s，%d 周）",
                 FR_WEEKLY, w_df.index.max().date(), len(w_df))
    if need_m:
        m_df = style_monthly(rebuild=True)
        log.info("月频风格收益已刷新 → %s（末日 %s，%d 月）",
                 FR_MONTHLY, m_df.index.max().date(), len(m_df))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
