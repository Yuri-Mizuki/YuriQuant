"""每日信号步骤：把**当日（及缺失交易日）**生产信号截面写进落盘面板（``p2_focus_a15`` / ``p2_g80r20``）。

为什么单独一步
--------------
此前这一步是 ``alla_daily_rank``（出榜）的副作用——展示脚本顺手 upsert 面板，
于是出榜漏跑账户就停更、出榜换口径账户就换选股。2026-12-06 重构后拆开：

- ``predict_daily`` = 模型预测生产者（增量续算 8 份 ``gbdt/ridge__h*`` 面板）
- 本脚本 = 复合信号生产者（按最新模型预测 + 市值 + 慢分合成 ``p2_g80r20`` 与 ``p2_focus_a15``，
  **默认拒绝拿落后模型预测静默写假截面**）
- ``alla_daily_rank`` = 下游消费者（只读面板出 ranking/picks）

链路位置：``base_prep`` → ``predict_daily`` → **本步** → ``daily_rank`` → ``yqcore_live``。

用法::

    python -m scripts.pipelines.signal_daily                     # 缺省 = 补齐至缓存最新交易日
    python -m scripts.pipelines.signal_daily --date 20261204
    python -m scripts.pipelines.signal_daily --force             # 强制重算目标日
    python -m scripts.pipelines.signal_daily --dry-run           # 只算不写
"""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config import Config  # noqa: E402
from data.atomic_io import parquet_last_timestamp, parquet_unique_dates  # noqa: E402
from research.focus_portfolio import DEFAULT_PRED_DIR, upsert_daily_panel  # noqa: E402
from research.signal_daily import (  # noqa: E402
    PANELS,
    build_defv_row,
    build_focus_row,
    build_p2_g80r20_row,
    pred_dir_of,
)

log = logging.getLogger("signal_daily")


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s",
                        datefmt="%H:%M:%S")
    ap = argparse.ArgumentParser(description="每日信号截面 → p2_g80r20 / p2_focus_a15 面板")
    ap.add_argument("--date", default=None, help="YYYYMMDD，缺省 = 缓存最新交易日")
    ap.add_argument("--pred-dir", default=str(DEFAULT_PRED_DIR))
    ap.add_argument("--force", action="store_true", help="即使面板已覆盖也强制重算目标日（含中间缺日）")
    ap.add_argument("--allow-stale", action="store_true",
                    help="允许模型面板落后时继续沿用旧截面（默认拒绝，防止静默拷贝旧预测）")
    ap.add_argument("--dry-run", action="store_true", help="只算不写")
    a = ap.parse_args(argv)

    pdir = pred_dir_of(a.pred_dir)
    focus_fp = pdir / PANELS["p2_focus_a15"]
    g80_fp = pdir / PANELS["p2_g80r20"]
    defv_fp = pdir / PANELS["p2_defv"]

    asof = pd.Timestamp(a.date) if a.date else None
    daily_fp = Path(str(Config.cache()["root"])) / "daily_all_a.parquet"
    tdays = parquet_unique_dates(daily_fp, asof=asof)
    if len(tdays) == 0:
        log.error("daily_all_a.parquet 无可用交易日")
        return 2
    target = pd.Timestamp(tdays[-1])

    if a.date:
        # 显式指定单日时仅处理该日
        dates_to_write = pd.DatetimeIndex([target])
    else:
        last_focus = parquet_last_timestamp(focus_fp)
        last_g80 = parquet_last_timestamp(g80_fp)
        last_defv = parquet_last_timestamp(defv_fp)
        existing_last = [d for d in (last_focus, last_g80, last_defv) if d is not None]
        last_common = min(existing_last) if existing_last else None
        if last_common is None:
            dates_to_write = pd.DatetimeIndex([target])
        else:
            dates_to_write = tdays[tdays > last_common]
            if len(dates_to_write) == 0 and a.force:
                dates_to_write = pd.DatetimeIndex([target])

    if len(dates_to_write) == 0:
        log.info("p2_focus_a15 / p2_g80r20 / p2_defv 已覆盖至 %s，跳过", target.date())
        return 0

    for ts in dates_to_write:
        ts = pd.Timestamp(ts)
        g80_row, g80_meta = build_p2_g80r20_row(ts, a.pred_dir)
        focus_row, meta = build_focus_row(ts, a.pred_dir)
        defv_row, defv_meta = build_defv_row(ts, a.pred_dir, base_row=g80_row)

        n = int(focus_row.notna().sum())
        if n == 0:
            log.error("预测日 %s 无任何有效信号分；模型面板日期 %s",
                      ts.date(), meta.get("panel_dates"))
            return 2
        if meta.get("panel_lag"):
            msg = (
                f"模型预测面板落后/不齐（请求 {ts.date()}，实际 {meta.get('panel_dates')}）——"
                f"先跑 `python -m scripts.pipelines.predict_daily --date {ts:%Y%m%d}`"
            )
            if not a.allow_stale:
                log.error("❌ %s（传 --allow-stale 可显式放行）", msg)
                return 2
            log.warning("⚠️ %s（已按 --allow-stale 放行）", msg)

        if a.dry_run:
            log.info("[dry-run] %s: n_g80r20=%d n_focus=%d n_defv=%d（未写盘）",
                     ts.date(), int(g80_row.notna().sum()), n, int(defv_row.notna().sum()))
        else:
            upsert_daily_panel(ts, g80_row.astype("float32"), path=g80_fp)
            path = upsert_daily_panel(ts, focus_row, path=focus_fp)
            upsert_daily_panel(ts, defv_row, path=defv_fp)
            log.info("信号写入 %s | n_g80r20=%d | n_focus=%d | n_defv=%d(%s) | 模型面板日 %s → %s",
                     ts.date(), int(g80_row.notna().sum()), n, int(defv_row.notna().sum()),
                     defv_meta.get("slow_neu_source"), g80_meta.get("panel_date"), path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
