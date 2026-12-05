"""历史涨跌停/停牌/ST 状态表：独立进程拉取（按月分块、断点续拉）
================================================================

为什么必须独立成脚本（2026-12-05 重写）
--------------------------------------
AmazingData 单账号并发登录上限为 1。父进程持有 SDK 连接时，它 spawn 的子进程
login 会把父进程顶下线（``exit(0)``，静默）。因此这步曾被塞进 ``update_data``
末尾、以「分离式启动 + 不等待」的方式跑——而它指向的模块正是本文件，
历史上被删过一次：子进程每晚启动即 ``No module named`` 退出，父进程看不见，
状态表从 **2026-12-01** 起停止更新，下游剔除率静默掉到 0。

结论：状态表只应由**自己独占 SDK 连接**的进程拉取，不寄生在别人的进程树里。
注册为独立计划任务（``config/schedule.yaml: status_table``，17:40，daily_close 之前——
出榜要用可交易掩码，当日状态必须先就绪）。

用法::

    python -m scripts.ingest.fetch_status_batched            # 从本地末日起补到最近收盘日
    python -m scripts.ingest.fetch_status_batched --dry-run   # 只看缺口，不拉
    python -m scripts.ingest.fetch_status_batched --begin 20220101 --end 20261204

退出码：0 = 已是新鲜的；1 = 仍有缺口或分块失败（计划任务据此报失败，不再静默）。
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config import Config  # noqa: E402
from data.cache import DataCache  # noqa: E402
from data.datasource import create_datasource  # noqa: E402
from data.status_guard import check_status_freshness, status_incremental_begin  # noqa: E402
from data.universe import Universe  # noqa: E402
from scripts.common.cli_common import complete_day_target, setup_logging  # noqa: E402

log = setup_logging("fetch_status")


def _month_chunks(begin: int, end: int) -> list[tuple[int, int]]:
    """把 [begin, end] 切成自然月分块：每块独立落盘，中断后从末日续拉。"""
    b, e = pd.Timestamp(str(begin)), pd.Timestamp(str(end))
    out: list[tuple[int, int]] = []
    cur = b
    while cur <= e:
        stop = min(cur + pd.offsets.MonthEnd(0), e)
        out.append((int(cur.strftime("%Y%m%d")), int(stop.strftime("%Y%m%d"))))
        cur = stop + pd.Timedelta(days=1)
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description="状态表独立拉取（断点续拉）")
    ap.add_argument("--begin", type=int, default=None, help="起始日 YYYYMMDD，默认 config.fetch.begin_date")
    ap.add_argument("--end", type=int, default=None, help="结束日 YYYYMMDD，默认最近已收盘交易日")
    ap.add_argument("--dry-run", action="store_true", help="只报告缺口与分块计划，不访问数据源")
    ap.add_argument("--log-file", default=None, help="同时写日志文件（计划任务用）")
    args = ap.parse_args()

    if args.log_file:
        global log
        log = setup_logging("fetch_status", file=args.log_file)

    cfg = Config.get()
    begin = args.begin or int(cfg["fetch"]["begin_date"])
    # 批大小单一来源：config.fetch.status_table.batch（SDK 对大清单单查会硬崩宿主进程）
    batch = int(cfg.get("fetch", {}).get("status_table", {}).get("batch", 200))

    ds = create_datasource()
    cache = DataCache(ds)
    cache.STATUS_BATCH = max(20, batch)

    cal = cache.get_calendar(begin, args.end)
    if not cal:
        log.error("交易日历为空，无法确定目标日")
        return 2
    target, rolled = complete_day_target(cal, args.end if args.end else cal[-1])
    if rolled:
        log.info("盘中守卫：目标日回退到 %s（今日行情未完整）", target)

    st_begin = status_incremental_begin(begin)
    if st_begin > target:
        log.info("状态表已覆盖至 %s，无需拉取", target)
        return 0

    before = check_status_freshness(target, logger=log)
    chunks = _month_chunks(st_begin, target)
    log.info("状态表补拉 %s -> %s：%d 个分块；当前末日 %s，缺口 %d 个交易日（%s）",
             st_begin, target, len(chunks), before.last_date, before.missing_days,
             before.severity)

    if args.dry_run:
        for b, e in chunks:
            log.info("  计划分块 %s ~ %s", b, e)
        return 0

    uni = Universe(cache)
    codes = uni.get_all_a(target)
    if not codes:
        log.info("本地无全A清单，回退数据源代码表")
        codes = ds.get_code_list("EXTRA_STOCK_A")
    log.info("标的 %d 只，批大小 %d", len(codes), cache.STATUS_BATCH)

    failed = 0
    for b, e in chunks:
        try:
            df = cache.get_history_stock_status(codes, b, e)
            log.info("  分块 %s~%s 完成，返回 %d 行", b, e, len(df))
        except Exception as exc:  # noqa: BLE001 - 单块失败不丢已完成分块
            failed += 1
            log.error("  分块 %s~%s 失败（已落盘分块保留，下次从末日续拉）：%s", b, e, exc)

    after = check_status_freshness(target, logger=log)
    log.info("状态表最终末日 %s，缺口 %d 个交易日（%s）",
             after.last_date, after.missing_days, after.severity)
    if after.is_stale:
        log.error("🚨 状态表仍断更 %d 个交易日：下游 ST/停牌判定不可信", after.missing_days)
        return 1
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
