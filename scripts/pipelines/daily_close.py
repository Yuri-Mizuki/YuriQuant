"""统一盘后日更流水线（替代原 7 个傍晚碎片计划任务，单一入口串行编排）。

按真实数据依赖串行执行，避免 AmazingData SDK 单账号并发撞车与下游抢跑（共 11 步）：

1.  ``etf_daily``     ETF 50 只池日线/复权/份额/IOPV（SDK）
2.  ``sdk_events``    两融/龙虎榜/大宗/质押/预告/快报/解禁增量（SDK）
3.  ``update_data``   全 A 日线/复权/财报/状态表增量（SDK）
4.  ``data_contract`` 数据湖契约快速体检（财报 st=1 / IC 列齐 / 覆盖层洁净）
5.  ``altdata``       akshare 另类数据 7 表（独立容错，不影响出榜）
6.  ``base_prep``     基础面板（复权价/掩码/基准）续到最近交易日（``scripts.pipelines.base_prep``）
7.  ``daily_rank``    全 A 每日出榜（一次产 ``_defv`` + ``_solo`` 两份，只读缓存不拉数）
8.  ``yqcore_live``   K8 纸面账户按最新收盘重估
9.  ``prod_ic``       生产实盘 IC / 风格漂移监控
10. ``factor_health`` 因子库 IC 漂移体检
11. ``site_data``     导出统一前端控制台 JSON（``reports/site/data/*.json``）

每步独立子进程隔离运行。``critical`` 步骤（``update_data`` / ``base_prep`` /
``daily_rank``）失败即中止下游并记 skipped——数据没更、面板没续就别拿旧缓存出榜；
非关键步骤失败记 ERROR 后继续。任意步骤失败最终返回非零退出码，供
``task_scheduler doctor`` 检出。

用法::

    python -m scripts.pipelines.daily_close --dry-run
    python -m scripts.pipelines.daily_close --log-file logs\\daily_close_{date}.log
    python -m scripts.pipelines.daily_close --only daily_rank,yqcore_live,site_data
"""
from __future__ import annotations

import argparse
import logging
import os
import subprocess
import sys
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from scripts.common.cli_common import setup_logging
from scripts.ingest.update_data import ALL_A_ARGV

ROOT = Path(__file__).resolve().parents[2]
log = setup_logging("daily_close")


@dataclass(frozen=True)
class Step:
    key: str
    label: str
    module: str
    args: tuple[str, ...]
    timeout_s: int
    #: 关键步骤：失败即中止后续。下游（出榜 / 持仓重估 / 导出）强依赖其产物，
    #: 继续跑只会拿**陈旧数据静默出榜** —— 比当天不出更危险（2026-12-05 就是
    #: update_data 中途被终止，若无这道闸，daily_rank 会用 12-03 的缓存出 12-04 的榜）。
    critical: bool = False


STEPS: tuple[Step, ...] = (
    Step("etf_daily", "ETF 日更", "scripts.ingest.update_etf", (), 1800),
    Step("sdk_events", "SDK 事件表日更", "scripts.ingest.update_sdk_events",
         ("--tables", "all"), 5400),
    # 参数口径来自 update_data.ALL_A_ARGV（单一来源）：全A 必须显式 --pool all_a，
    # 默认池是 hs300；分钟线必须显式关掉，否则 4 年全A 量级会把预算吃满。
    Step("update_data", "全A基础数据日更", "scripts.ingest.update_data",
         ALL_A_ARGV, 3600, critical=True),
    Step("data_contract", "数据湖契约快速体检", "scripts.pipelines.data_contract",
         ("--mode", "quick"), 120),
    Step("altdata", "另类数据日更", "scripts.pipelines.fetch_altdata_daily",
         ("--tables", "all"), 5400),
    # 基础面板（复权价 / 掩码 / 基准）此前只在每月 06:00 的 rebuild_panels 里重建，
    # 目标是「上一个自然月最后交易日」⇒ 月中永远追不上当日行情。纸面账户是「回测
    # 重放」，价格与掩码缺一天就只能标到上月末（2026-12-06 事故：行情到 12-04，
    # 账户静默停在 11-30）。prep 只依赖 daily_all_a，87s 跑完，故并入盘后。
    # critical：daily_rank 直接 load_base()（收盘/掩码/市值），面板不新则出榜静默
    # 用旧价——正是 2026-12-06 事故的形态，故与 update_data / daily_rank 同级阻断。
    Step("base_prep", "基础面板续到最近交易日", "scripts.pipelines.base_prep",
         (), 1200, critical=True),
    # 不带 --preset：缺省 = 生产出齐两份榜（breadth 吃 _defv、K8 纸面账户吃 _solo）
    Step("daily_rank", "全A每日出榜(defv+solo)", "scripts.pipelines.alla_daily_rank",
         (), 5400, critical=True),
    # 纸面账户 = 回测重放到最新交易日（同一策略/成本/整手/周频 overlay），
    # 不再走 solo_live 那套自己算权重、零成本的并行实现。
    Step("yqcore_live", "K8 纸面账户（回测重放）", "scripts.live.paper_run",
         ("--capital", "100000"), 1800),
    Step("prod_ic", "生产实盘IC/风格监控", "scripts.reporting.monitor_production_ic",
         ("--no-overlap-check",), 600),
    Step("factor_health", "因子库IC漂移体检", "scripts.reporting.monitor_factor_health",
         (), 600),
    Step("site_data", "前端控制台数据导出", "scripts.reporting.export_site_data", (), 300),
)


def _prune_old_logs(log_dir: Path, keep_days: int = 14) -> int:
    """清理超过 keep_days 天的历史日志文件（静默容错）。"""
    if not log_dir.exists() or keep_days <= 0:
        return 0
    cutoff = time.time() - keep_days * 86400
    removed = 0
    for p in log_dir.iterdir():
        if p.is_file() and p.suffix == ".log":
            try:
                if p.stat().st_mtime < cutoff:
                    p.unlink()
                    removed += 1
            except OSError:
                pass
    return removed


def _attach_file_log(template: str) -> Path:
    path = Path(template.replace("{date}", datetime.now().strftime("%Y%m%d")))
    if not path.is_absolute():
        path = ROOT / path
    path.parent.mkdir(parents=True, exist_ok=True)
    fh = logging.FileHandler(path, encoding="utf-8")
    fh.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(message)s"))
    log.addHandler(fh)
    return path


def _run_step(step: Step, *, dry_run: bool, log_path: Path | None) -> tuple[int, float]:
    cmd = [sys.executable, "-m", step.module, *step.args]
    # 子进程显式 UTF-8：否则它按控制台 GBK 输出，写进 UTF-8 日志句柄全是乱码，
    # 排障时连步骤名都读不出来。
    env = {**os.environ, "PYTHONIOENCODING": "utf-8", "PYTHONUTF8": "1"}
    t0 = time.time()
    if dry_run:
        log.info("[dry-run] %-12s %s", step.key, " ".join(cmd))
        return 0, 0.0
    log.info("=== [%s] %s 开始 ===", step.key, step.label)
    try:
        if log_path is not None:
            with log_path.open("a", encoding="utf-8") as fp:
                proc = subprocess.run(
                    cmd, cwd=str(ROOT), stdout=fp, stderr=subprocess.STDOUT,
                    timeout=step.timeout_s, check=False, env=env,
                )
        else:
            proc = subprocess.run(
                cmd, cwd=str(ROOT), timeout=step.timeout_s, check=False, env=env,
            )
        rc = int(proc.returncode)
    except subprocess.TimeoutExpired:
        log.error("=== [%s] 超时（>%ds）强制终止 ===", step.key, step.timeout_s)
        rc = 124
    except Exception as exc:  # noqa: BLE001
        log.exception("=== [%s] 启动异常: %s ===", step.key, exc)
        rc = 1
    dt = time.time() - t0
    if rc == 0:
        log.info("=== [%s] 完成（%.1fs）===", step.key, dt)
    else:
        log.error("=== [%s] 失败 rc=%d（%.1fs）===", step.key, rc, dt)
    return rc, dt


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="YuriQuant 统一盘后日更流水线")
    ap.add_argument("--dry-run", action="store_true", help="只打印执行计划，不运行")
    ap.add_argument("--only", default="", help="仅跑指定步骤（逗号分隔）")
    ap.add_argument("--skip", default="", help="跳过指定步骤（逗号分隔）")
    ap.add_argument("--log-file", default="", help="汇总日志路径（支持 {date}）")
    args = ap.parse_args(argv)

    log_path = _attach_file_log(args.log_file) if args.log_file else None
    if not args.dry_run:
        pruned = _prune_old_logs(ROOT / "logs", keep_days=14)
        if pruned:
            log.info("自动清理过期日志：%d 个（>14 天）", pruned)
    only = {s.strip() for s in args.only.split(",") if s.strip()}
    skip = {s.strip() for s in args.skip.split(",") if s.strip()}
    selected = [s for s in STEPS if (not only or s.key in only) and s.key not in skip]
    if not selected:
        log.error("没有匹配到任何步骤（可用：%s）", ",".join(s.key for s in STEPS))
        return 2

    t0 = time.time()
    results: list[tuple[Step, int, float]] = []
    skipped: list[str] = []
    for i, step in enumerate(selected):
        rc, dt = _run_step(step, dry_run=args.dry_run, log_path=log_path)
        results.append((step, rc, dt))
        if rc != 0 and step.critical:
            skipped = [x.key for x in selected[i + 1:]]
            log.error("关键步骤 [%s] 失败 ⇒ 中止后续 %d 步（%s）。"
                      "下游会拿陈旧数据静默出榜，宁可当天不出。",
                      step.key, len(skipped), ",".join(skipped) or "-")
            break

    failed = [s.key for s, rc, _ in results if rc != 0]
    log.info("---------------- 盘后流水线汇总（总耗时 %.1fs）----------------", time.time() - t0)
    for step, rc, dt in results:
        tag = "OK" if rc == 0 else f"FAIL(rc={rc})"
        log.info("  %-12s %-18s %8.1fs  %s", step.key, step.label, dt, tag)
    if skipped:
        log.warning("  跳过（关键步骤失败）：%s", ",".join(skipped))
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
