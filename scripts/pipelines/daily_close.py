"""统一盘后日更流水线（替代原 7 个傍晚碎片计划任务，单一入口串行编排）。

按真实数据依赖串行执行，避免 AmazingData SDK 单账号并发撞车与下游抢跑（共 16 步）：

1.  ``etf_daily``     ETF 50 只池日线/复权/份额/IOPV（SDK）
2.  ``sdk_events``    策略实需 SDK 事件表增量（两融/龙虎榜/质押/预告/快报）
3.  ``update_data``   全 A 日线/复权/财报/股本/分红/股东增量（SDK）
4.  ``status_table``  涨跌停/停牌/ST 状态表增量（SDK，独立子进程独占连接）
5.  ``min5_daily``    全 A 5 分钟 K 线增量同步 + MinutePanelStore 追加（供 ``fd_minute``/``im_*``）
6.  ``data_contract`` 数据湖契约快速体检（财报 st=1 / IC 列齐 / 覆盖层洁净）
7.  ``altdata``       巨潮董监高增减持增量（``cninfo_holder``，供 ``inc_pure`` 使用）
8.  ``base_prep``     基础面板（复权价/掩码/基准）续到最近交易日（``scripts.pipelines.base_prep``）
9.  ``style_returns`` Barra 风格收益周/月频守卫刷新（供 ``topping-guard`` 降仓用）
10. ``predict_daily`` 日频增量模型推理 → 8 份 ``gbdt/ridge__h{1,5,10,20}`` 预测面板
11. ``signal_daily``  当日复合信号截面 → ``p2_g80r20`` / ``p2_focus_a15`` / ``p2_defv`` 面板
12. ``yqcore_live``   全 A 三档纸面账户不可变增量账本推进（k8 / k15 / breadth）
13. ``etf_live``      ETF 信号刷新与纸面账户自动建仓/重估（幂等）
14. ``inc_pure_live`` 增持事件 H=20/H=10 双轨纸面账户自动推进（幂等）
15. ``prod_ic``       生产实盘 IC / 风格漂移监控（直读 ``p2_defv`` 信号面板）
16. ``site_data``     导出统一前端控制台 JSON（含按策略单一真源派生的打分出榜）

注：原独立 ``daily_rank``（双轨 CSV 出榜）已由 ``site_data`` 直接从策略信号面板 + 规则配置派生；
原日频 ``factor_health``（1114 因子体检）已降频移入月度 ``rebuild_panel_library``。

每步独立子进程隔离运行。``critical`` 步骤（``update_data`` / ``base_prep`` /
``predict_daily`` / ``signal_daily``）失败即中止下游并记 skipped——
数据没更、模型没推、信号没写，就别拿旧缓存推进实盘或导出；非关键步骤失败记 ERROR 后继续。任意步骤失败最终返回非零退出码，供
``task_scheduler doctor`` 检出。

用法::

    python -m scripts.pipelines.daily_close --dry-run
    python -m scripts.pipelines.daily_close --log-file logs\\daily_close_{date}.log
    python -m scripts.pipelines.daily_close --only signal_daily,yqcore_live,site_data
"""
from __future__ import annotations

import argparse
import datetime as _dt
import os
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path

from scripts.common.cli_common import attach_file_log, setup_logging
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
    # 仅保留策略实需的 5 张 SDK 事件表（p2_online y2026 用两融/龙虎榜/预告/快报，出榜用质押）；
    # 无增量的大宗（block_trading）与解禁（equity_restricted）已移出日更链。
    Step("sdk_events", "SDK 实需事件表日更", "scripts.ingest.update_sdk_events",
         ("--tables", "margin_detail,long_hu_bang,equity_pledge_freeze,profit_notice,profit_express"), 1800),
    # 参数口径来自 update_data.ALL_A_ARGV（单一来源）：全A 必须显式 --pool all_a，
    # 默认池是 hs300；分钟线必须显式关掉，否则 4 年全A 量级会把预算吃满。
    Step("update_data", "全A基础数据日更", "scripts.ingest.update_data",
         ALL_A_ARGV, 3600, critical=True),
    # 涨跌停/停牌/ST 状态表增量：作为独立子进程串行执行，独占 SDK 连接不撞车，
    # 且直接位于 base_prep 之前确保可交易掩码拿到当日状态（原 17:40 独立计划任务已收口至此）。
    Step("status_table", "涨跌停/停牌/ST状态表增量", "scripts.ingest.fetch_status_batched",
         (), 1800),
    # 全A 5分钟K线盘后单日增量（仅拉当日 ~25 万行 ≈ 20s，同步更新 MinutePanelStore 供高频因子在线日更）
    Step("min5_daily", "全A 5分钟K线增量", "scripts.ingest.fetch_minute_all",
         ("--sync-daily",), 1800),
    Step("data_contract", "数据湖契约快速体检", "scripts.pipelines.data_contract",
         ("--mode", "quick"), 120),
    # 仅保留 inc_pure 强依赖的巨潮董监高增减持表（其余 6 张另类表三条主力策略均未使用，已移出日更链）
    Step("altdata", "巨潮增减持日更(inc_pure)", "scripts.pipelines.fetch_altdata_daily",
         ("--tables", "cninfo_holder"), 1800),
    # 基础面板（复权价 / 掩码 / 基准）此前只在每月 06:00 的 rebuild_panels 里重建，
    # 目标是「上一个自然月最后交易日」⇒ 月中永远追不上当日行情。纸面账户是「回测
    # 重放」，价格与掩码缺一天就只能标到上月末（2026-12-06 事故：行情到 12-04，
    # 账户静默停在 11-30）。prep 只依赖 daily_all_a，87s 跑完，故并入盘后。
    # critical：daily_rank 直接 load_base()（收盘/掩码/市值），面板不新则出榜静默
    # 用旧价——正是 2026-12-06 事故的形态，故与 update_data / daily_rank 同级阻断。
    Step("base_prep", "基础面板续到最近交易日", "scripts.pipelines.base_prep",
         (), 1200, critical=True),
    # 周/月频 Barra 风格收益守卫刷新（供 topping-guard 过热降仓；平时秒过，仅跨周重算）
    Step("style_returns", "Barra风格收益守卫刷新", "scripts.pipelines.refresh_style_returns",
         (), 1800),
    # 日频增量模型推理：续算 p2_online 8 份预测面板（gbdt/ridge × h1/5/10/20），
    # 彻底打通「数据 → 模型预测 → 信号 → 出榜 → 模拟盘」闭环（critical：预测失败不出旧榜）。
    Step("predict_daily", "日频增量模型预测(p2_online)", "scripts.pipelines.predict_daily",
         (), 2400, critical=True),
    # 2026-12-06 重构：信号**生产**独立成步；2026-12-08 进一步收口：打分出榜归入策略详情由
    # site_data 直接按策略规则从本步面板派生，移除独立 daily_rank 与冗余中间 CSV。
    Step("signal_daily", "当日信号写入 p2_focus_a15 / p2_defv", "scripts.pipelines.signal_daily",
         (), 900, critical=True),
    # 纸面账户 = 共享回测规则的不可变增量账本（全部三档 k8/k15/breadth 按真实交易日历推进）
    Step("yqcore_live", "全A三档纸面账户（k8/k15/breadth）", "scripts.live.paper_run",
         ("--tier", "all"), 1800),
    # ETF 轮动纸面账户：幂等刷新信号，新期次 T+1 就绪自动建仓
    Step("etf_live", "ETF 纸面账户同步", "scripts.live.etf_live",
         ("sync",), 600),
    # inc_pure 增持事件双轨（H=20 / H=10）幂等逐日推进
    Step("inc_pure_live", "增持事件双轨纸面推进", "scripts.live.inc_pure_live",
         ("daily", "--holds", "20,10"), 600),
    # 生产实盘 IC / 风格监控直读 p2_defv 信号面板；factor_health 已降频移入月度 rebuild_panel_library
    Step("prod_ic", "生产实盘IC/风格监控", "scripts.reporting.monitor_production_ic",
         ("--no-overlap-check",), 600),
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
    creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0
    try:
        if log_path is not None:
            with log_path.open("a", encoding="utf-8") as fp:
                proc = subprocess.run(
                    cmd, cwd=str(ROOT), stdout=fp, stderr=subprocess.STDOUT,
                    timeout=step.timeout_s, check=False, env=env,
                    creationflags=creationflags,
                )
        else:
            proc = subprocess.run(
                cmd, cwd=str(ROOT), timeout=step.timeout_s, check=False, env=env,
                creationflags=creationflags,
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


def _is_weekend(today: _dt.date | None = None) -> bool:
    d = today or _dt.date.today()
    return d.weekday() >= 5


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="YuriQuant 统一盘后日更流水线")
    ap.add_argument("--dry-run", action="store_true", help="只打印执行计划，不运行")
    ap.add_argument("--only", default="", help="仅跑指定步骤（逗号分隔）")
    ap.add_argument("--skip", default="", help="跳过指定步骤（逗号分隔）")
    ap.add_argument("--force-run", action="store_true", help="周末/非交易日也强制执行")
    ap.add_argument("--log-file", default="", help="汇总日志路径（支持 {date}）")
    args = ap.parse_args(argv)

    log_path = (
        attach_file_log("daily_close", args.log_file, root=ROOT, announce=False)
        if args.log_file else None
    )
    if not args.dry_run and not args.force_run and not args.only and _is_weekend():
        log.info("今日（%s）为周末非交易日，跳过盘后日更（传 --force-run 或 --only 可强制执行）",
                 _dt.date.today())
        return 0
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
