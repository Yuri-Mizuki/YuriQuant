"""
每日数据更新脚本
================

用法:
    python -m scripts.ingest.update_data                 # 更新 config.universe.default 池（默认 hs300）
    python -m scripts.ingest.update_data --pool all_a     # 更新全A池（daily_all_a.parquet）——日更链用这个
    # --pool 必填：不做「不传就 hs300」的兜底（漏传会静默只更新 300 成分，且不报错）
    python -m scripts.ingest.update_data --pool zz1000    # 更新中证1000（按池分文件 daily_zz1000.parquet）
    python -m scripts.ingest.update_data --index 000905.SH  # 指定指数（pool 由映射推导）
    python -m scripts.ingest.update_data --begin 20230101   # 指定起始日
    python -m scripts.ingest.update_data --minute 5         # 显式拉 5 分钟K线（默认不拉）

分层（2026-12-05 重构）
-----------------------
本脚本按「缺了会不会错」把数据更新分成两层，不再「一张卡住、全线等死」：

- **关键层**（失败即中止，进程非零退出）：日历/成分股 → 日K线 → 复权因子 →
  股本结构 → 行业分类 → 财务三表。下游一切计算都建立在这六步之上。
- **非关键层**（失败只记，继续跑）：分红/十大股东/股东户数 → 分钟K线（默认关）
  → 数据指纹记录。任一项落后一天都不影响出榜。

跑完打印分层汇总（每步耗时 + 状态），慢在哪一步一眼可见——不再依赖外层
``timeout`` 把整条链杀掉后去猜。

说明:
    - 增量更新：只拉本地缺失的日期段。
    - 首次运行会从 config.fetch.begin_date 开始全量拉取。
    - 缓存按池分文件：daily_{pool}.parquet，多池并存互不干扰。
    - **分钟K线默认不拉**：全A 4 年量级（约 2,400 万行）在日更预算内永远拉不完，
      历史上它把 1800s 预算吃满、导致其后的复权/财报/状态表全部没跑到。
      需要日内数据时显式 ``--minute 5``，或用 ``scripts.ingest.fetch_minute_all``。
    - 状态表（涨跌停/停牌/ST）不在这里拉：它需要独占 SDK 连接，见
      ``scripts.ingest.fetch_status_batched`` 与计划任务 status_table。
    - 无 SDK 凭证时自动回退到 CSV 数据源（离线开发模式）。
    - ``--prune-sdk-cache``：跑完删掉 SDK 的 ``infodata`` 分片缓存。该缓存是 SDK
      按「表/股票」写的 pickle（实测 31k 文件 / 36 GB），与我们 ``parquet`` 合并层
      内容重复 18 倍；我们所有计算读的都是合并层。删掉换的是**每次更新重新下载**，
      默认不删。
"""

from __future__ import annotations

import argparse
import sys
import time
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config import Config  # noqa: E402
from data.cache import DataCache  # noqa: E402
from data.datasource import create_datasource  # noqa: E402
from data.universe import POOL_INDEX, Universe  # noqa: E402
from scripts.common.cli_common import setup_logging  # noqa: E402

log = setup_logging("update_data")


# ---- 步骤登记：关键层 / 非关键层 -------------------------------------------
# 关键层 = 下游计算的地基（行情、复权、股本、行业、财报），缺一项就必须中止：
# 让「看起来更新了、其实不可用」的状态尽早暴露，而不是留给回测去发现。
# 非关键层 = 会落后但不会错的表（股东类、分钟线、指纹），失败只记录不阻断。
@dataclass
class StepReport:
    key: str
    label: str
    critical: bool
    status: str = "PENDING"  # PENDING | OK | SKIP | FAIL
    elapsed_s: float = 0.0
    error: str = ""


STEP_REPORTS: list[StepReport] = []


@contextmanager
def step(key: str, label: str, *, critical: bool = True):
    """登记并执行一个步骤。

    critical=True：异常/SystemExit 原样向上抛（进程非零退出，计划任务可见）。
    critical=False：只记 FAIL 并继续——单张非关键表不拖死整条链。
    块内把 ``rep.status`` 置为 ``SKIP`` 表示主动跳过。
    """
    rep = StepReport(key=key, label=label, critical=critical)
    STEP_REPORTS.append(rep)
    # 开始即落日志：外层 timeout 硬杀进程时，汇总打不出来——这行是唯一能指认
    # 「死在哪个步骤」的痕迹（历史上就是这么被 1800s 杀掉而无从下手的）。
    log.info("→ [%s] %s 开始%s", key, label, "" if critical else "（非关键）")
    t0 = time.perf_counter()
    try:
        yield rep
    except (Exception, SystemExit) as exc:
        rep.elapsed_s = time.perf_counter() - t0
        rep.status = "FAIL"
        rep.error = str(exc) or exc.__class__.__name__
        if critical:
            raise
        log.error("步骤 [%s] 失败（非关键，继续后续步骤）：%s", label, rep.error)
    else:
        rep.elapsed_s = time.perf_counter() - t0
        if rep.status == "PENDING":
            rep.status = "OK"


def summarize_steps() -> int:
    """打印分层汇总，返回非关键失败数。"""
    log.info("---------------- 数据更新汇总（关键层 / 非关键层）----------------")
    for r in STEP_REPORTS:
        layer = "关键" if r.critical else "非关"
        detail = f"  ({r.error})" if r.error else ""
        log.info("  [%s] %-12s %-20s %7.1fs  %-4s%s",
                 layer, r.key, r.label, r.elapsed_s, r.status, detail)
    soft = sum(1 for r in STEP_REPORTS if r.status == "FAIL" and not r.critical)
    warns = sum(1 for r in STEP_REPORTS if r.status == "WARN")
    if soft:
        log.warning("%d 个非关键步骤失败：核心数据可用，但这几张表已落后（见上方汇总）", soft)
    if warns:
        log.warning("%d 个步骤触发分批熔断并回退本地旧缓存（见上方汇总，请检查数据源或 SDK 缓存）", warns)
    return soft


def _prune_sdk_cache() -> None:
    """删掉 SDK 的 ``infodata`` 分片缓存（``--prune-sdk-cache`` 触发）。

    SDK 按「表/股票」把每次 ``InfoData`` 查询结果写成独立 pickle（实测
    31,292 文件 / 36.3 GB），而我们 ``E:/data/parquet`` 的合并层已完整镜像同一批
    内容（5,830 只、回溯到 1990，共 2 GB）。本仓库所有计算读合并层，分片缓存
    只用于「重拉同一段历史时省流量」。删掉后每次更新会重新下载。
    """
    import shutil as _shutil
    root = Path(str(Config.paths().get("sdk_local_path") or "")) / "infodata"
    if not root.is_dir():
        log.info("SDK 分片缓存不存在，跳过清理: %s", root)
        return
    freed = sum(p.stat().st_size for p in root.rglob("*") if p.is_file())
    _shutil.rmtree(root, ignore_errors=True)
    log.info("已清理 SDK 分片缓存 %s（%.2f GB）", root, freed / 1e9)


def _parse_minute_arg(raw: str | None) -> list[int] | None:
    """解析 --minute "1,5,15" → [1, 5, 15]；None 表示未指定。

    档位合法性统一走 data.datasource.validate_minute_period（单一来源）。
    """
    if raw is None:
        return None
    from data.datasource import validate_minute_period
    parts = [p.strip() for p in raw.split(",") if p.strip()]
    return [validate_minute_period(int(p)) for p in parts]


# 股票池 -> 指数代码：映射单一来源在 data.universe.POOL_INDEX；all_a 不对应指数。
_VALID_POOLS = (*POOL_INDEX.keys(), "all_a")

#: 日更链更新全A的唯一参数口径（单一来源：daily_close 引用它，出榜脚本不再自带拉数入口）
ALL_A_ARGV: tuple[str, ...] = ("--pool", "all_a")


def check_pool_consistency(cache: DataCache, pool: str) -> None:
    """拉取前校验：meta 中 daily/min5 的 pool 口径与本次拉取是否一致。

    2026-08-26 后缓存按池分文件（daily_{pool}.parquet）；本校验确认
    目标池文件与本次拉取池一致，防止历史教训重演（daily 曾混入 2179 只
    ZZ1000 + 指数 000905.SH）。不匹配时给出显式告警。
    """
    import json
    meta_path = cache.root / "_meta.json"
    if not meta_path.exists():
        return
    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
    except Exception:
        return

    for base in ("daily", "min5"):
        table = f"{base}_{pool}"
        info = meta.get(table, {})
        cur_pool = info.get("pool", "")
        if cur_pool and cur_pool != pool:
            log.warning(
                "[池一致性] %s 已有数据且 meta.pool=%s，本次拉取 pool=%s——"
                "文件名不一致，可能产生重复/混合数据",
                table, cur_pool, pool,
            )


def _run(args) -> None:
    cfg = Config.get()
    fetch_cfg = cfg["fetch"]
    begin = args.begin or fetch_cfg["begin_date"]
    end = args.end or fetch_cfg.get("end_date")
    fin_days = (args.financial_refresh_days if args.financial_refresh_days is not None
                else int(fetch_cfg.get("financial_refresh_days", 1)))

    ds = create_datasource()
    cache = DataCache(ds)

    pool = args.pool
    if pool not in _VALID_POOLS:
        raise SystemExit(f"未知股票池: {pool}（可选 {' | '.join(_VALID_POOLS)}）")
    index_code = args.index or POOL_INDEX.get(pool) or cfg["universe"]["index_code"]
    uni = Universe(cache)
    check_pool_consistency(cache, pool)
    log.info("股票池: %s (index=%s)", pool, index_code)

    # ---- 关键层 1：日历 + 成分股 -------------------------------------------
    with step("codes", "日历与成分股"):
        log.info("获取 %s 成分股 ...", index_code)
        # PIT 口径（2026-08-13 统一）：拉取 begin~end 区间【历史在册成分并集】，
        # 而非 end 时点成分——否则历史期被调出/退市的股票永远缺数据（幸存者偏差）。
        cal = cache.get_calendar(begin, end)
        if not cal:
            raise SystemExit("交易日历为空，请检查数据源配置")
        from scripts.common.cli_common import complete_day_target
        target_date, rolled_back = complete_day_target(
            cal, end if end else cal[-1], allow_intraday=args.allow_intraday)
        if rolled_back:
            log.info("盘中守卫: 拉取终点回退到 %s（今天数据未完整，--allow-intraday 可跳过守卫）",
                     target_date)
        if pool == "all_a":
            codes = uni.get_all_a(target_date)
            if not codes:
                log.info("本地无 daily_all_a 缓存，从数据源 get_code_list 获取全A清单 ...")
                codes = ds.get_code_list("EXTRA_STOCK_A")
            log.info("全A池代码: %d 只", len(codes))
        else:
            from data.cache_helpers import pit_universe_codes
            codes = pit_universe_codes(uni, index_code, begin, target_date)
            log.info("历史成分并集池: %d 只（%s~%s 期间在册，含调出/退市）",
                     len(codes), begin, target_date)

    # ---- 关键层 2：日K线 ---------------------------------------------------
    with step("kline", "日K线"):
        log.info("增量拉取日K线: %s -> %s", begin, target_date)
        kline = cache.get_daily_kline(codes, begin, target_date, pool=pool)
        if len(kline) == 0:
            raise SystemExit("日K线拉取为空（代码清单或数据源可能不可用），中止后续步骤")
        log.info("日K线行数: %d, 代码数: %d", len(kline),
                 kline.index.get_level_values("code").nunique())
        if pool == "all_a":
            log.info("提示: 因子面板不会自动延伸——需要新日期进实验时重算 "
                     "scripts/builders/build_alla_alpha_panels.py --workers 6（全量 ~1h）"
                     "及基本面/股东/质押/构造型构建脚本")

    # ---- 关键层 3：复权因子 -----------------------------------------------
    # upto=target_date：本地宽表已覆盖目标日则短路、不访问数据源。SDK 的复权
    # 因子接口没有日期参数（每次回源都是全量拉取并覆写 h5，实测约 6 分钟），
    # 同日重跑（补跑/重试）直接复用本地，避免重复付出这份代价。
    with step("adj", "复权因子"):
        log.info("拉取复权因子(目标 %s，本地已覆盖则跳过) ...", target_date)
        adj = cache.get_adj_factor(codes, upto=target_date)
        log.info("单次复权因子行数: %d, 列数: %d", len(adj), adj.shape[1])
        backward = cache.get_backward_factor(codes, upto=target_date)
        log.info("后复权因子行数: %d, 列数: %d", len(backward), backward.shape[1])

    # ---- 关键层 4：股本结构（市值中性化用，按 fin_days 周频守卫）----------
    def _is_fresh(filename: str) -> bool:
        if fin_days <= 0:
            return False
        p = cache.root / filename
        if not p.exists() or p.stat().st_size == 0:
            return False
        age_days = (time.time() - p.stat().st_mtime) / 86400.0
        return age_days < float(fin_days)

    def _mark_aborted(rep: StepReport, *filenames: str) -> None:
        ab = cache.aborted_tables
        hit = [fn for fn in filenames if fn in ab]
        if hit:
            rep.status = "WARN"
            rep.error = f"熔断回退旧缓存: {', '.join(hit)}"
            log.warning("步骤 [%s] 发生分批熔断并回退旧缓存：%s", rep.label, hit)

    with step("equity", "股本结构") as rep:
        if _is_fresh("equity_structure.parquet"):
            rep.status = "SKIP"
            log.info("股本结构缓存新鲜（< %d 天），跳过回源", fin_days)
        else:
            log.info("拉取股本结构 ...")
            equity = cache.get_equity_structure(codes)
            log.info("股本结构行数: %d", len(equity))
            _mark_aborted(rep, "equity_structure.parquet")

    # ---- 关键层 5：行业分类（行业中性化用）--------------------------------
    with step("industry", "行业分类"):
        industry_level = int(cfg.get("preprocessing", {}).get("industry_level", 1))
        log.info("拉取行业分类 (level=%d) ...", industry_level)
        industry = cache.get_industry_classification(industry_level)
        log.info("行业分类行数: %d", len(industry))

    # ---- 关键层 6：财务三表（基本面因子 / 因子挖掘用）----------------------
    with step("financials", "财务三表") as rep:
        log.info("拉取利润表 ...")
        income = cache.get_income(codes, max_age_days=fin_days)
        log.info("利润表行数: %d", len(income))
        log.info("拉取资产负债表 ...")
        balance = cache.get_balance_sheet(codes, max_age_days=fin_days)
        log.info("资产负债表行数: %d", len(balance))
        log.info("拉取现金流量表 ...")
        cashflow = cache.get_cash_flow(codes, max_age_days=fin_days)
        log.info("现金流量表行数: %d", len(cashflow))
        _mark_aborted(rep, "income.parquet", "balance_sheet.parquet", "cash_flow.parquet")

    # ---- 非关键层 1：分红 / 十大股东 / 股东户数（按 fin_days 周频守卫）----
    with step("holders", "分红/十大股东/户数", critical=False) as rep:
        if all(_is_fresh(f) for f in ("dividend.parquet", "share_holder.parquet", "holder_num.parquet")):
            rep.status = "SKIP"
            log.info("分红/十大股东/户数缓存均新鲜（< %d 天），跳过回源", fin_days)
        else:
            log.info("拉取分红数据 ...")
            dividend = cache.get_dividend(codes)
            log.info("分红行数: %d", len(dividend))
            log.info("拉取十大股东 ...")
            share_holder = cache.get_share_holder(codes)
            log.info("十大股东行数: %d", len(share_holder))
            log.info("拉取股东户数 ...")
            holder_num = cache.get_holder_num(codes)
            log.info("股东户数行数: %d", len(holder_num))
            _mark_aborted(rep, "dividend.parquet", "share_holder.parquet", "holder_num.parquet")

    # ---- 非关键层 2：分钟K线（显式 --minute 才拉）--------------------------
    minute_periods = _parse_minute_arg(args.minute) if args.minute else []
    minute_rows: dict[str, int] = {}
    with step("minute", "分钟K线", critical=False) as rep:
        if not minute_periods:
            rep.status = "SKIP"
            log.info("分钟K线默认跳过（需显式 --minute 5；全A 4 年量级远超日更预算）")
        else:
            for period in minute_periods:
                log.info("增量拉取 %d 分钟K线: %s -> %s", period, begin, target_date)
                mk = cache.get_minute_kline(codes, begin, target_date, period=period, pool=pool)
                n_codes = mk.index.get_level_values("code").nunique() if len(mk) else 0
                minute_rows[f"min{period}_rows"] = len(mk)
                log.info("%d 分钟K线行数: %d, 代码数: %d", period, len(mk), n_codes)

    # ---- 非关键层 3：数据指纹与实验记录 -----------------------------------
    with step("experiment", "数据指纹记录", critical=False):
        from data.status_guard import check_status_freshness
        # 状态表不归本脚本管，但它的水位是数据指纹的一部分：一次只读索引即可拿到。
        status = check_status_freshness()
        from research.experiments import record_experiment
        fingerprint = cache.get_fingerprint()
        metrics = {"kline_rows": len(kline), "adj_cols": adj.shape[1],
                   "status_rows": status.detail.get("rows", 0), "income_rows": len(income)}
        metrics.update(minute_rows)
        record_experiment(
            kind="data_update",
            command=" ".join(sys.argv),
            params={"index": index_code, "pool": pool, "begin": begin, "end": target_date,
                    "n_codes": len(codes), "minute_periods": minute_periods},
            data_fingerprint=fingerprint,
            result_path=str(cache.root),
            metrics=metrics,
            note="数据更新完成",
        )
        log.info("数据指纹: %s（状态表末日 %s，由 daily_close 的 status_table 步骤维护）",
                 fingerprint, status.last_date.date() if status.last_date else "无")

    # ---- 收尾：SDK 分片缓存清理（可选）------------------------------------
    if args.prune_sdk_cache:
        with step("prune", "SDK 分片缓存清理", critical=False):
            _prune_sdk_cache()

    log.info("数据更新完成。缓存目录: %s", cache.root)
    log.info("状态表不在本脚本内拉取：由 daily_close 的 status_table 步骤（`python -m scripts.ingest.fetch_status_batched`）串联维护")


def main() -> int:
    parser = argparse.ArgumentParser(description="YuriQuant 数据更新（关键层/非关键层）")
    parser.add_argument("--index", default=None, help="指数代码，默认取 config.universe.index_code")
    parser.add_argument("--begin", type=int, default=None, help="起始日期 YYYYMMDD")
    parser.add_argument("--end", type=int, default=None, help="结束日期 YYYYMMDD，默认至今")
    parser.add_argument("--minute", default=None,
                        help="显式拉取分钟K线档位，逗号分隔，如 5 或 1,5,15（默认不拉）")
    #: 必填：此前缺省兜到 config.universe.default（hs300），漏传即静默只更新 422 只，
    #: 日志里只有一行「← 非全A」而**不报错**，daily_rank 随后照常在全 A 上出榜 —— 2026-12-05
    #: 18:07 的失败就是这样：旧编排没传 --pool，整条链退化到 hs300 并去拉 5 分钟线。
    parser.add_argument("--pool", required=True, metavar="POOL",
                        help=f"股票池（必填）: {' | '.join(_VALID_POOLS)}"
                             "；生产日更固定 all_a（见 ALL_A_ARGV）")
    parser.add_argument("--allow-intraday", action="store_true",
                        help="允许把拉取终点设为今天（盘中数据不完整，默认回退上一交易日）")
    parser.add_argument("--prune-sdk-cache", action="store_true",
                        help="跑完清理 SDK infodata 分片缓存（财报已改区间增量不再写；"
                             "剩余约 15GB 来自两融/质押/受限等表）")
    parser.add_argument("--financial-refresh-days", type=int, default=None,
                        help="财报表本地新鲜天数：N 天内不重复回源（默认取 "
                             "config.fetch.financial_refresh_days，0=强制重拉）")
    args = parser.parse_args()

    try:
        _run(args)
    finally:
        summarize_steps()
    return 0


if __name__ == "__main__":
    sys.exit(main())
