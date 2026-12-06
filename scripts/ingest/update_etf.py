"""
ETF 数据更新脚本
================

用法:
    python -m scripts.ingest.update_etf              # 用系统 Python 3.12（含 AmazingData SDK/凭证）
    python -m scripts.ingest.update_etf --begin 20180101
    python -m scripts.ingest.update_etf --end 20260826

说明:
    - 拉取 ``data.etf_universe.ETF_CANDIDATES`` 候选池的日K线与后复权因子，
      落盘 daily_etf.parquet（日K线 × ETF）与 backward_factor.parquet（共用）。
    - 只做 ETF 轮动所需的最小子集（不拉个股的财务/状态/行业等）。
    - 增量更新：只拉本地缺失的日期段（复用 DataCache）。
"""
from __future__ import annotations
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from scripts.common.cli_common import attach_file_log, setup_logging  # noqa: E402


import argparse  # noqa: E402

import pandas as pd  # noqa: E402

from config import Config  # noqa: E402
from data.atomic_io import write_parquet_atomic  # noqa: E402
from data.cache import DataCache  # noqa: E402
from data.datasource import create_datasource  # noqa: E402
from data.etf_universe import ETF_CANDIDATES, ETF_TABLE  # noqa: E402


log = setup_logging("update_etf")

#: 全市场 ETF 池（池扩容 P0，2026-11-28）：与生产 50 只池分开落盘，互不覆盖。
ETF_ALL_TABLE = "etf_all"
#: 全市场 ETF 元数据（含上市日 list_day），PIT 池筛选的唯一来源。
ETF_META_FILE = "etf_meta.parquet"
#: 单次 SDK 查询的代码数。1735 只 × 8 年一次性请求虽可行，但响应体近 3.3M 行，
#: 分批发能把峰值内存压在 ~600MB，单批失败也不至于整池重拉。
ALL_BATCH = 300
#: 份额/IOPV 单批代码数（实测 100 只约 6.7s，200 只是一次稳妥的折中）。
FUND_BATCH = 200


def _pool_audit(kline, codes: list[str], min_amount: float = 3e7,
                min_years: float = 3.0) -> None:
    """P0 入池体检：逐只打印覆盖年份 + 近 60 日均成交额，并标出未达标项。

    只做**报告**不做剔除：剔除名单由人根据输出决定后改 ``ETF_CANDIDATES``，
    避免脚本静默改变研究池（池变更必须留痕到代码与计划文档）。
    """
    if kline is None or kline.empty:
        log.warning("日K线为空，跳过入池体检")
        return
    now = kline.index.get_level_values("date").max()
    fail = []
    for code in codes:
        try:
            sub = kline.xs(code, level="code")
        except KeyError:
            log.warning("  %s 无任何行情", code)
            fail.append((code, "无行情"))
            continue
        first, last = sub.index.min(), sub.index.max()
        years = (now - first).days / 365.25
        amt60 = float(sub["amount"].tail(60).mean())
        ok_hist = years >= min_years
        ok_liq = amt60 >= min_amount
        if not (ok_hist and ok_liq):
            fail.append((code, f"years={years:.1f} amt60={amt60/1e8:.2f}亿"))
        log.info("  %s %s -> %s (%.1f年) amt60=%.2f亿 %s",
                 code, first.strftime("%Y-%m-%d"), last.strftime("%Y-%m-%d"),
                 years, amt60 / 1e8, "OK" if (ok_hist and ok_liq) else "FAIL")
    if fail:
        log.warning("入池体检未通过 %d 只（需人工决定是否剔除）: %s", len(fail), fail)


def _merge_fund(path, parts: list) -> None:
    """把新拉的份额/IOPV 长表并入既有 parquet（(date, code) 去重，新值优先）。"""
    if not parts:
        return
    new = pd.concat(parts)
    if path.exists():
        new = pd.concat([pd.read_parquet(path), new])
    new = new[~new.index.duplicated(keep="last")].sort_index()
    write_parquet_atomic(new, path, compression="snappy")
    log.info("%s：%d 行（代码 %d）", path.name, len(new),
             new.index.get_level_values("code").nunique())


def _fund_table_fresh(cache: DataCache, filename: str, table_name: str,
                      codes: list[str], max_age_days: int = 1) -> bool:
    """份额/IOPV 同日短路：refreshed_on 未超期且本地已覆盖 >=95% 目标代码。"""
    p = cache.root / filename
    if max_age_days <= 0 or not p.exists() or not cache.is_fresh(table_name, max_age_days):
        return False
    try:
        idx = pd.read_parquet(p, columns=[]).index
        have = set(idx.get_level_values("code").unique())
    except Exception:  # noqa: BLE001
        return False
    missing = len(set(codes) - have)
    return missing <= max(1, int(0.05 * len(codes)))


def update_fund(cache: DataCache, ds, codes: list[str], *, force: bool = False) -> None:
    """全市场 ETF 份额 + IOPV（拥挤度与折溢价特征的数据前提）。

    生产 50 只池原先只有 50 只的份额数据；池结构研究要用 ``mom_crowd_f20``
    在扩大的可投池上做同口径比较，就必须把份额补齐。IOPV 一并拉取，供
    跨境/商品折溢价闸门（P4）使用。

    两张表各自按 ``refreshed_on`` + 代码覆盖率做同日短路（``force=True`` 强制重拉）。
    """
    age = 0 if force else 1
    need_share = not _fund_table_fresh(cache, "fund_share.parquet", "fund_share", codes, age)
    need_iopv = not _fund_table_fresh(cache, "fund_iopv.parquet", "fund_iopv", codes, age)
    if not need_share and not need_iopv:
        log.info("fund_share / fund_iopv 当日已刷新且代码已覆盖，跳过回源")
        return
    if not need_share:
        log.info("fund_share 当日已刷新，跳过")
    if not need_iopv:
        log.info("fund_iopv 当日已刷新，跳过")

    shares, iopvs = [], []
    share_failed, iopv_failed = 0, 0
    n_batch = (len(codes) + FUND_BATCH - 1) // FUND_BATCH
    for i in range(0, len(codes), FUND_BATCH):
        b = codes[i:i + FUND_BATCH]
        if need_share:
            try:
                s = ds.get_fund_share(b)
                if len(s):
                    shares.append(s)
            except Exception as e:  # noqa: BLE001 - 单批失败不应中断整链
                share_failed += 1
                log.warning("  fund_share 批次 %d/%d 失败: %s", i // FUND_BATCH + 1, n_batch, e)
        if need_iopv:
            try:
                v = ds.get_fund_iopv(b)
                if len(v):
                    iopvs.append(v)
            except Exception as e:  # noqa: BLE001
                iopv_failed += 1
                log.warning("  fund_iopv 批次 %d/%d 失败: %s", i // FUND_BATCH + 1, n_batch, e)
        log.info("  份额/IOPV 批次 %d/%d 完成（%d 只）", i // FUND_BATCH + 1, n_batch, len(b))
    if need_share:
        _merge_fund(cache.root / "fund_share.parquet", shares)
        if shares and share_failed == 0:
            cache.mark_refreshed("fund_share")
    if need_iopv:
        _merge_fund(cache.root / "fund_iopv.parquet", iopvs)
        if iopvs and iopv_failed == 0:
            cache.mark_refreshed("fund_iopv")


def _update_all(cache: DataCache, ds, begin: int, end: int | None,
                *, force: bool = False) -> None:
    """全市场 ETF 日线 + 元数据（``--all``）。

    与生产 50 只池完全隔离：日线写 ``daily_etf_all.parquet``、元数据写
    ``etf_meta.parquet``，不触碰 ``daily_etf.parquet``。元数据保留上市日
    ``list_day``，是回测内按日施加「上市满 3 年」的唯一来源（PIT）。
    """
    codes = list(ds.get_code_list("EXTRA_ETF"))
    if not codes:
        raise RuntimeError("EXTRA_ETF 代码表为空")
    log.info("全市场 ETF: %d 只，区间 %s -> %s", len(codes), begin, end)

    meta = ds.get_etf_meta()
    if meta.empty:
        log.warning("ETF 元数据为空（缺 list_day）——PIT 池构造将无法进行")
    else:
        write_parquet_atomic(meta, cache.root / ETF_META_FILE, compression="snappy")
        n_list = int(meta["list_day"].notna().sum()) if "list_day" in meta else 0
        log.info("ETF 元数据: %d 行（含上市日 %d），落盘 %s",
                 len(meta), n_list, cache.root / ETF_META_FILE)

    total = 0
    for i in range(0, len(codes), ALL_BATCH):
        batch = codes[i:i + ALL_BATCH]
        k = cache.get_daily_kline(batch, begin, end, pool=ETF_ALL_TABLE)
        total += len(k)
        n_code = k.index.get_level_values("code").nunique() if len(k) else 0
        log.info("  批次 %d/%d：%d 只，返回 %d 行（累计 %d）",
                 i // ALL_BATCH + 1, (len(codes) + ALL_BATCH - 1) // ALL_BATCH,
                 len(batch), len(k), total)

    log.info("拉取全市场 ETF 后复权因子（%d 只，upto=%s）...", len(codes), end)
    backward = cache.get_backward_factor(codes, upto=None if force else end)
    log.info("后复权因子列数: %d", backward.shape[1] if not backward.empty else 0)

    log.info("拉取全市场 ETF 份额 / IOPV ...")
    update_fund(cache, ds, codes, force=force)


def main():
    parser = argparse.ArgumentParser(description="YuriQuant ETF 数据更新")
    parser.add_argument("--begin", type=int, default=None, help="起始日期 YYYYMMDD")
    parser.add_argument("--end", type=int, default=None, help="结束日期 YYYYMMDD，默认至今")
    parser.add_argument("--all", action="store_true",
                        help="拉取全市场 ETF（EXTRA_ETF）到 daily_etf_all，并落盘 etf_meta")
    parser.add_argument("--fund-only", action="store_true",
                        help="配合 --all：只补份额/IOPV，不重拉日线与复权因子")
    parser.add_argument("--force", action="store_true",
                        help="忽略同日缓存短路，强制重拉后复权因子与份额/IOPV")
    parser.add_argument("--log-file", default=None, metavar="PATH",
                        help="把日志同时写入该文件（支持 {date} 占位 = YYYYMMDD）；"
                             "计划任务用，避免失败无痕")
    args = parser.parse_args()

    if args.log_file:
        attach_file_log("update_etf", args.log_file, root=ROOT)

    cfg = Config.get()
    cfg["fetch"]
    begin = args.begin or 20180101

    ds = create_datasource()
    cache = DataCache(ds)

    # 增量的结束日期：日历最新交易日
    end = args.end
    if end is None:
        cal = cache.get_calendar(begin, None)
        end = cal[-1] if cal else None

    if args.all:
        if args.fund_only:
            update_fund(cache, ds, list(ds.get_code_list("EXTRA_ETF")), force=args.force)
            log.info("ETF 份额/IOPV 更新完成。")
            return
        _update_all(cache, ds, begin, end, force=args.force)
        log.info("全市场 ETF 数据更新完成。缓存目录: %s", cache.root)
        return

    codes = list(ETF_CANDIDATES.keys())

    # 与 SDK 全量 ETF 代码表比对，识别候选池中不在册的代码
    try:
        all_etf = set(ds.get_code_list("EXTRA_ETF"))
    except Exception as e:  # noqa: BLE001
        log.warning("获取 EXTRA_ETF 代码表失败（不影响拉取候选池）: %s", e)
        all_etf = set()
    missing = [c for c in codes if all_etf and c not in all_etf]
    if missing:
        log.warning("候选池中未在 EXTRA_ETF 代码表命中的代码: %s", missing)

    log.info("候选 ETF: %d 只，区间 %s -> %s", len(codes), begin, end)

    log.info("增量拉取 ETF 日K线 (pool=%s) ...", ETF_TABLE)
    kline = cache.get_daily_kline(codes, begin, end, pool=ETF_TABLE)
    n_code = len(kline.index.get_level_values("code").unique()) if len(kline) else 0
    log.info("日K线行数: %d, 代码数: %d", len(kline), n_code)
    _pool_audit(kline, codes)

    log.info("拉取后复权因子（upto=%s）...", end)
    backward = cache.get_backward_factor(codes, upto=None if args.force else end)
    log.info("后复权因子列数: %d", backward.shape[1] if not backward.empty else 0)

    # 份额/IOPV 属生产最小集：mom_crowd_f20 拥挤度过滤与折溢价特征的数据前提
    # （2026-11-28 起 17:05 计划任务走默认模式 ⇒ 份额随日线一并日更）。
    update_fund(cache, ds, codes, force=args.force)

    log.info("ETF 数据更新完成。缓存目录: %s", cache.root)


if __name__ == "__main__":
    main()