"""无生产者 SDK 批量事件表的每日增量（两融/龙虎榜/大宗/质押/预告/快报/限售解禁）。

背景（2026-11-28 止血）：这些表当年靠一次性脚本批量回填（脚本已删），从未有
登记生产者——2026-08/09 起静默停更两个月（两融 09-21 / 龙虎榜·大宗 09-22 /
质押 09-23 / 预告 09-18 / 快报 08-21 / 解禁 09-24），f50 的 alt 族特征
（margin_bal_chg_5d/20d、notice_sue、lhb_net_buy、express_profit_yoy 等，
y2026 每份清单 4-5 席）与 inc_pure 的边角判定一直在吃陈旧值。本脚本是它们的
正式生产者（前六张 11-28 补齐；解禁表同日并入——出榜链与事件族 builder
每日消费解禁排程，SDK ``InfoData.get_equity_restricted`` 接口存在但此前未封装）。

过滤语义（2026-11-28 逐表实测探针）：
- ``margin_detail`` / ``long_hu_bang`` / ``block_trading``：begin/end 过滤**交易日**；
- ``equity_pledge_freeze``：过滤**公告日**；
- ``profit_notice`` / ``profit_express``：过滤**报告期**——预告/快报的披露日晚于
  报告期，且存在跨期披露（FY 预告在次年 1 月），增量窗口自动回看：起点 =
  缓存最新报告期 + 1 天，终点 = 今天 + 120 天（覆盖尚未披露完的未来报告期）。
  代价：对已缓存报告期的**修正预告**不回补——需要时用 ``--begin`` 手工放宽。
- ``equity_restricted``：**日程表语义**（滚动窗口）——缓存含未来解禁排程
  （实测已排到 2035），按水位增量会永久空转 ⇒ 每夜重拉「今天−120 天 ～
  今天+400 天」窗口：回看段抓新公告的修正，前瞻段抓新排程，重叠由全行
  去重吸收；窗口外的远期旧行保留在缓存中不受影响。

合并口径：SDK 原始列按大小写不敏感匹配缓存 schema（``MARKET_CODE``/``_code`` →
``code``）；日期列经 :func:`data.financials.to_datetime_col` 归一到缓存 dtype
（int64 epoch 微秒 / datetime64 / YYYYMMDD 字符串）；增量与缓存**全行去重**合并
（重叠回拉行逐字节相同，NaN 参与 factorize 视为相等）。

⚠️ AmazingData 单账号并发登录上限 1：本脚本独占 SDK 会话，与
``fetch_status_batched`` / ``update_data`` 勿并行（登记时点 17:45 已与之错开）。

用法::

    python -m scripts.ingest.update_sdk_events                # 全部六表增量
    python -m scripts.ingest.update_sdk_events --tables margin_detail
    python -m scripts.ingest.update_sdk_events --begin 20260801  # 手工放宽起点
"""
from __future__ import annotations

import argparse
import datetime as dt
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config import Config  # noqa: E402
from data.atomic_io import write_parquet_atomic  # noqa: E402
from data.financials import to_datetime_col  # noqa: E402
from scripts.common.cli_common import attach_file_log, setup_logging  # noqa: E402

log = setup_logging("update_sdk_events")

#: 表注册：缓存名 → (SDK InfoData 方法, 日期语义列, 回看天数[报告期语义表])
#: 语义列 = 增量窗口的过滤依据；日期列在缓存中的形态见 _cast_to_cache。
TABLES: dict[str, tuple[str, str, int | None]] = {
    "margin_detail":       ("get_margin_detail",        "trade_date",    None),
    "long_hu_bang":        ("get_long_hu_bang",         "trade_date",    None),
    "block_trading":       ("get_block_trading",        "trade_date",    None),
    "equity_pledge_freeze": ("get_equity_pledge_freeze", "ann_date",     None),
    "profit_notice":       ("get_profit_notice",        "report_period", 120),
    "profit_express":      ("get_profit_express",       "report_period", 120),
    "equity_restricted":   ("get_equity_restricted",    "list_date",     None),
}
#: 报告期语义表：这些表的 begin/end 过滤的是**报告期**而非披露日
REPORT_PERIOD_TABLES = {"profit_notice", "profit_express"}
#: 日程表语义（2026-11-28）：缓存含**未来排程**（equity_restricted 的解禁日
#: 已排到 2035）⇒ 按水位增量会永久空转，且新公告的排程会漏。改为滚动窗口
#: 重拉：(回看天数, 前瞻天数)；重叠行由全行去重吸收。
ROLLING_TABLES: dict[str, tuple[int, int]] = {"equity_restricted": (120, 400)}


_CODE_CANDIDATES: tuple[str, ...] = ("code", "market_code", "security_code", "_code")
_DATE_COLS: frozenset[str] = frozenset({
    "report_period", "ann_date", "trade_date", "first_ann_date", "list_date",
})


def _inject_code_col(df: pd.DataFrame, fallback_code: str | None = None) -> pd.DataFrame:
    """确保长表含标准化 ``code`` 列（支持 DataFrame 与 dict 两种 SDK 返回形态）。"""
    d = df.copy()
    if "code" not in d.columns:
        lower = {c.lower(): c for c in d.columns}
        for cand in _CODE_CANDIDATES:
            if cand in lower:
                d["code"] = d[lower[cand]]
                break
        else:
            if fallback_code is not None:
                d["code"] = str(fallback_code)
    return d


def _norm(raw) -> pd.DataFrame:
    """SDK 返回的 {code: DataFrame} / DataFrame → 统一长表（注入 code 列）。"""
    if isinstance(raw, dict):
        frames = []
        for code, df in (raw or {}).items():
            if df is None or (hasattr(df, "empty") and df.empty):
                continue
            frames.append(_inject_code_col(df, fallback_code=str(code)))
        return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    if raw is None or (hasattr(raw, "empty") and raw.empty):
        return pd.DataFrame()
    return _inject_code_col(raw)


def _map_columns(incr: pd.DataFrame, cache_cols: list[str]) -> pd.DataFrame:
    """SDK 原始列 → 缓存 schema（大小写不敏感 + 别名；缓存多出的列补 NaN）。

    别名：SDK 的 ``REPORTING_PERIOD`` ↔ 缓存的 ``report_period``，
    ``MARKET_CODE`` / ``SECURITY_CODE`` / ``_code`` ↔ ``code``。
    """
    aliases = {
        "reporting_period": "report_period",
        "market_code": "code",
        "security_code": "code",
        "_code": "code",
    }
    lower = {c.lower(): c for c in incr.columns}
    for a, b in aliases.items():
        if a in lower and b not in lower:
            lower[b] = lower[a]
    out = pd.DataFrame(index=incr.index)
    for col in cache_cols:
        if col in incr.columns:
            out[col] = incr[col]
        elif col.lower() in lower:
            out[col] = incr[lower[col.lower()]]
        else:
            out[col] = pd.NA
            log.debug("缓存列 %s 在 SDK 返回中无对应，补 NaN", col)
    return out


def _cast_to_cache(out: pd.DataFrame, cache: pd.DataFrame,
                   date_col: str) -> pd.DataFrame:
    """增量列对齐缓存 dtype：所有日期列统一归一到 epoch 微秒 / datetime64。"""
    for col in out.columns:
        cd = cache[col].dtype
        is_date_col = (
            col == date_col
            or (
                col in _DATE_COLS
                and (
                    pd.api.types.is_datetime64_any_dtype(cd)
                    or (pd.api.types.is_integer_dtype(cd) and not pd.api.types.is_bool_dtype(cd))
                )
            )
        )
        if is_date_col:
            d = to_datetime_col(out[col])
            bad = int(d.isna().sum())
            if bad and col in (date_col, "ann_date"):
                log.warning("%s: %d 行日期无法解析，丢弃", col, bad)
                out = out.loc[d.notna()].copy()
                d = d.loc[d.notna()]
            if pd.api.types.is_datetime64_any_dtype(cd):
                out[col] = d.astype(cd)
            else:  # 缓存用 int64 epoch 微秒（NaT 自动映射为 int64 最小值）
                out[col] = d.values.astype("datetime64[us]").astype("int64")
        elif pd.api.types.is_integer_dtype(cd) \
                and not pd.api.types.is_bool_dtype(cd):
            out[col] = pd.to_numeric(out[col], errors="coerce").astype(cd)
    return out


def _window_begin(cache: pd.DataFrame, name: str) -> int:
    """增量窗口起点。

    - 披露日/交易日语义（trade_date/ann_date）：缓存该列最大值 + 1 天；
    - **报告期语义（预告/快报）**：过滤参数是报告期，但水位要按**公告日**定——
      否则会漏掉「缓存最后公告日之后、公告但报告期 ≤ 缓存最大报告期」的行
      （实测：缓存 rp 已到 2026-12-31，而 10 月公告的三季报预告 rp=09-30 会被
      窗口起点跳过）。起点 = 最后公告日（该日行重拉后由全行去重吸收）。
    """
    if name in REPORT_PERIOD_TABLES:
        col = cache["ann_date"]
    else:
        col = cache[date_col_of(name)]
    if pd.api.types.is_integer_dtype(col):
        last = pd.to_datetime(pd.Series([int(col.max())]), unit="us").iloc[0]
    else:
        last = pd.to_datetime(col).max()
    # 报告期语义表按末日重拉（由全行去重吸收），避免漏掉末日晚间补发的公告；
    # 其余交易日/披露日表推进 +1 天。
    if name in REPORT_PERIOD_TABLES:
        b = last.date()
    else:
        b = (last + pd.Timedelta(days=1)).date()
    return int(b.strftime("%Y%m%d"))


def date_col_of(name: str) -> str:
    """表 → 缓存中作为水位/排序依据的日期列。"""
    return {"profit_notice": "report_period", "profit_express": "report_period"}.get(
        name, TABLES[name][1])


def update_table(ds, cache_root: Path, name: str, end: dt.date,
                 begin_override: int | None) -> dict:
    """单表增量：读缓存定窗口 → SDK 拉取 → 归一合并 → 原子写。返回统计。"""
    method, date_col, lookforward = TABLES[name]
    path = cache_root / f"{name}.parquet"
    if not path.exists():
        raise FileNotFoundError(f"[{name}] 本地底表不存在：{path}（请先初始化全量缓存）")
    cache = pd.read_parquet(path)
    if name in ROLLING_TABLES:
        back, fwd = ROLLING_TABLES[name]
        begin = begin_override or int((end - dt.timedelta(days=back)).strftime("%Y%m%d"))
        end_eff = end + dt.timedelta(days=fwd)
    else:
        begin = begin_override or _window_begin(cache, name)
        if lookforward is not None:  # 报告期语义：终点外推覆盖未披露完的报告期
            end_eff = end + pd.Timedelta(days=lookforward)
        else:
            end_eff = end
    log.info("[%s] 窗口 %s..%s（语义=%s，缓存 %d 行）", name, begin, end_eff,
             date_col, len(cache))

    codes = ds.get_code_list("EXTRA_STOCK_A")
    # 全A 一次调用的服务端行为未知，防御性分批（ AmazingData 单连接串行）
    frames = []
    batch = 500
    for i in range(0, len(codes), batch):
        raw = getattr(ds._info, method)(codes[i:i + batch],
                                        local_path=ds._local_path,
                                        is_local=False, begin_date=begin,
                                        end_date=int(end_eff.strftime("%Y%m%d")))
        frames.append(_norm(raw))
    incr = pd.concat([f for f in frames if len(f)], ignore_index=True) \
        if any(len(f) for f in frames) else pd.DataFrame()
    if incr.empty:
        log.info("[%s] 服务端无增量行", name)
        return {"name": name, "pulled": 0, "added": 0}
    incr = _map_columns(incr, list(cache.columns))
    if "code" in cache.columns:
        na_code = int(incr["code"].isna().sum())
        if na_code == len(incr):
            raise RuntimeError(
                f"[{name}] SDK 增量 {len(incr)} 行全部缺失 code 列，拒绝写入损坏数据"
            )
        if na_code:
            log.warning("[%s] 丢弃 %d/%d 条缺失 code 的增量行", name, na_code, len(incr))
            incr = incr.loc[incr["code"].notna()].copy()
    incr = _cast_to_cache(incr, cache, date_col)
    if incr.empty:
        log.warning("[%s] 清洗后增量为空，跳过写入", name)
        return {"name": name, "pulled": 0, "added": 0}

    merged = pd.concat([cache, incr], ignore_index=True)
    before = len(merged)
    merged = merged.drop_duplicates().reset_index(drop=True)
    merged = merged.sort_values([date_col] + (["code"] if "code" in merged.columns
                                              else [])).reset_index(drop=True)
    write_parquet_atomic(merged, path)
    added = len(merged) - len(cache)
    log.info("[%s] 拉取 %d 行 → 去重后 +%d 行（缓存 %d → %d）",
             name, len(incr), added, len(cache), len(merged))
    return {"name": name, "pulled": int(len(incr)), "added": int(added),
            "rows": int(len(merged))}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tables", default="all",
                    help=f"逗号分隔或 all；可用：{','.join(TABLES)}")
    ap.add_argument("--begin", type=int, default=None,
                    help="手工放宽增量起点（YYYYMMDD；默认=缓存最新日期+1）")
    ap.add_argument("--end", type=int, default=None,
                    help="增量终点（YYYYMMDD；默认=今天）")
    ap.add_argument("--log-file", default=None, metavar="PATH",
                    help="把日志同时写入该文件（支持 {date} 占位 = YYYYMMDD）；"
                         "计划任务用，避免失败无痕")
    args = ap.parse_args()

    if args.log_file:
        attach_file_log("update_sdk_events", args.log_file, root=ROOT)

    names = list(TABLES) if args.tables == "all" else \
        [t.strip() for t in args.tables.split(",") if t.strip()]
    unknown = [t for t in names if t not in TABLES]
    if unknown:
        ap.error(f"未知表 {unknown}；可用：{list(TABLES)}")

    end = (dt.date.today() if args.end is None
           else dt.datetime.strptime(str(args.end), "%Y%m%d").date())
    cache_root = Path(str(Config.cache()["root"]))
    ds = _make_ds()
    t0 = time.time()
    stats = []
    for name in names:
        try:
            stats.append(update_table(ds, cache_root, name, end, args.begin))
        except Exception as exc:  # noqa: BLE001 - 单表失败不阻断其余表
            log.error("[%s] 失败：%s", name, exc)
            stats.append({"name": name, "error": str(exc)[:120]})
    log.info("全部完成 %.0fs：%s", time.time() - t0, stats)
    failed = [s["name"] for s in stats if "error" in s]
    if failed:
        log.error("以下 %d 张 SDK 事件表失败：%s", len(failed), failed)
        sys.exit(1)


def _make_ds():
    """独立建源（本脚本独占 SDK 会话）。"""
    from data.datasource import create_datasource

    return create_datasource()


if __name__ == "__main__":
    main()
