"""另类数据 L1 传输层：东方财富全市场主力机构持仓（六类）与上市公司股票回购预案。

数据源（均为全 A 覆盖、历史深度覆盖 2017–2026）：
1. **主力机构季度持仓**（``ak.stock_report_fund_hold``，底层 ``data.eastmoney.com/dataapi/zlsj/list``）：
   - 6 类机构：``基金持仓``（Q2/Q4 全量持股 ~5,300 只，Q1/Q3 重仓 ~3,900 只）、
     ``QFII持仓``、``社保持仓``、``券商持仓``、``保险持仓``、``信托持仓``；
   - 落盘 ``<cache_root>/alt_inst_hold_em.parquet``。
   - **PIT 严格法定最晚披露日口径**：
     - 基金季报 Q1(03-31)→05-01、Q3(09-30)→11-01；基金中报 Q2(06-30)→09-01；基金年报 Q4(12-31)→04-01；
     - 非基金主力（取自上市公司定期报告十大股东）：Q1→05-01、Q2→09-01、Q3→11-01、Q4→05-01。
2. **上市公司股票回购**（``ak.stock_repurchase_em``，全历史 6,000+ 条，2006–2026）：
   - 落盘 ``<cache_root>/alt_repurchase_em.parquet``；
   - **PIT 防前视红线**：东财回购表原地覆写最新价格/金额上限，下游因子层**严禁**锚定到 ``start_date``
     （否则泄露后续上调上限的未来涨幅），必须严格锚定到 ``latest_ann_date + 1 交易日``。

用法::

    python -m data.altdata.source_inst_em --start-year 2017 --end-year 2026
"""
from __future__ import annotations

import argparse
import logging
import time
from pathlib import Path

import pandas as pd

from config import Config
from data.atomic_io import write_parquet_atomic
from data.textmining.source_ths import to_code_std

log = logging.getLogger("source_inst_em")

INST_SYMBOLS: tuple[str, ...] = (
    "基金持仓",
    "QFII持仓",
    "社保持仓",
    "券商持仓",
    "保险持仓",
    "信托持仓",
)

INST_TYPE_KEY: dict[str, str] = {
    "基金持仓": "fund",
    "QFII持仓": "qfii",
    "社保持仓": "social",
    "券商持仓": "broker",
    "保险持仓": "insur",
    "信托持仓": "trust",
}


def quarter_dates(start_year: int = 2017, end_year: int = 2026,
                  as_of: pd.Timestamp | None = None) -> list[str]:
    """生成 ``[start_year, end_year]`` 内已过期的季度末日期 ``YYYYMMDD``。"""
    cutoff = pd.Timestamp.today().normalize() if as_of is None else pd.Timestamp(as_of)
    out: list[str] = []
    for y in range(start_year, end_year + 1):
        for md in ("0331", "0630", "0930", "1231"):
            d = pd.Timestamp(f"{y}{md}")
            if d <= cutoff:
                out.append(f"{y}{md}")
    return out


def pit_effective_date(report_date: str, inst_type: str) -> pd.Timestamp:
    """将报告期映射为法定最晚披露截止日后的首个自然日（保守无前视）。"""
    d = pd.Timestamp(report_date)
    y, m = d.year, d.month
    if m == 3:
        return pd.Timestamp(year=y, month=5, day=1)
    if m == 6:
        return pd.Timestamp(year=y, month=9, day=1)
    if m == 9:
        return pd.Timestamp(year=y, month=11, day=1)
    # m == 12：基金年报法定 3 月底前披露完毕（04-01）；上市公司年报法定 4 月底前（05-01）
    if inst_type == "fund":
        return pd.Timestamp(year=y + 1, month=4, day=1)
    return pd.Timestamp(year=y + 1, month=5, day=1)


def _normalize_inst_df(df: pd.DataFrame, report_date: str, symbol: str) -> pd.DataFrame:
    if df is None or df.empty:
        return pd.DataFrame()
    itype = INST_TYPE_KEY[symbol]
    # 兼容不同机构类型偶发列名差异
    col_map = {
        "股票代码": "raw_code",
        "股票简称": "name",
        "持有基金家数": "holder_cnt",
        "持有家数": "holder_cnt",
        "持股总数": "hold_shares",
        "持股市值": "hold_mv",
        "持股变化": "chg_type",
        "持股变动数值": "chg_shares",
        "持股变动比例": "chg_ratio",
    }
    sub = df.rename(columns={k: v for k, v in col_map.items() if k in df.columns}).copy()
    if "raw_code" not in sub.columns:
        return pd.DataFrame()
    sub["code"] = sub["raw_code"].astype(str).str.zfill(6).map(to_code_std)
    sub["report_date"] = pd.Timestamp(report_date)
    sub["pit_date"] = pit_effective_date(report_date, itype)
    sub["inst_type"] = itype
    for col in ("holder_cnt", "hold_shares", "hold_mv", "chg_shares", "chg_ratio"):
        if col not in sub.columns:
            sub[col] = pd.NA
        sub[col] = pd.to_numeric(sub[col], errors="coerce")
    if "chg_type" not in sub.columns:
        sub["chg_type"] = ""
    keep = ["code", "report_date", "pit_date", "inst_type",
            "holder_cnt", "hold_shares", "hold_mv", "chg_type", "chg_shares", "chg_ratio"]
    return sub[keep].dropna(subset=["code"])


def fetch_inst_hold_em(
    start_year: int = 2017,
    end_year: int = 2026,
    *,
    symbols: tuple[str, ...] = INST_SYMBOLS,
    existing_path: Path | None = None,
    sleep_sec: float = 0.15,
    retries: int = 3,
) -> pd.DataFrame:
    """拉取六类主力机构季度持仓（支持增量续拉已落盘季度）。"""
    import akshare as ak

    frames: list[pd.DataFrame] = []
    done_keys: set[tuple[str, str]] = set()
    if existing_path is not None and existing_path.exists():
        old = pd.read_parquet(existing_path)
        if not old.empty:
            frames.append(old)
            for rd, it in old[["report_date", "inst_type"]].drop_duplicates().itertuples(index=False):
                done_keys.add((pd.Timestamp(rd).strftime("%Y%m%d"), str(it)))
            log.info("已加载本地缓存 %d 行（%d 个季度×机构切片）", len(old), len(done_keys))

    qdates = quarter_dates(start_year, end_year)
    total = len(qdates) * len(symbols)
    fetched = 0
    for idx_q, qd in enumerate(qdates, 1):
        for sym in symbols:
            itype = INST_TYPE_KEY[sym]
            if (qd, itype) in done_keys:
                continue
            df_raw = None
            for attempt in range(retries):
                try:
                    df_raw = ak.stock_report_fund_hold(symbol=sym, date=qd)
                    break
                except Exception as e:
                    if attempt == retries - 1:
                        log.warning("[%s %s] 失败（跳过）: %s", qd, sym, str(e)[:100])
                    else:
                        time.sleep(0.5 * (attempt + 1))
            if df_raw is not None and not df_raw.empty:
                norm = _normalize_inst_df(df_raw, qd, sym)
                if not norm.empty:
                    frames.append(norm)
                    fetched += 1
            if sleep_sec > 0:
                time.sleep(sleep_sec)
        if idx_q % 4 == 0 or idx_q == len(qdates):
            log.info("进度 %d/%d 季度（本轮新增 %d 切片 / 总计划 %d）", idx_q, len(qdates), fetched, total)

    if not frames:
        return pd.DataFrame()
    out = pd.concat(frames, ignore_index=True)
    out = out.drop_duplicates(subset=["code", "report_date", "inst_type"], keep="last")
    out = out.sort_values(["report_date", "inst_type", "code"]).reset_index(drop=True)
    return out


def fetch_repurchase_em() -> pd.DataFrame:
    """拉取全 A 上市公司股票回购预案与进度表并标准化代码与数值列。"""
    import akshare as ak

    raw = ak.stock_repurchase_em()
    if raw is None or raw.empty:
        return pd.DataFrame()
    col_map = {
        "股票代码": "raw_code",
        "股票简称": "name",
        "最新价": "latest_price",
        "计划回购价格区间": "plan_price_raw",
        "计划回购数量区间-下限": "plan_shares_min",
        "计划回购数量区间-上限": "plan_shares_max",
        "占公告前一日总股本比例-下限": "plan_pct_min",
        "占公告前一日总股本比例-上限": "plan_pct_max",
        "计划回购金额区间-下限": "plan_amt_min",
        "计划回购金额区间-上限": "plan_amt_max",
        "回购起始时间": "start_date",
        "实施进度": "progress",
        "已回购股份价格区间-下限": "exec_price_min",
        "已回购股份价格区间-上限": "exec_price_max",
        "已回购股份数量": "exec_shares",
        "已回购金额": "exec_amt",
        "最新公告日期": "latest_ann_date",
    }
    df = raw.rename(columns={k: v for k, v in col_map.items() if k in raw.columns}).copy()
    df["code"] = df["raw_code"].astype(str).str.zfill(6).map(to_code_std)
    df["start_date"] = pd.to_datetime(df["start_date"], errors="coerce")
    df["latest_ann_date"] = pd.to_datetime(df["latest_ann_date"], errors="coerce")
    # 计划回购价格上限（可能为单值或 "10.00-15.00" 区间）
    if "plan_price_raw" in df.columns:
        s_px = df["plan_price_raw"].astype(str).str.replace(" ", "", regex=False)
        hi_px = s_px.str.extract(r"(\d+(?:\.\d+)?)\s*$")[0]
        df["plan_price_max"] = pd.to_numeric(hi_px, errors="coerce")
    else:
        df["plan_price_max"] = pd.NA
    for col in ("plan_shares_min", "plan_shares_max", "plan_pct_min", "plan_pct_max",
                "plan_amt_min", "plan_amt_max", "exec_shares", "exec_amt"):
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    keep = [c for c in [
        "code", "name", "start_date", "latest_ann_date", "progress",
        "plan_price_max", "plan_shares_min", "plan_shares_max",
        "plan_pct_min", "plan_pct_max", "plan_amt_min", "plan_amt_max",
        "exec_shares", "exec_amt",
    ] if c in df.columns]
    out = df[keep].dropna(subset=["code", "start_date"]).reset_index(drop=True)
    return out


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s",
                        datefmt="%H:%M:%S")
    ap = argparse.ArgumentParser(description="拉取东财六类机构持仓与股票回购数据")
    ap.add_argument("--start-year", type=int, default=2017)
    ap.add_argument("--end-year", type=int, default=2026)
    ap.add_argument("--skip-inst", action="store_true")
    ap.add_argument("--skip-repurchase", action="store_true")
    ap.add_argument("--force", action="store_true", help="忽略本地已有季度全量重拉")
    args = ap.parse_args(argv)

    croot = Path(str(Config.cache()["root"]))
    if not args.skip_inst:
        out_inst = croot / "alt_inst_hold_em.parquet"
        df_inst = fetch_inst_hold_em(
            args.start_year, args.end_year,
            existing_path=None if args.force else out_inst,
        )
        write_parquet_atomic(df_inst, out_inst)
        log.info("机构持仓落盘 %s: %d 行, %d 股票, 报告期 %s..%s",
                 out_inst.name, len(df_inst), df_inst["code"].nunique(),
                 df_inst["report_date"].min().date(), df_inst["report_date"].max().date())

    if not args.skip_repurchase:
        out_rep = croot / "alt_repurchase_em.parquet"
        df_rep = fetch_repurchase_em()
        write_parquet_atomic(df_rep, out_rep)
        log.info("股票回购落盘 %s: %d 行, %d 股票, 起始日 %s..%s",
                 out_rep.name, len(df_rep), df_rep["code"].nunique(),
                 df_rep["start_date"].min().date(), df_rep["start_date"].max().date())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
