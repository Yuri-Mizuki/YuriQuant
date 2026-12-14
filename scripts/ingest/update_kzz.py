"""全历史可转债（含已强赎/到期/退市违约债，零幸存者偏差）PIT 数据拉取与本地 Parquet 缓存。

产物落 ``D:/data/parquet/``（遵循 ``Config.paths()['cache_root']``）：
  - ``kzz_daily.parquet``：2018-01-01 ~ 最新日线 OHLCV（date, code, open, high, low, close, volume, amount）；
  - ``kzz_meta.parquet``：发行与转股主表（code, stock_code, listed_date, conv_start_date, conv_end_date,
    trade_date_last, forced_conv_date, is_forced, init_conv_price, issue_size_yi）；
  - ``kzz_conv_change.parquet``：历次转股价调整（code, ann_date, change_date, conv_price, change_reason）；
  - ``kzz_share.parquet``：剩余规模变动（code, ann_date, change_date, bond_share, conv_share）。

用法::
    python -m scripts.ingest.update_kzz
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import akshare as ak
import AmazingData as ad
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config import Config  # noqa: E402
from data.atomic_io import write_parquet_atomic  # noqa: E402
from data.datasource import create_datasource  # noqa: E402

CACHE_ROOT = Path(str(Config.paths()["cache_root"]))
BEGIN_DATE = 20180101


def _add_suffix(code6: str) -> str | None:
    c = str(code6).strip()
    if "." in c:
        return c
    if len(c) != 6 or not c.isdigit():
        return None
    if c.startswith("11"):
        return f"{c}.SH"
    if c.startswith("12"):
        return f"{c}.SZ"
    return None


def collect_all_kzz_codes(ds) -> list[str]:
    """合并东财全历史可转债列表（含退市/强赎）与 AmazingData 当前在市列表。"""
    codes: set[str] = set()
    df_em = ak.bond_cb_list_em()
    for c in df_em["债券代码"].astype(str):
        sc = _add_suffix(c)
        if sc:
            codes.add(sc)
    try:
        live = ds._base.get_code_list(security_type="EXTRA_KZZ") or []
        for c in live:
            sc = _add_suffix(str(c))
            if sc:
                codes.add(sc)
    except Exception as exc:  # noqa: BLE001
        print(f"[warn] get_code_list(EXTRA_KZZ) 失败: {exc}", flush=True)
    return sorted(codes)


def main() -> None:
    t0 = time.time()
    ds = create_datasource()
    lp = ds._local_path
    codes = collect_all_kzz_codes(ds)
    print(f"[1/4] 全历史可转债代码共 {len(codes)} 只", flush=True)

    # ---- 1. 发行 / 转股 / 转股价变动 / 剩余规模（一次性按全量代码拉取） ----
    print("[2/4] 拉取发行/转股/转股价变动/剩余规模主表...", flush=True)
    info = ds._info
    iss = info.get_kzz_issuance(codes, local_path=lp, is_local=False)
    conv = info.get_kzz_conv(codes, local_path=lp, is_local=False)
    cchg = info.get_kzz_conv_change(codes, local_path=lp, is_local=False)
    sh = info.get_kzz_share(codes, local_path=lp, is_local=False)

    # 合并发行 + 转股为简洁 meta 表
    iss_sub = pd.DataFrame()
    if iss is not None and len(iss):
        iss_cols = [c for c in ("MARKET_CODE", "STOCK_CODE", "LISTED_DATE", "LIST_ISSUE_SIZE", "TERM_YEAR") if c in iss.columns]
        iss_sub = iss[iss_cols].drop_duplicates("MARKET_CODE", keep="last")
    conv_sub = pd.DataFrame()
    if conv is not None and len(conv):
        conv_cols = [
            c for c in (
                "MARKET_CODE", "CONV_NAME", "CONV_PRICE", "CONV_START_DATE",
                "CONV_END_DATE", "TRADE_DATE_LAST", "FORCED_CONV_DATE", "IS_FORCED", "ANN_DATE",
            )
            if c in conv.columns
        ]
        conv_sub = conv[conv_cols].drop_duplicates("MARKET_CODE", keep="last")

    meta = pd.merge(iss_sub, conv_sub, on="MARKET_CODE", how="outer") if (len(iss_sub) and len(conv_sub)) else (iss_sub if len(iss_sub) else conv_sub)
    meta = meta.rename(columns={
        "MARKET_CODE": "code",
        "STOCK_CODE": "stock_code",
        "LISTED_DATE": "listed_date",
        "LIST_ISSUE_SIZE": "issue_size_wan",
        "TERM_YEAR": "term_year",
        "CONV_NAME": "name",
        "CONV_PRICE": "latest_conv_price",
        "CONV_START_DATE": "conv_start_date",
        "CONV_END_DATE": "conv_end_date",
        "TRADE_DATE_LAST": "trade_date_last",
        "FORCED_CONV_DATE": "forced_conv_date",
        "IS_FORCED": "is_forced",
        "ANN_DATE": "conv_ann_date",
    })
    write_parquet_atomic(meta, CACHE_ROOT / "kzz_meta.parquet")
    print(f"      kzz_meta: {meta.shape}", flush=True)

    if cchg is not None and len(cchg):
        cchg_out = cchg.rename(columns={
            "MARKET_CODE": "code",
            "CHANGE_DATE": "change_date",
            "ANN_DATE": "ann_date",
            "CONV_PRICE": "conv_price",
            "CHANGE_REASON": "change_reason",
        })
        write_parquet_atomic(cchg_out, CACHE_ROOT / "kzz_conv_change.parquet")
        print(f"      kzz_conv_change: {cchg_out.shape}", flush=True)

    if sh is not None and len(sh):
        sh_out = sh.rename(columns={
            "MARKET_CODE": "code",
            "CHANGE_DATE": "change_date",
            "ANN_DATE": "ann_date",
            "BOND_SHARE": "bond_share",
            "CONV_SHARE": "conv_share",
            "CHANGE_REASON": "change_reason",
        })
        write_parquet_atomic(sh_out, CACHE_ROOT / "kzz_share.parquet")
        print(f"      kzz_share: {sh_out.shape}", flush=True)

    # ---- 2. 分批拉取 2018-01-01 ~ 今日日线 K 线 ----
    print("[3/4] 分批拉取 2018–2026 日线 OHLCV...", flush=True)
    end_int = int(pd.Timestamp.today().strftime("%Y%m%d"))
    period_day = ad.constant.Period.day.value
    mkt = ds._market
    frames = []
    batch_size = 100
    for i in range(0, len(codes), batch_size):
        batch = codes[i : i + batch_size]
        kl = mkt.query_kline(batch, begin_date=BEGIN_DATE, end_date=end_int, period=period_day)
        if isinstance(kl, dict):
            for c, df in kl.items():
                if df is not None and len(df):
                    d = df.copy()
                    d["code"] = c
                    frames.append(d)
        if (i // batch_size + 1) % 3 == 0 or i + batch_size >= len(codes):
            print(f"      进度 {min(i + batch_size, len(codes))}/{len(codes)}, 已收 {len(frames)} 只 ({time.time()-t0:.0f}s)", flush=True)

    if not frames:
        raise RuntimeError("未拉取到任何可转债日线数据")
    daily = pd.concat(frames, ignore_index=True)
    daily["date"] = pd.to_datetime(daily["kline_time"]).dt.normalize()
    keep_cols = ["date", "code", "open", "high", "low", "close", "volume", "amount"]
    daily = daily[keep_cols].dropna(subset=["date", "code", "close"])
    daily = daily.drop_duplicates(["date", "code"], keep="last").sort_values(["date", "code"]).reset_index(drop=True)
    for col in ("open", "high", "low", "close", "volume", "amount"):
        daily[col] = pd.to_numeric(daily[col], errors="coerce").astype("float32")
    write_parquet_atomic(daily, CACHE_ROOT / "kzz_daily.parquet")
    print(f"[4/4] 完成！kzz_daily: {daily.shape}, 覆盖 {daily['code'].nunique()} 只, 日期 {daily['date'].min().date()} ~ {daily['date'].max().date()} ({time.time()-t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
