"""全A龙虎榜席位拆解因子面板（lhb_seat 族）→ 并入 all_a_2018_2026。

数据源：``long_hu_bang.parquet``（228 万行，含 ``TRADER_NAME``、``buy_amount``、``sell_amount``）
+ ``market_cap.parquet``（按市值归一化，消除大小盘金额量纲漂移）。

核心机制：
- 同一日多触发理由上榜会重复列出相同营业部，先按
  ``(code, trade_date, TRADER_NAME, flow_mark, buy_amount, sell_amount)`` 去重；
- 将龙虎榜席位拆分为四类：**机构专用**、**拉萨天团（东方财富拉萨营业部，散户拥挤代理）**、
  **陆股通专用**、**其余游资**；
- 在 A 股样本外，机构专用净买入呈显著正向超额，而拉萨散户净买入呈显著反向反转，
  二者之差（``lhb_inst_minus_lasa_20d``）代表纯聪明钱 vs 散户的资金剪刀差。

用法::

    python -m scripts.builders.build_alla_lhb_seat_factors
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.builders import common  # noqa: E402
from scripts.common.cli_common import setup_logging  # noqa: E402

log = setup_logging("build_alla_lhb_seat")
DATASET = "all_a_2018_2026"

LHB_SEAT_LABELS: dict[str, str] = {
    "lhb_inst_net_20d": "龙虎榜机构专用20日净买/市值",
    "lhb_inst_net_5d": "龙虎榜机构专用5日净买/市值",
    "lhb_inst_buy_ratio_20d": "龙虎榜机构买入占比·20日",
    "lhb_inst_cnt_20d": "龙虎榜机构净买天数·20日",
    "lhb_lasa_net_20d": "龙虎榜拉萨席位20日净买/市值",
    "lhb_lasa_ratio_20d": "龙虎榜拉萨席位成交占比·20日",
    "lhb_inst_minus_lasa_20d": "龙虎榜机构减拉萨净买差/市值·20日",
    "lhb_connect_net_20d": "龙虎榜陆股通席位20日净买/市值",
    "lhb_hotmoney_net_20d": "龙虎榜普通游资20日净买/市值",
}


def _pivot_sum(df: pd.DataFrame, col: str, cal_idx: pd.DatetimeIndex,
               codes: pd.Index) -> pd.DataFrame:
    if df.empty:
        return pd.DataFrame(0.0, index=cal_idx, columns=codes, dtype=np.float32)
    g = df.groupby(["eff", "code"], sort=False)[col].sum().unstack("code")
    return g.reindex(index=cal_idx, columns=codes).fillna(0.0).astype(np.float32)


def build_panels(
    cal_idx: pd.DatetimeIndex,
    codes: pd.Index,
    lhb: pd.DataFrame,
    mcap: pd.DataFrame | None = None,
) -> dict[str, pd.DataFrame]:
    """构建 9 个龙虎榜席位拆解因子（纯函数，严格 PIT：trade_date 收盘后披露）。"""
    if lhb is None or lhb.empty:
        return {}

    df = lhb.copy()
    df["eff"] = common.to_datetime_col(df["trade_date"])
    df["buy"] = pd.to_numeric(df.get("buy_amount"), errors="coerce").fillna(0.0)
    df["sell"] = pd.to_numeric(df.get("sell_amount"), errors="coerce").fillna(0.0)
    df = df.dropna(subset=["code", "eff"])
    df = df[df["eff"].isin(cal_idx)].copy()
    if df.empty:
        return {}

    # 同一股票同一日多触发理由会产生完全相同的席位行，去重防双倍计入
    dedup_cols = [c for c in ("code", "eff", "TRADER_NAME", "flow_mark", "buy", "sell") if c in df.columns]
    df = df.drop_duplicates(subset=dedup_cols)
    df["net"] = df["buy"] - df["sell"]
    df["gross"] = df["buy"] + df["sell"]

    trader = df["TRADER_NAME"].fillna("").astype(str)
    is_inst = trader.str.contains("机构专用", regex=False)
    is_conn = trader.str.contains("股通专用", regex=False)
    is_lasa = trader.str.contains("拉萨", regex=False)
    is_hot = ~(is_inst | is_conn | is_lasa)

    # 归一化分母：市值（元）；无市值时退化为 1e9（十亿尺度）
    if mcap is not None and not mcap.empty:
        mc = mcap.reindex(index=cal_idx, columns=codes).ffill().astype(np.float32)
        mc = mc.where(mc > 1e7)  # 防异常极小值爆炸
    else:
        mc = pd.DataFrame(1e9, index=cal_idx, columns=codes, dtype=np.float32)

    tot_buy_20 = _pivot_sum(df, "buy", cal_idx, codes).rolling(20, min_periods=1).sum()
    tot_gross_20 = _pivot_sum(df, "gross", cal_idx, codes).rolling(20, min_periods=1).sum()

    inst_net_d = _pivot_sum(df[is_inst], "net", cal_idx, codes)
    inst_buy_d = _pivot_sum(df[is_inst], "buy", cal_idx, codes)
    lasa_net_d = _pivot_sum(df[is_lasa], "net", cal_idx, codes)
    lasa_gross_d = _pivot_sum(df[is_lasa], "gross", cal_idx, codes)
    conn_net_d = _pivot_sum(df[is_conn], "net", cal_idx, codes)
    hot_net_d = _pivot_sum(df[is_hot], "net", cal_idx, codes)

    inst_net_20 = inst_net_d.rolling(20, min_periods=1).sum()
    inst_net_5 = inst_net_d.rolling(5, min_periods=1).sum()
    lasa_net_20 = lasa_net_d.rolling(20, min_periods=1).sum()
    conn_net_20 = conn_net_d.rolling(20, min_periods=1).sum()
    hot_net_20 = hot_net_d.rolling(20, min_periods=1).sum()

    inst_pos_days = (inst_net_d > 0).astype(np.float32).rolling(20, min_periods=1).sum()

    def _norm(p: pd.DataFrame) -> pd.DataFrame:
        return (p / mc).where(p != 0.0).clip(-0.5, 0.5).astype(np.float32)

    return {
        "lhb_inst_net_20d": _norm(inst_net_20),
        "lhb_inst_net_5d": _norm(inst_net_5),
        "lhb_inst_buy_ratio_20d": (inst_buy_d.rolling(20, min_periods=1).sum() / tot_buy_20.replace(0.0, np.nan)).astype(np.float32),
        "lhb_inst_cnt_20d": inst_pos_days.where(inst_pos_days > 0.0).astype(np.float32),
        "lhb_lasa_net_20d": _norm(lasa_net_20),
        "lhb_lasa_ratio_20d": (lasa_gross_d.rolling(20, min_periods=1).sum() / tot_gross_20.replace(0.0, np.nan)).astype(np.float32),
        "lhb_inst_minus_lasa_20d": _norm(inst_net_20 - lasa_net_20),
        "lhb_connect_net_20d": _norm(conn_net_20),
        "lhb_hotmoney_net_20d": _norm(hot_net_20),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="构建全A龙虎榜席位拆解因子")
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()

    from config import Config
    from research import alla_common as AC

    cache_root = Path(str(Config.cache()["root"]))
    lib_root = Path(str(Config.get()["factor_library"]["root"]))
    ds_dir = lib_root / DATASET

    close_adj = common.load_close_adj()
    lhb = pd.read_parquet(cache_root / "long_hu_bang.parquet")
    mcap_p = AC.BASE_DIR / "market_cap.parquet"
    mcap = pd.read_parquet(mcap_p) if mcap_p.exists() else None

    panels = build_panels(close_adj.index, close_adj.columns, lhb, mcap=mcap)
    log.info("龙虎榜席位因子构建完成：%d 个面板", len(panels))
    common.write_family_panels(
        ds_dir, panels,
        family="lhb_seat", set_name="lhb_seat",
        labels=LHB_SEAT_LABELS, close_adj=close_adj,
        clip=common.CLIP["RATIO"], resume=args.resume,
    )


if __name__ == "__main__":
    main()
