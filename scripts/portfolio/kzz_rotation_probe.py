"""可转债全历史无幸存者偏差 PIT 轮动与双低策略审计（2018-01 ~ 2026-12）。

数据底座（scripts/ingest/update_kzz.py 产出，987 只含已强赎及蓝盾/搜特/广汇等退市违约债）：
  - kzz_daily.parquet / kzz_meta.parquet / kzz_conv_change.parquet / kzz_share.parquet
  - 正股未复权收盘价（daily_all_a.parquet）、正股复权价（_base/close_adj.parquet）、ST 状态（history_stock_status.parquet）

审计内容：
  Stage 1：全市场等权 vs 裸双低 vs 防雷双低 vs 三低 vs 低溢价动量 vs 三因子合成（周/双周/月 × 5 相位均值，10bp/20bp 单边成本压力）；
  Stage 2：最优可转债腿与 yqcore-k15 / breadth / etf_monthly / inc_pure 相关性（全段 + 尾部）与三腿账户配比检验（2020-01 ~ 2026-11）。

产物落 reports/kzz_rotation_probe/。
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backtest import calendar as CAL  # noqa: E402
from config import Config  # noqa: E402
from scripts.portfolio.multi_strategy_alloc_audit import (  # noqa: E402
    load_etf_monthly_5phase_return,
    load_inc_pure_ledger_return,
    load_yqcore_returns,
    simulate_blend,
    summarize_series,
)
from stats.perf import annual_return, max_drawdown, sharpe_ratio  # noqa: E402

OUT_DIR = ROOT / "reports" / "kzz_rotation_probe"
CACHE_ROOT = Path(str(Config.paths()["cache_root"]))
BASE_DIR = ROOT / "reports" / "alla_rolling" / "_base"
START_TS = pd.Timestamp("2018-01-01")
PHASES = (0, 1, 2, 3, 4)


def load_kzz_panels() -> dict:
    """构建全历史 PIT 可转债宽表：价格/成交额/转股价/溢价率/双低/剩余规模/正股动量/防雷掩码。"""
    daily = pd.read_parquet(CACHE_ROOT / "kzz_daily.parquet")
    meta = pd.read_parquet(CACHE_ROOT / "kzz_meta.parquet")
    cchg = pd.read_parquet(CACHE_ROOT / "kzz_conv_change.parquet")
    sh = pd.read_parquet(CACHE_ROOT / "kzz_share.parquet")

    daily["date"] = pd.to_datetime(daily["date"]).dt.normalize()
    daily = daily[daily["date"] >= START_TS]

    kzz_close = daily.pivot_table(index="date", columns="code", values="close", aggfunc="last").sort_index()
    kzz_open = daily.pivot_table(index="date", columns="code", values="open", aggfunc="last").reindex_like(kzz_close)
    kzz_amt = daily.pivot_table(index="date", columns="code", values="amount", aggfunc="last").reindex_like(kzz_close)
    cal = pd.DatetimeIndex(kzz_close.index)
    codes = list(kzz_close.columns)

    # 1. 转债 → 正股映射
    meta_map = meta.drop_duplicates("code", keep="last").set_index("code")
    stock_of = {
        c: str(meta_map.at[c, "stock_code"])
        for c in codes
        if c in meta_map.index and pd.notna(meta_map.at[c, "stock_code"])
    }
    stock_codes = sorted(set(stock_of.values()))

    # 2. 正股未复权收盘价（用于转股价值） + 正股复权价（用于 20 日动量） + ST 状态
    t0 = (cal.min() - pd.Timedelta(days=60)).to_pydatetime()
    raw_tbl = pq.read_table(
        CACHE_ROOT / "daily_all_a.parquet",
        columns=["date", "code", "close"],
        filters=[("date", ">=", t0)],
    )
    rdf = raw_tbl.to_pandas().reset_index()
    rdf["date"] = pd.to_datetime(rdf["date"]).dt.normalize()
    rdf = rdf[rdf["code"].isin(stock_codes)]
    stk_raw_wide = rdf.pivot_table(index="date", columns="code", values="close", aggfunc="last").sort_index()
    stk_raw_wide = stk_raw_wide.reindex(cal).ffill()

    stk_adj = pd.read_parquet(BASE_DIR / "close_adj.parquet").reindex(index=cal)
    stk_mom20_wide = (stk_adj / stk_adj.shift(20) - 1.0)

    p_stat = CACHE_ROOT / "history_stock_status.parquet"
    if p_stat.exists():
        st_tbl = pq.read_table(
            p_stat,
            columns=["date", "code", "is_st"],
            filters=[("date", ">=", cal.min().to_pydatetime())],
        )
        sdf = st_tbl.to_pandas().reset_index()
        sdf["date"] = pd.to_datetime(sdf["date"]).dt.normalize()
        sdf = sdf[sdf["code"].isin(stock_codes)]
        stk_st_wide = sdf.pivot_table(index="date", columns="code", values="is_st", aggfunc="last")
        stk_st_wide = stk_st_wide.reindex(cal).fillna(False).astype(bool)
    else:
        stk_st_wide = pd.DataFrame(False, index=cal, columns=stock_codes)

    # 映射到转债列空间
    stk_raw_k = pd.DataFrame(
        {c: stk_raw_wide[stock_of[c]] for c in codes if c in stock_of and stock_of[c] in stk_raw_wide.columns},
        index=cal,
    ).reindex(columns=codes)
    stk_mom20_k = pd.DataFrame(
        {c: stk_mom20_wide[stock_of[c]] for c in codes if c in stock_of and stock_of[c] in stk_mom20_wide.columns},
        index=cal,
    ).reindex(columns=codes)
    stk_st_k = pd.DataFrame(
        {c: stk_st_wide[stock_of[c]] for c in codes if c in stock_of and stock_of[c] in stk_st_wide.columns},
        index=cal,
    ).reindex(columns=codes).fillna(False).astype(bool)

    # 3. 严格 PIT 转股价宽表（按 change_date 生效并前向填充；无记录时才回退 latest_conv_price）
    cchg = cchg.copy()
    cchg["eff"] = pd.to_datetime(cchg["change_date"].astype(str), format="%Y%m%d", errors="coerce")
    cchg["conv_price"] = pd.to_numeric(cchg["conv_price"], errors="coerce")
    cchg = cchg.dropna(subset=["code", "eff", "conv_price"]).sort_values(["code", "eff"])
    cp_cols = {}
    for c, g in cchg.groupby("code"):
        if c not in kzz_close.columns:
            continue
        g = g.drop_duplicates("eff", keep="last")
        s = pd.Series(g["conv_price"].to_numpy(), index=pd.DatetimeIndex(g["eff"]))
        # reindex 到 cal 并 ffill（注意：首条生效日在 cal[0] 之前时，合并索引再 ffill）
        u = s.reindex(s.index.union(cal)).sort_index().ffill().reindex(cal)
        cp_cols[c] = u
    conv_price = pd.DataFrame(cp_cols, index=cal).reindex(columns=codes)
    # 少量缺变动记录的转债用 meta.latest_conv_price 兜底
    for c in codes:
        if conv_price[c].isna().all() and c in meta_map.index:
            v = pd.to_numeric(meta_map.at[c, "latest_conv_price"], errors="coerce")
            if np.isfinite(v) and v > 0:
                conv_price[c] = float(v)

    # 4. 严格 PIT 剩余规模（亿元，按 ann_date 生效并 ffill；缺失时用发行规模兜底）
    sh = sh.copy()
    sh["ann"] = pd.to_datetime(sh["ann_date"].astype(str), format="%Y%m%d", errors="coerce")
    sh["chg"] = pd.to_datetime(sh["change_date"].astype(str), format="%Y%m%d", errors="coerce")
    sh["eff"] = sh["ann"].fillna(sh["chg"])
    sh["bond_share"] = pd.to_numeric(sh["bond_share"], errors="coerce")
    sh = sh.dropna(subset=["code", "eff", "bond_share"]).sort_values(["code", "eff"])
    sh_cols = {}
    for c, g in sh.groupby("code"):
        if c not in kzz_close.columns:
            continue
        g = g.drop_duplicates("eff", keep="last")
        s = pd.Series(g["bond_share"].to_numpy() / 1e4, index=pd.DatetimeIndex(g["eff"]))  # 万元 → 亿元
        u = s.reindex(s.index.union(cal)).sort_index().ffill().reindex(cal)
        sh_cols[c] = u
    rem_size = pd.DataFrame(sh_cols, index=cal).reindex(columns=codes)
    for c in codes:
        if rem_size[c].isna().all() and c in meta_map.index and "issue_size_wan" in meta_map.columns:
            v = pd.to_numeric(meta_map.at[c, "issue_size_wan"], errors="coerce")
            if np.isfinite(v) and v > 0:
                rem_size[c] = float(v) / 1e4

    # 5. 核心指标
    conv_val = (100.0 / conv_price.where(conv_price > 0)) * stk_raw_k
    prem = kzz_close / conv_val.where(conv_val > 0) - 1.0
    double_low = kzz_close + prem * 100.0
    bond_mom20 = kzz_close / kzz_close.shift(20) - 1.0
    adv20 = kzz_amt.rolling(20, min_periods=5).mean()
    listed_days = kzz_close.notna().cumsum()

    # 6. 临近强赎 / 最后交易日排除掩码（实盘提前 15 个交易日不新买）
    # 用每只债在 kzz_daily 里的最后交易日（对于已退市/强赎债 = 真实退市日；对在市债 = 最新交易日）
    # 注意：不能用未来退市日去“预先躲避违约崩盘债”！只对 meta 中标注 is_forced==1 或正常到期的债，
    # 在其公开公告的 trade_date_last / conv_end_date 前 15 交易日禁买；违约债照常暴露！
    not_near_call = pd.DataFrame(True, index=cal, columns=codes)
    for c in codes:
        if c not in meta_map.index:
            continue
        row = meta_map.loc[c]
        # 仅当明确公告强赎(is_forced==1)或正常到期(trade_date_last存在且末日价>=95非违约)时，模拟提前15日公告期
        tdl = pd.to_datetime(str(row.get("trade_date_last") or ""), format="%Y%m%d", errors="coerce")
        if pd.isna(tdl):
            tdl = pd.to_datetime(str(row.get("forced_conv_date") or ""), format="%Y%m%d", errors="coerce")
        if pd.isna(tdl):
            continue
        last_valid = kzz_close[c].dropna()
        last_px = float(last_valid.iloc[-1]) if len(last_valid) else 0.0
        is_call_or_mature = (int(row.get("is_forced") or 0) == 1) or (last_px >= 95.0)
        if not is_call_or_mature:
            continue
        pos_idx = int(cal.searchsorted(tdl, side="left"))
        cut = max(0, pos_idx - 15)
        if cut < len(cal):
            not_near_call.iloc[cut:, not_near_call.columns.get_loc(c)] = False

    # 基础可交易掩码（有收盘价 + 上市满5日 + 20日均额≥500万）
    base_mask = kzz_close.notna() & (kzz_close > 0) & (listed_days >= 5) & (adv20 >= 5e6)
    # 防雷安全掩码（+ 非ST + 债价≥90防垃圾违约 + 非临近强赎）
    safe_mask = base_mask & (~stk_st_k) & (kzz_close >= 90.0) & not_near_call

    return {
        "cal": cal,
        "close": kzz_close,
        "open": kzz_open,
        "amount": kzz_amt,
        "prem": prem,
        "double_low": double_low,
        "rem_size": rem_size,
        "stk_mom20": stk_mom20_k,
        "bond_mom20": bond_mom20,
        "stk_st": stk_st_k,
        "base_mask": base_mask,
        "safe_mask": safe_mask,
        "not_near_call": not_near_call,
    }


def backtest_kzz_strategy(
    panels: dict,
    score_df: pd.DataFrame,
    mask_df: pd.DataFrame,
    *,
    top_k: int = 20,
    freq: str = "W",
    phase: int = 0,
    cost_one_way: float = 0.0010,  # 10bp 单边（可转债免印花税）
    ascending: bool = True,       # True = 越小越好（如双低）；False = 越大越好（如综合得分）
    buffer_mult: float = 1.0,     # >1 时启用保留缓冲带（如 1.5 表示持仓跌出 1.5*top_k 才卖）
) -> dict:
    """严格 T+1 开盘成交的可转债等权轮动回测（真实处理持仓中途退市/到期平仓）。"""
    cal = panels["cal"]
    close_v = panels["close"].to_numpy(dtype=float)
    open_v = panels["open"].to_numpy(dtype=float)
    score_v = score_df.to_numpy(dtype=float)
    mask_v = mask_df.to_numpy(dtype=bool)
    n_days, n_cols = close_v.shape

    sig_days = set(CAL.rebalance_days(cal, freq, phase=phase))
    exec_days: dict[int, int] = {}  # exec_idx -> sig_idx
    for i in range(n_days - 1):
        if cal[i] in sig_days:
            exec_days[i + 1] = i

    # 状态：当前持仓权重字典 j -> weight（按前一日收盘后权重）
    held: dict[int, float] = {}
    daily_ret = np.zeros(n_days, dtype=float)
    daily_turn = np.zeros(n_days, dtype=float)
    n_hold = np.zeros(n_days, dtype=int)

    for i in range(1, n_days):
        # 1. 检查是否为调仓执行日 E=T+1
        if i in exec_days:
            t = exec_days[i]
            sc = score_v[t]
            mk = mask_v[t]
            # 同时要求 T+1 有开盘价可成交（不买 T+1 停牌债；已持有停牌债则保留直到复牌）
            can_trade_o = np.isfinite(open_v[i]) & (open_v[i] > 0)
            valid_idx = np.where(mk & np.isfinite(sc) & can_trade_o)[0]

            if len(valid_idx) > 0:
                order = np.argsort(sc[valid_idx]) if ascending else np.argsort(-sc[valid_idx])
                ranked = valid_idx[order]
                if buffer_mult > 1.0 and held:
                    rank_map = {int(j): r for r, j in enumerate(ranked)}
                    exit_lim = int(round(top_k * buffer_mult))
                    keep = [j for j in held if j in rank_map and rank_map[j] < exit_lim]
                    add = [int(j) for j in ranked if int(j) not in keep]
                    sel = (keep + add)[:top_k]
                else:
                    sel = [int(j) for j in ranked[:top_k]]
            else:
                sel = []

            # 目标权重（等权）
            target = {j: 1.0 / len(sel) for j in sel} if sel else {}

            # 计算开盘调仓段（昨收→今开 归属旧持仓，今开→今收 归属新持仓）
            r_pre = 0.0
            for j, w in held.items():
                po, pc_prev = open_v[i, j], close_v[i - 1, j]
                if np.isfinite(po) and po > 0 and np.isfinite(pc_prev) and pc_prev > 0:
                    r_pre += w * (po / pc_prev - 1.0)
            # 双边换手
            all_j = set(held.keys()) | set(target.keys())
            turn = sum(abs(target.get(j, 0.0) - held.get(j, 0.0)) for j in all_j)
            fee = turn * cost_one_way
            daily_turn[i] = turn

            r_post = 0.0
            for j, w in target.items():
                po, pc = open_v[i, j], close_v[i, j]
                if np.isfinite(po) and po > 0 and np.isfinite(pc) and pc > 0:
                    r_post += w * (pc / po - 1.0)
            daily_ret[i] = (1.0 + r_pre) * (1.0 + r_post) - 1.0 - fee
            held = target
        else:
            # 非调仓日：按收盘→收盘持仓；若某债当日最后交易日之后无价格，则自动清仓记 0
            r_day = 0.0
            new_held = {}
            for j, w in held.items():
                pc, pc_prev = close_v[i, j], close_v[i - 1, j]
                if np.isfinite(pc) and pc > 0 and np.isfinite(pc_prev) and pc_prev > 0:
                    r_day += w * (pc / pc_prev - 1.0)
                    new_held[j] = w * (pc / pc_prev)
                elif np.isfinite(pc_prev) and pc_prev > 0:
                    # 停牌或退市，留原地等待下一调仓日/退市清零
                    new_held[j] = w
            tot = sum(new_held.values())
            if tot > 1e-12:
                held = {j: w / tot for j, w in new_held.items()}
            daily_ret[i] = r_day
        n_hold[i] = len(held)

    dr = pd.Series(daily_ret, index=cal)
    # 剔除首次建仓前全 0 日
    nz = np.where(n_hold > 0)[0]
    if len(nz):
        dr = dr.iloc[nz[0]:]
        daily_turn = daily_turn[nz[0]:]
    years = max(len(dr) / 252.0, 1e-9)
    return {
        "dr": dr,
        "ann": float(annual_return(dr)),
        "sr": float(sharpe_ratio(dr)),
        "mdd": float(abs(max_drawdown(dr))),
        "s1_ann": float(annual_return(dr.loc[:"2021-12-31"])),
        "s1_sr": float(sharpe_ratio(dr.loc[:"2021-12-31"])),
        "s2_ann": float(annual_return(dr.loc["2022-01-01":])),
        "s2_sr": float(sharpe_ratio(dr.loc["2022-01-01":])),
        "ann_2020": float(annual_return(dr.loc["2020-01-01":])),
        "sr_2020": float(sharpe_ratio(dr.loc["2020-01-01":])),
        "mdd_2020": float(abs(max_drawdown(dr.loc["2020-01-01":]))),
        "turn_ann": float(daily_turn.sum() / years),
    }


def eval_5phases(panels: dict, score_df: pd.DataFrame, mask_df: pd.DataFrame, **kw) -> tuple[dict, pd.Series]:
    res_list = [backtest_kzz_strategy(panels, score_df, mask_df, phase=p, **kw) for p in PHASES]
    drs = pd.concat([r["dr"] for r in res_list], axis=1).mean(axis=1).dropna()
    anns = [r["ann"] for r in res_list]
    summary = {
        "ann": round(float(np.mean(anns)) * 100, 2),
        "spread": round((max(anns) - min(anns)) * 100, 2),
        "sr": round(float(np.mean([r["sr"] for r in res_list])), 3),
        "mdd": round(float(np.mean([r["mdd"] for r in res_list])) * 100, 2),
        "calmar": round(float(np.mean([r["ann"] / max(r["mdd"], 1e-9) for r in res_list])), 3),
        "s1_ann": round(float(np.mean([r["s1_ann"] for r in res_list])) * 100, 2),
        "s1_sr": round(float(np.mean([r["s1_sr"] for r in res_list])), 3),
        "s2_ann": round(float(np.mean([r["s2_ann"] for r in res_list])) * 100, 2),
        "s2_sr": round(float(np.mean([r["s2_sr"] for r in res_list])), 3),
        "ann_20_26": round(float(np.mean([r["ann_2020"] for r in res_list])) * 100, 2),
        "sr_20_26": round(float(np.mean([r["sr_2020"] for r in res_list])), 3),
        "mdd_20_26": round(float(np.mean([r["mdd_2020"] for r in res_list])) * 100, 2),
        "turn": round(float(np.mean([r["turn_ann"] for r in res_list])), 1),
    }
    return summary, drs


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print("[1/3] 构建全历史 PIT 可转债面板（987 只，含已强赎及退市违约债）...", flush=True)
    panels = load_kzz_panels()
    cal = panels["cal"]
    print(f"      日历 {cal[0].date()} ~ {cal[-1].date()} ({len(cal)} 交易日), 每日均可用安全债 {panels['safe_mask'].sum(axis=1).mean():.1f} 只", flush=True)

    # 构造因子面板（严格截面秩，全部 PIT）
    dl = panels["double_low"]
    px = panels["close"]
    prem = panels["prem"]
    sz = panels["rem_size"]
    smom = panels["stk_mom20"]
    bmom = panels["bond_mom20"]
    sm = panels["safe_mask"]
    bm = panels["base_mask"]

    # 截面分位秩（仅在安全池内排，越小越好统一转成越大越好）
    r_dl = (-dl.where(sm)).rank(axis=1, pct=True)          # 低双低 = 高分
    r_sz = (-sz.where(sm)).rank(axis=1, pct=True)          # 小剩余规模 = 高分
    r_smom = smom.where(sm).rank(axis=1, pct=True)         # 正股 20d 强动量 = 高分
    r_bmom = bmom.where(sm).rank(axis=1, pct=True)         # 转债 20d 强动量 = 高分

    triple_low = r_dl + r_sz                               # 三低（双低 + 小规模）
    multi_3f = r_dl + r_sz + r_smom                        # 三因子（双低 + 小规模 + 正股动量）
    multi_3f_b = r_dl + r_sz + r_bmom                      # 三因子（双低 + 小规模 + 转债动量）
    low_prem_mask = sm & (prem <= 0.30)                    # 低溢价池（溢价率 ≤ 30%）

    # 全市场等权基准（每日等权持有全部有价可转债）
    kzz_ret = px.pct_change(fill_method=None)
    ew_dr = kzz_ret.where(bm.shift(1).fillna(False)).mean(axis=1).fillna(0.0)

    print("\n[2/3] Stage 1: 可转债策略族 5 相位横评 (2018-01 ~ 2026-12, 10bp 单边基准)...", flush=True)
    cases = [
        ("1_裸双低_Top20_W (无防雷)", dl, bm, dict(top_k=20, freq="W", ascending=True, cost_one_way=0.0010)),
        ("2_防雷双低_Top20_W", dl, sm, dict(top_k=20, freq="W", ascending=True, cost_one_way=0.0010)),
        ("3_防雷双低_Top20_2W", dl, sm, dict(top_k=20, freq="2W", ascending=True, cost_one_way=0.0010)),
        ("4_防雷双低_Top20_M", dl, sm, dict(top_k=20, freq="M", ascending=True, cost_one_way=0.0010)),
        ("5_防雷双低_Top20_W_buf1.5", dl, sm, dict(top_k=20, freq="W", ascending=True, buffer_mult=1.5, cost_one_way=0.0010)),
        ("6_低价债底_Top20_2W", px, sm, dict(top_k=20, freq="2W", ascending=True, cost_one_way=0.0010)),
        ("7_三低(双低+小规模)_Top20_W", triple_low, sm, dict(top_k=20, freq="W", ascending=False, cost_one_way=0.0010)),
        ("8_三低(双低+小规模)_Top20_2W", triple_low, sm, dict(top_k=20, freq="2W", ascending=False, cost_one_way=0.0010)),
        ("9_三低(双低+小规模)_Top20_M", triple_low, sm, dict(top_k=20, freq="M", ascending=False, cost_one_way=0.0010)),
        ("10_低溢价正股动量_Top20_W", smom, low_prem_mask, dict(top_k=20, freq="W", ascending=False, cost_one_way=0.0010)),
        ("11_低溢价正股动量_Top20_2W", smom, low_prem_mask, dict(top_k=20, freq="2W", ascending=False, cost_one_way=0.0010)),
        ("12_三因子(双低+小规模+股动)_Top20_W", multi_3f, sm, dict(top_k=20, freq="W", ascending=False, cost_one_way=0.0010)),
        ("13_三因子(双低+小规模+股动)_Top20_2W", multi_3f, sm, dict(top_k=20, freq="2W", ascending=False, cost_one_way=0.0010)),
        ("14_三因子(双低+小规模+股动)_Top20_M", multi_3f, sm, dict(top_k=20, freq="M", ascending=False, cost_one_way=0.0010)),
        ("15_三因子(双低+小规模+债动)_Top20_2W", multi_3f_b, sm, dict(top_k=20, freq="2W", ascending=False, cost_one_way=0.0010)),
        ("16_三低_Top20_2W_buf1.5", triple_low, sm, dict(top_k=20, freq="2W", ascending=False, buffer_mult=1.5, cost_one_way=0.0010)),
        ("17_三低_Top20_2W_成本20bp压力", triple_low, sm, dict(top_k=20, freq="2W", ascending=False, cost_one_way=0.0020)),
        ("18_三因子_Top20_2W_成本20bp压力", multi_3f, sm, dict(top_k=20, freq="2W", ascending=False, cost_one_way=0.0020)),
        ("19_双低_Top20_2W_成本20bp压力", dl, sm, dict(top_k=20, freq="2W", ascending=True, cost_one_way=0.0020)),
    ]

    s1_rows = [{
        "strategy": "0_可转债全市场等权基准",
        "ann": round(float(annual_return(ew_dr)) * 100, 2),
        "spread": 0.0,
        "sr": round(float(sharpe_ratio(ew_dr)), 3),
        "mdd": round(float(abs(max_drawdown(ew_dr))) * 100, 2),
        "calmar": round(float(annual_return(ew_dr) / max(abs(max_drawdown(ew_dr)), 1e-9)), 3),
        "s1_ann": round(float(annual_return(ew_dr.loc[:"2021-12-31"])) * 100, 2),
        "s1_sr": round(float(sharpe_ratio(ew_dr.loc[:"2021-12-31"])), 3),
        "s2_ann": round(float(annual_return(ew_dr.loc["2022-01-01":])) * 100, 2),
        "s2_sr": round(float(sharpe_ratio(ew_dr.loc["2022-01-01":])), 3),
        "ann_20_26": round(float(annual_return(ew_dr.loc["2020-01-01":])) * 100, 2),
        "sr_20_26": round(float(sharpe_ratio(ew_dr.loc["2020-01-01":])), 3),
        "mdd_20_26": round(float(abs(max_drawdown(ew_dr.loc["2020-01-01":]))) * 100, 2),
        "turn": 0.0,
    }]
    dr_map: dict[str, pd.Series] = {"ew_kzz": ew_dr}
    for name, sc, mk, kw in cases:
        m, drs = eval_5phases(panels, sc, mk, **kw)
        s1_rows.append({"strategy": name, **m})
        dr_map[name] = drs

    s1_df = pd.DataFrame(s1_rows)
    s1_df.to_csv(OUT_DIR / "stage1_kzz_strategies.csv", index=False)
    print(s1_df.to_string(index=False))

    # ---- Stage 2: 与 yqcore + etf_monthly 组合检验（2020-01 ~ 2026-11 共同窗口） ----
    print("\n[3/3] Stage 2: 与 yqcore + etf_monthly 相关性与账户组合检验 (2020-01 ~ 2026-11)...", flush=True)
    yq = load_yqcore_returns()
    etf = load_etf_monthly_5phase_return()
    inc = load_inc_pure_ledger_return()

    # 选取两条代表性低换手 KZZ 腿：防雷双低_2W、三低_2W、三因子_2W
    kzz_dl = dr_map["3_防雷双低_Top20_2W"].rename("kzz_dl2w")
    kzz_3l = dr_map["8_三低(双低+小规模)_Top20_2W"].rename("kzz_3l2w")
    kzz_3f = dr_map["13_三因子(双低+小规模+股动)_Top20_2W"].rename("kzz_3f2w")

    df = yq.join(etf, how="inner").join(inc, how="inner").join(kzz_dl, how="inner").join(kzz_3l, how="inner").join(kzz_3f, how="inner")
    df = df.loc["2020-01-01":].dropna()
    print(f"      共同对齐窗口: {df.index[0].date()} ~ {df.index[-1].date()} ({len(df)} 日)")

    corr_full = df[["k15", "breadth", "etf_monthly", "inc_pure", "kzz_dl2w", "kzz_3l2w", "kzz_3f2w"]].corr().round(3)
    down = df["k15"] < -0.01
    corr_tail = df.loc[down, ["k15", "breadth", "etf_monthly", "inc_pure", "kzz_dl2w", "kzz_3l2w", "kzz_3f2w"]].corr().round(3)
    print("\n全段日收益相关：")
    print(corr_full.to_string())
    print(f"\nk15 大跌 >1% 尾部相关 ({int(down.sum())} 日)：")
    print(corr_tail.to_string())
    corr_full.to_csv(OUT_DIR / "stage2_corr_full.csv")
    corr_tail.to_csv(OUT_DIR / "stage2_corr_tail.csv")

    blends = [
        ("对照_两腿_k15_50+etf_50", {"k15": 0.50, "etf_monthly": 0.50}),
        ("对照_两腿_k15_60+etf_40", {"k15": 0.60, "etf_monthly": 0.40}),
        ("单腿_kzz_dl2w (双低2W)", {"kzz_dl2w": 1.0}),
        ("单腿_kzz_3l2w (三低2W)", {"kzz_3l2w": 1.0}),
        ("单腿_kzz_3f2w (三因子2W)", {"kzz_3f2w": 1.0}),
        ("三腿_k15_40+etf_35+dl2w_25", {"k15": 0.40, "etf_monthly": 0.35, "kzz_dl2w": 0.25}),
        ("三腿_k15_40+etf_35+3l2w_25", {"k15": 0.40, "etf_monthly": 0.35, "kzz_3l2w": 0.25}),
        ("三腿_k15_40+etf_35+3f2w_25", {"k15": 0.40, "etf_monthly": 0.35, "kzz_3f2w": 0.25}),
        ("三腿_k15_35+etf_35+3l2w_30", {"k15": 0.35, "etf_monthly": 0.35, "kzz_3l2w": 0.30}),
        ("三腿_k15_35+etf_35+3f2w_30", {"k15": 0.35, "etf_monthly": 0.35, "kzz_3f2w": 0.30}),
        ("三腿_k15_30+etf_40+3l2w_30", {"k15": 0.30, "etf_monthly": 0.40, "kzz_3l2w": 0.30}),
        ("三腿_k15_30+etf_40+3f2w_30", {"k15": 0.30, "etf_monthly": 0.40, "kzz_3f2w": 0.30}),
    ]
    b_rows = []
    b_yr = {}
    for name, w in blends:
        s = simulate_blend(df, w, rebal_freq="Q", cost_one_way=0.0010)
        m = summarize_series(s)
        b_yr[name] = m.pop("yearly")
        b_rows.append({"portfolio": name, **m})
    b_df = pd.DataFrame(b_rows)
    b_df.to_csv(OUT_DIR / "stage2_blends.csv", index=False)
    print("\n账户组合对比（季度再平衡，10bp 摩擦）：")
    print(b_df.to_string(index=False))

    yr_df = pd.DataFrame(b_yr).T
    yr_df.to_csv(OUT_DIR / "stage2_yearly.csv")
    print("\n逐年收益(%)：")
    print(yr_df.to_string())

    (OUT_DIR / "audit_summary.json").write_text(
        json.dumps({"stage1": s1_rows, "stage2_blends": b_rows, "stage2_yearly": b_yr}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"\n完成！产物落 {OUT_DIR}")


if __name__ == "__main__":
    main()
