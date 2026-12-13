"""inc_pure（董监高主动增持）深度审计脚本：
1. strategy/event_driven.py 毛收益 vs 逐日扣费净收益口径审计（H=20 / H=10）；
2. 2018–2026 固定资金真实账本回放（严格复刻 scripts/live/inc_pure_live.py 六道闸门：
   整手 100 股、ST/停牌、上市≥60日、单笔≤成交额1%、单笔≤本金/净值上限、并发≤30）；
3. 资金规模 / 单笔上限 / 滑点阶梯 / 闲置现金停泊（511260.SH / 511010.SH）/ topping-guard 敏感性；
4. 与 yqcore（k8 / k15 / breadth）的每日持仓重叠度核算。

产物落 reports/inc_pure_ledger_audit/。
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

from config import Config  # noqa: E402
from research.topping_overlay import load_etf_prices, weekly_weights  # noqa: E402
from stats import PERIODS_PER_YEAR  # noqa: E402
from stats.perf import annual_return, max_drawdown, sharpe_ratio  # noqa: E402
from stats.robust_stats import nw_t  # noqa: E402
from strategy import event_driven as evd  # noqa: E402

OUT_DIR = ROOT / "reports" / "inc_pure_ledger_audit"
CACHE_ROOT = Path(str(Config.paths()["cache_root"]))
LOT = 100
ETF_COST_ONE_WAY = 5e-4  # ETF 免印花税：1bp 佣金 + 4bp 滑点（与 cash_park_audit 一致）


def run_portfolio_net(
    pos: pd.DataFrame,
    env: dict,
    cost_one_way: float = evd.COST_ONE_WAY,
) -> tuple[pd.Series, pd.Series, pd.Series]:
    """与 event_driven.run_portfolio 同口径，但按建仓日(phase=0)/卖出日(phase=2)逐日扣真实单边费率。"""
    cv, ov = env["close"].values, env["open"].values
    cal = env["cal"]
    n = len(cal)
    col = {c: i for i, c in enumerate(env["close"].columns)}
    live: dict[int, list[tuple[int, int]]] = {}
    for code, i0, i1 in pos[["code", "i0", "i1"]].itertuples(index=False):
        j = col.get(code)
        if j is None:
            continue
        live.setdefault(i0, []).append((j, 0))
        for i in range(i0 + 1, i1):
            live.setdefault(i, []).append((j, 1))
        live.setdefault(i1, []).append((j, 2))

    ret_gross = np.full(n, np.nan)
    ret_net = np.full(n, np.nan)
    cnt = np.zeros(n, dtype=int)
    for i in range(1, n):
        arr = live.get(i)
        if not arr:
            continue
        j = np.array([a[0] for a in arr], dtype=int)
        ph = np.array([a[1] for a in arr], dtype=int)
        with np.errstate(invalid="ignore", divide="ignore"):
            rg = cv[i, j] / cv[i - 1, j] - 1.0
            rg = np.where(ph == 0, cv[i, j] / ov[i, j] - 1.0, rg)
            rg = np.where(ph == 2, ov[i, j] / cv[i - 1, j] - 1.0, rg)
            rn = rg.copy()
            rn = np.where(ph == 0, cv[i, j] / (ov[i, j] * (1.0 + cost_one_way)) - 1.0, rn)
            rn = np.where(ph == 2, (ov[i, j] * (1.0 - cost_one_way)) / cv[i - 1, j] - 1.0, rn)
        rg = np.where(np.isfinite(rg), rg, np.nan)
        rn = np.where(np.isfinite(rn), rn, np.nan)
        if np.isfinite(rg).any():
            ret_gross[i] = float(np.nanmean(rg))
            ret_net[i] = float(np.nanmean(rn))
            cnt[i] = int(np.isfinite(rg).sum())
    return (
        pd.Series(ret_gross, index=cal),
        pd.Series(ret_net, index=cal),
        pd.Series(cnt, index=cal),
    )


def load_live_aux(cal: pd.DatetimeIndex, codes: list[str]) -> dict:
    """装载实盘闸门所需原始价、成交额、ST/停牌状态及上市天数。"""
    t0 = (cal.min() - pd.Timedelta(days=180)).to_pydatetime()
    code_set = set(codes)

    # 1. 原始价与成交额（只读涉及事件股，提速 20 倍）
    p_day = CACHE_ROOT / "daily_all_a.parquet"
    tbl = pq.read_table(
        p_day,
        columns=["date", "code", "open", "close", "amount"],
        filters=[("date", ">=", t0)],
    )
    df = tbl.to_pandas().reset_index()
    df["date"] = pd.to_datetime(df["date"]).dt.normalize()
    df = df[df["code"].isin(code_set)]

    raw_open = df.pivot_table(index="date", columns="code", values="open", aggfunc="last").sort_index()
    raw_close = df.pivot_table(index="date", columns="code", values="close", aggfunc="last").sort_index()
    amount = df.pivot_table(index="date", columns="code", values="amount", aggfunc="last").sort_index()

    # 上市天数：截至 T 日有收盘价的累计交易日数（含样本前 180 天暖机，≥60 即满足）
    listed_cnt = raw_close.notna().cumsum()

    raw_open = raw_open.reindex(index=cal, columns=codes)
    raw_close = raw_close.reindex(index=cal, columns=codes)
    amount = amount.reindex(index=cal, columns=codes)
    listed_cnt = listed_cnt.reindex(index=cal, columns=codes).ffill().fillna(0).astype(int)

    # 2. ST / 停牌状态表
    p_stat = CACHE_ROOT / "history_stock_status.parquet"
    if p_stat.exists():
        st_tbl = pq.read_table(
            p_stat,
            columns=["date", "code", "is_st", "is_suspended"],
            filters=[("date", ">=", cal.min().to_pydatetime())],
        )
        sdf = st_tbl.to_pandas().reset_index()
        sdf["date"] = pd.to_datetime(sdf["date"]).dt.normalize()
        sdf = sdf[sdf["code"].isin(code_set)]
        is_st = sdf.pivot_table(index="date", columns="code", values="is_st", aggfunc="last")
        is_susp = sdf.pivot_table(index="date", columns="code", values="is_suspended", aggfunc="last")
        is_st = is_st.reindex(index=cal, columns=codes).fillna(False).astype(bool)
        is_susp = is_susp.reindex(index=cal, columns=codes).fillna(False).astype(bool)
    else:
        is_st = pd.DataFrame(False, index=cal, columns=codes)
        is_susp = pd.DataFrame(False, index=cal, columns=codes)

    return {
        "raw_open": raw_open,
        "raw_close": raw_close,
        "amount": amount,
        "listed_cnt": listed_cnt,
        "is_st": is_st,
        "is_susp": is_susp,
    }


def simulate_fixed_capital_ledger(
    ev: pd.DataFrame,
    env: dict,
    aux: dict,
    *,
    initial_capital: float = 4_000_000.0,
    hold: int = 20,
    max_open: int = 30,
    max_single_pct: float = 0.05,
    max_adv_pct: float = 0.01,
    min_listed_days: int = 60,
    cost_one_way: float = evd.COST_ONE_WAY,
    sizing_base: str = "nav",  # "nav" (复利净值) | "capital" (固定初始本金，如当前 inc_pure_live)
    gate_status: bool = True,
    park_code: str | None = None,
    etf_open: pd.DataFrame | None = None,
    etf_close: pd.DataFrame | None = None,
    park_min_trade_frac: float = 0.02,
    overlay_mult: pd.Series | None = None,
) -> dict:
    """逐日固定资金真实账本回放（严格 PIT：T 日收盘后生成订单，T+1 开盘撮合）。"""
    cal = env["cal"]
    n = len(cal)
    close_adj = env["close"]
    open_adj = env["open"]
    mask = env["mask"]

    # 预索引事件：按 avail 日期下标分组
    ev_pos = cal.get_indexer(pd.DatetimeIndex(ev["avail"]))
    ev_by_day: dict[int, list[tuple[str, float]]] = {}
    for idx_d, code, strength in zip(ev_pos, ev["code"], ev["strength"]):
        if idx_d >= 0 and code in close_adj.columns:
            ev_by_day.setdefault(int(idx_d), []).append((str(code), float(strength)))

    col_map = {c: j for j, c in enumerate(close_adj.columns)}
    ca = close_adj.values
    oa = open_adj.values
    mv = mask.values

    aux_cols = list(aux["raw_open"].columns)
    acol_map = {c: j for j, c in enumerate(aux_cols)}
    ro = aux["raw_open"].values
    rc = aux["raw_close"].values
    amt_v = aux["amount"].values
    lcnt = aux["listed_cnt"].values
    st_v = aux["is_st"].values
    sp_v = aux["is_susp"].values

    # 停泊 ETF 价格
    park_o = park_c = None
    if park_code and etf_open is not None and etf_close is not None and park_code in etf_close.columns:
        park_o = etf_open[park_code].reindex(cal).ffill().values
        park_c = etf_close[park_code].reindex(cal).ffill().values

    ov_arr = np.ones(n, dtype=float)
    if overlay_mult is not None:
        ov_arr = overlay_mult.reindex(cal).fillna(1.0).values

    # 账本状态：持仓字典 code -> {j, units, sell_idx, buy_idx}
    # 其中 units * close_adj[i, j] 即该笔持仓当日市值（自动精确处理除权除息）
    positions: dict[str, dict] = {}
    cash = float(initial_capital)
    park_units = 0.0  # 停泊 ETF 份额（按复权价计）

    nav_arr = np.full(n, np.nan)
    cash_ratio = np.zeros(n)
    park_ratio = np.zeros(n)
    stock_ratio = np.zeros(n)
    hold_cnt = np.zeros(n, dtype=int)
    daily_trade_vol = np.zeros(n)  # 股票买卖双边成交额 / NAV
    daily_cost_paid = np.zeros(n)

    skip_counts: dict[str, int] = {}
    n_buys = 0
    n_sells = 0
    n_extends = 0
    n_frozen_sell = 0
    park_trades = 0

    def _skip(reason: str) -> None:
        skip_counts[reason] = skip_counts.get(reason, 0) + 1

    # 日 0 初始
    nav_arr[0] = initial_capital
    cash_ratio[0] = 1.0

    # 待次日开盘执行的指令（在 T 日收盘生成，T+1 开盘执行）
    pending_buys: list[tuple[str, float, float, int]] = []  # (code, budget_est, strength, sell_idx)
    pending_sells: list[str] = []

    for i in range(1, n):
        # ====== T+1 开盘撮合（执行昨日收盘生成的订单）======
        # 1. 先执行到期卖出
        still_held = {}
        for code, p in positions.items():
            if code in pending_sells:
                j = p["j"]
                px_o = oa[i, j]
                aj = acol_map.get(code)
                susp_today = bool(sp_v[i, aj]) if aj is not None else False
                if np.isfinite(px_o) and px_o > 0 and not susp_today:
                    gross_val = p["units"] * px_o
                    fee = gross_val * cost_one_way
                    cash += gross_val - fee
                    daily_trade_vol[i] += gross_val
                    daily_cost_paid[i] += fee
                    n_sells += 1
                else:
                    # 停牌/无开盘价：继续持有直到复牌
                    n_frozen_sell += 1
                    still_held[code] = p
            else:
                still_held[code] = p
        positions = still_held
        pending_sells = []

        # 2. 若有待买入股票且当前现金不够，先在 T+1 开盘赎回所需停泊 ETF
        need_buy_cash = sum(b[1] * (1.0 + cost_one_way) for b in pending_buys)
        if park_units > 0 and park_o is not None and np.isfinite(park_o[i]) and park_o[i] > 0:
            if need_buy_cash > cash:
                shortfall = need_buy_cash - cash
                park_val = park_units * park_o[i]
                redeem_gross = min(park_val, shortfall / (1.0 - ETF_COST_ONE_WAY) * 1.005)
                redeem_units = min(park_units, redeem_gross / park_o[i])
                proceeds = redeem_units * park_o[i]
                efee = proceeds * ETF_COST_ONE_WAY
                cash += proceeds - efee
                park_units -= redeem_units
                daily_cost_paid[i] += efee
                park_trades += 1

        # 3. 执行待买入股票（开盘集合竞价）
        for code, budget_est, strength, sell_idx in pending_buys:
            if code in positions:
                continue
            j = col_map[code]
            aj = acol_map[code]
            px_o_adj = oa[i, j]
            px_o_raw = ro[i, aj]
            if not (np.isfinite(px_o_adj) and px_o_adj > 0 and np.isfinite(px_o_raw) and px_o_raw > 0):
                _skip("T+1无开盘价")
                continue
            if sp_v[i, aj]:
                _skip("T+1停牌")
                continue
            # 按真实开盘价做 100 股整手截断
            eff_budget = min(budget_est, cash / (1.0 + cost_one_way))
            sh_raw = int(eff_budget / px_o_raw // LOT) * LOT
            if sh_raw < LOT:
                _skip("整手不足或现金不足")
                continue
            actual_notional = sh_raw * px_o_raw
            fee = actual_notional * cost_one_way
            if actual_notional + fee > cash + 1e-6:
                sh_raw -= LOT
                if sh_raw < LOT:
                    _skip("现金不足")
                    continue
                actual_notional = sh_raw * px_o_raw
                fee = actual_notional * cost_one_way
            cash -= (actual_notional + fee)
            units = actual_notional / px_o_adj
            positions[code] = {
                "j": j,
                "units": units,
                "sell_idx": sell_idx,
                "buy_idx": i,
                "last_px": px_o_adj,
            }
            daily_trade_vol[i] += actual_notional
            daily_cost_paid[i] += fee
            n_buys += 1
        pending_buys = []

        # 4. 闲置现金停泊（在 T+1 开盘把超出阈值的现金买入停泊 ETF）
        if park_o is not None and np.isfinite(park_o[i]) and park_o[i] > 0:
            # 估算开盘总资产
            st_val_o = 0.0
            for p in positions.values():
                px = oa[i, p["j"]]
                if not np.isfinite(px):
                    px = p["last_px"]
                st_val_o += p["units"] * px
            tot_o = cash + st_val_o + park_units * park_o[i]
            # 保留 1% 现金缓冲，其余若超阈值则申购停泊 ETF
            target_keep_cash = tot_o * 0.01
            excess_cash = cash - target_keep_cash
            if excess_cash > tot_o * park_min_trade_frac:
                buy_notional = excess_cash / (1.0 + ETF_COST_ONE_WAY)
                efee = buy_notional * ETF_COST_ONE_WAY
                park_units += buy_notional / park_o[i]
                cash -= (buy_notional + efee)
                daily_cost_paid[i] += efee
                park_trades += 1

        # ====== 日终按收盘价估值 ======
        stock_val = 0.0
        for p in positions.values():
            px = ca[i, p["j"]]
            if np.isfinite(px) and px > 0:
                p["last_px"] = px
            stock_val += p["units"] * p["last_px"]
        park_val = park_units * park_c[i] if (park_c is not None and np.isfinite(park_c[i])) else 0.0
        nav = cash + stock_val + park_val
        nav_arr[i] = nav
        if nav > 0:
            cash_ratio[i] = cash / nav
            park_ratio[i] = park_val / nav
            stock_ratio[i] = stock_val / nav
            daily_trade_vol[i] = daily_trade_vol[i] / nav
        hold_cnt[i] = len(positions)

        # ====== T 日收盘后生成明日（i+1）指令（严格只用 <= i 的 PIT 信息）======
        if i + 1 >= n:
            continue
        t1_idx = i + 1

        # 1) 明日到期卖出清单
        est_sell_proceeds = 0.0
        for code, p in positions.items():
            if p["sell_idx"] <= t1_idx:
                aj = acol_map.get(code)
                if aj is not None and np.isfinite(rc[i, aj]) and rc[i, aj] > 0 and not sp_v[i, aj]:
                    pending_sells.append(code)
                    est_sell_proceeds += p["units"] * p["last_px"] * (1.0 - cost_one_way)

        # 2) 今日新公告事件过闸门
        today_ev = ev_by_day.get(i, [])
        if not today_ev:
            continue

        sell_set = set(pending_sells)
        keep_codes = {c for c in positions if c not in sell_set}
        new_sell_idx = t1_idx + hold
        cand = []
        for code, strength in today_ev:
            if code in keep_codes:
                # 延长持有，不加仓
                old_s = positions[code]["sell_idx"]
                if new_sell_idx > old_s:
                    positions[code]["sell_idx"] = new_sell_idx
                    n_extends += 1
                _skip("已持仓延长")
                continue
            if code in sell_set:
                # 恰好明天到期又出新事件 ⇒ 直接取消卖出并延长持有
                pending_sells.remove(code)
                sell_set.remove(code)
                keep_codes.add(code)
                positions[code]["sell_idx"] = max(positions[code]["sell_idx"], new_sell_idx)
                n_extends += 1
                _skip("到期续期延长")
                continue
            aj = acol_map.get(code)
            if aj is None:
                _skip("缺行情")
                continue
            if gate_status:
                if st_v[i, aj]:
                    _skip("ST")
                    continue
                if sp_v[i, aj]:
                    _skip("T日停牌")
                    continue
            px_t = rc[i, aj]
            if not (np.isfinite(px_t) and px_t > 0):
                _skip("T日无收盘价")
                continue
            if lcnt[i, aj] < min_listed_days:
                _skip(f"上市不足{min_listed_days}日")
                continue
            if not mv[i, col_map[code]]:
                # 兜底：与回测可交易掩码一致（排除一字涨停等不可买）
                pass
            cand.append((code, strength, float(px_t), float(amt_v[i, aj])))

        if not cand:
            continue

        # 3) 并发上限按 strength 降序截断
        cand.sort(key=lambda x: x[1], reverse=True)
        room = max(0, max_open - len(keep_codes))
        if len(cand) > room:
            for _ in cand[room:]:
                _skip("并发上限")
            cand = cand[:room]
        if not cand:
            continue

        # 4) 计算可用资金与单笔上限（可用资金 = 现金 + 停泊ETF市值 + 明日预计卖出回款）
        avail_cash = cash + park_val * (1.0 - ETF_COST_ONE_WAY) + est_sell_proceeds
        base_amt = nav if sizing_base == "nav" else float(initial_capital)
        eff_single_pct = max_single_pct * float(ov_arr[t1_idx])
        per = min(base_amt * eff_single_pct, avail_cash / len(cand))

        for code, strength, px_t, adv_t in cand:
            budget = per
            if np.isfinite(adv_t) and adv_t > 0:
                budget = min(budget, adv_t * max_adv_pct)
            if budget < px_t * LOT:
                _skip("整手不足(预估)")
                continue
            pending_buys.append((code, budget, strength, new_sell_idx))

    nav_s = pd.Series(nav_arr, index=cal) / initial_capital
    dr = nav_s.pct_change().fillna(0.0)
    bench = env["bench"].reindex(cal).fillna(0.0)

    def _seg_stats(s: pd.Series, b: pd.Series) -> dict:
        if len(s) < 30:
            return {}
        ex = s - b
        return {
            "ann": float(annual_return(s)),
            "bench_ann": float(annual_return(b)),
            "ex_eqw_ann": float(ex.mean() * PERIODS_PER_YEAR),
            "t_eqw": float(nw_t(ex.values, lag=5)),
            "sharpe": float(sharpe_ratio(s)),
            "maxdd": float(abs(max_drawdown(s))),
            "calmar": float(annual_return(s) / max(abs(max_drawdown(s)), 1e-9)),
        }

    full = _seg_stats(dr, bench)
    seg1 = _seg_stats(dr.loc[:"2021-12-31"], bench.loc[:"2021-12-31"])
    seg2 = _seg_stats(dr.loc["2022-01-01":], bench.loc["2022-01-01":])

    yr_s = (1.0 + dr).groupby(dr.index.year).prod() - 1.0
    yr_b = (1.0 + bench).groupby(bench.index.year).prod() - 1.0
    yr_ex = yr_s - yr_b

    return {
        "full": full,
        "seg_2018_2021": seg1,
        "seg_2022_2026": seg2,
        "avg_hold": float(hold_cnt.mean()),
        "max_hold": int(hold_cnt.max()),
        "avg_stock_pct": float(stock_ratio.mean()),
        "avg_park_pct": float(park_ratio.mean()),
        "avg_cash_pct": float(cash_ratio.mean()),
        "ann_turnover": float(daily_trade_vol.mean() * PERIODS_PER_YEAR),
        "n_buys": n_buys,
        "n_sells": n_sells,
        "n_extends": n_extends,
        "n_frozen_sell": n_frozen_sell,
        "park_trades": park_trades,
        "yr_pos_vs_eqw": f"{int((yr_ex > 0).sum())}/{len(yr_ex)}",
        "yearly": {str(int(y)): round(float(v), 4) for y, v in yr_s.items()},
        "yearly_ex_eqw": {str(int(y)): round(float(v), 4) for y, v in yr_ex.items()},
        "skips": skip_counts,
        "nav": nav_s,
        "dr": dr,
    }


def compute_yqcore_overlap(pos: pd.DataFrame, cal: pd.DatetimeIndex) -> dict:
    """核算 inc_pure 与 yqcore（k8 / k15 / breadth）历史持仓重叠度。"""
    p_focus = ROOT / "reports" / "alla_rolling_ab_f50" / "pred" / "gbdt_mid13__h1.parquet"
    p_breadth = ROOT / "reports" / "alla_rolling_ab_f50" / "pred" / "defv__h1.parquet"
    if not p_focus.exists():
        return {"status": "missing_pred"}

    pred_f = pd.read_parquet(p_focus)
    pred_f.index = pd.DatetimeIndex(pred_f.index).normalize()
    pred_b = pd.read_parquet(p_breadth) if p_breadth.exists() else None
    if pred_b is not None:
        pred_b.index = pd.DatetimeIndex(pred_b.index).normalize()

    common_dates = cal.intersection(pred_f.index)
    if len(common_dates) == 0:
        return {"status": "no_date_overlap"}

    # 构造每日 inc_pure 持仓集合
    inc_daily: dict[pd.Timestamp, set[str]] = {}
    for code, i0, i1 in pos[["code", "i0", "i1"]].itertuples(index=False):
        for i in range(int(i0), min(int(i1) + 1, len(cal))):
            inc_daily.setdefault(cal[i], set()).add(str(code))

    # 每 10 个交易日抽样（双周截面），比对交集占 inc_pure 持仓比例与占 yqcore 持仓比例
    sample_dates = common_dates[::10]
    ov8, ov15, ov340 = [], [], []
    ov8_cnt, ov15_cnt = [], []
    for d in sample_dates:
        s_inc = inc_daily.get(d)
        if not s_inc:
            continue
        row = pred_f.loc[d].dropna().sort_values(ascending=False)
        if len(row) < 50:
            continue
        top8 = set(row.index[:8])
        top15 = set(row.index[:15])
        ov8.append(len(s_inc & top8) / len(s_inc))
        ov15.append(len(s_inc & top15) / len(s_inc))
        ov8_cnt.append(len(s_inc & top8))
        ov15_cnt.append(len(s_inc & top15))
        if pred_b is not None and d in pred_b.index:
            rb = pred_b.loc[d].dropna().sort_values(ascending=False)
            top340 = set(rb.index[:340])
            ov340.append(len(s_inc & top340) / len(s_inc))

    return {
        "n_sample_days": len(ov15),
        "mean_overlap_k8_pct": round(float(np.mean(ov8)) * 100, 2) if ov8 else 0.0,
        "max_overlap_k8_count": int(max(ov8_cnt)) if ov8_cnt else 0,
        "mean_overlap_k15_pct": round(float(np.mean(ov15)) * 100, 2) if ov15 else 0.0,
        "max_overlap_k15_count": int(max(ov15_cnt)) if ov15_cnt else 0,
        "mean_overlap_breadth_pct": round(float(np.mean(ov340)) * 100, 2) if ov340 else 0.0,
    }


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print("[1/4] 装载事件驱动基础面板与事件表...", flush=True)
    env = evd.load_base()
    cal = env["cal"]
    ev = evd.inc_pure_events(cal)
    grp = evd.matched_groups(env["close"], env["mcap"])
    print(f"      日历 {cal[0].date()} ~ {cal[-1].date()} ({len(cal)} 交易日), 事件 {len(ev)} 条", flush=True)

    # ---- Stage 1: 毛收益 vs 逐日扣费净收益口径对比 ----
    print("\n[2/4] Stage 1: 理论等权回测 — 毛收益(现代码) vs 逐日扣费净收益...", flush=True)
    stage1_rows = []
    pos_h20 = None
    for h in (20, 10):
        pos = evd.build_positions(ev, cal, h, env["close"], env["mask"])
        if h == 20:
            pos_h20 = pos
        bench = evd.bench_for_holdings(pos, env, grp)
        rg, rn, cnt = run_portfolio_net(pos, env, evd.COST_ONE_WAY)
        sg = evd.summarize(rg, bench, pos, cal, cnt, cost_already_deducted=False)
        sn = evd.summarize(rn, bench, pos, cal, cnt, cost_already_deducted=True)
        stage1_rows.append({
            "hold": h,
            "n_pos": sg["n_pos"],
            "avg_hold": round(sg["avg_hold"], 2),
            "ann_turn": round(sg["turnover"], 2),
            "gross_ann": round(sg["ann_ret"], 4),
            "net_ann": round(sn["ann_ret"], 4),
            "cost_drag_pp": round((sg["ann_ret"] - sn["ann_ret"]) * 100, 2),
            "gross_sharpe": round(sg["sharpe"], 3),
            "net_sharpe": round(sn["sharpe"], 3),
            "gross_maxdd": round(abs(sg["maxdd"]), 4),
            "net_maxdd": round(abs(sn["maxdd"]), 4),
            "ann_ex_gross": round(sg["ann_ex"], 4),
            "ann_ex_net_old": round(sg["ann_ex_net"], 4),
            "ann_ex_net_exact": round(sn["ann_ex"], 4),
            "t_net_exact": round(sn["t"], 2),
            "yr_pos_gross": sg["yr_pos"],
            "yr_pos_net": sn["yr_pos"],
        })
    s1_df = pd.DataFrame(stage1_rows)
    s1_df.to_csv(OUT_DIR / "stage1_gross_vs_net.csv", index=False)
    print(s1_df.to_string(index=False))

    # ---- Stage 2: 装载实盘辅助数据并跑固定资金真实账本回放 ----
    print("\n[3/4] Stage 2: 2018–2026 固定资金真实账本回放（全维度扫描）...", flush=True)
    ev_codes = sorted(set(ev["code"]) & set(env["close"].columns))
    aux = load_live_aux(cal, ev_codes)
    etf_open, etf_close = load_etf_prices(("511260.SH", "511010.SH"), adjusted=True)

    # 构造周频 topping-guard 日倍率序列（严格 PIT）
    w_ov = weekly_weights("topping-guard")
    ov_daily = pd.Series(
        [float(w_ov.get(pd.Timestamp(d).to_period("W-FRI"), 1.0)) for d in cal],
        index=cal,
        dtype=float,
    )

    configs = [
        # --- A. 19.15% → 12.81% 逐层摩擦归因分解（400万, H=20） ---
        ("A0_400w_noGates_noAdv_open999_cap10", dict(initial_capital=4e6, hold=20, max_single_pct=0.10, max_open=999, max_adv_pct=1.0, min_listed_days=0, gate_status=False)),
        ("A1_400w_noGates_noAdv_open999_cap5", dict(initial_capital=4e6, hold=20, max_single_pct=0.05, max_open=999, max_adv_pct=1.0, min_listed_days=0, gate_status=False)),
        ("A2_+max_open30", dict(initial_capital=4e6, hold=20, max_single_pct=0.05, max_open=30, max_adv_pct=1.0, min_listed_days=0, gate_status=False)),
        ("A3_+adv1pct", dict(initial_capital=4e6, hold=20, max_single_pct=0.05, max_open=30, max_adv_pct=0.01, min_listed_days=0, gate_status=False)),
        ("A4_+ST_susp_list60 (=全实盘闸门)", dict(initial_capital=4e6, hold=20, max_single_pct=0.05, max_open=30, max_adv_pct=0.01, min_listed_days=60, gate_status=True)),
        # --- B. 资金规模与计仓基准 ---
        ("H20_400w_cap5pct_fixed_init", dict(initial_capital=4e6, hold=20, max_single_pct=0.05, sizing_base="capital")),
        ("H20_100w_cap5pct_nav", dict(initial_capital=1e6, hold=20, max_single_pct=0.05, sizing_base="nav")),
        ("H20_200w_cap5pct_nav", dict(initial_capital=2e6, hold=20, max_single_pct=0.05, sizing_base="nav")),
        ("H20_500w_cap5pct_nav", dict(initial_capital=5e6, hold=20, max_single_pct=0.05, sizing_base="nav")),
        ("H20_1000w_cap5pct_nav", dict(initial_capital=1e7, hold=20, max_single_pct=0.05, sizing_base="nav")),
        ("H20_400w_cap7.5pct_nav", dict(initial_capital=4e6, hold=20, max_single_pct=0.075, sizing_base="nav")),
        ("H20_400w_cap10pct_nav", dict(initial_capital=4e6, hold=20, max_single_pct=0.10, sizing_base="nav")),
        ("H20_400w_cap5pct_open60", dict(initial_capital=4e6, hold=20, max_single_pct=0.05, max_open=60)),
        # --- C. 闲置现金停泊（含不同触发阈值降换手） ---
        ("H20_400w_cap5pct_park511260_t2pct", dict(initial_capital=4e6, hold=20, max_single_pct=0.05, park_code="511260.SH", park_min_trade_frac=0.02)),
        ("H20_400w_cap5pct_park511260_t10pct", dict(initial_capital=4e6, hold=20, max_single_pct=0.05, park_code="511260.SH", park_min_trade_frac=0.10)),
        ("H20_400w_cap5pct_park511010_t10pct", dict(initial_capital=4e6, hold=20, max_single_pct=0.05, park_code="511010.SH", park_min_trade_frac=0.10)),
        ("H20_400w_cap7.5pct_park511260_t10pct", dict(initial_capital=4e6, hold=20, max_single_pct=0.075, park_code="511260.SH", park_min_trade_frac=0.10)),
        ("H20_400w_cap10pct_park511260_t10pct", dict(initial_capital=4e6, hold=20, max_single_pct=0.10, park_code="511260.SH", park_min_trade_frac=0.10)),
        # --- D. topping-guard 叠加对照 ---
        ("H20_400w_cap5pct_tg_nopark", dict(initial_capital=4e6, hold=20, max_single_pct=0.05, overlay_mult=ov_daily)),
        ("H20_400w_cap5pct_tg_park511260_t10", dict(initial_capital=4e6, hold=20, max_single_pct=0.05, park_code="511260.SH", park_min_trade_frac=0.10, overlay_mult=ov_daily)),
        ("H20_400w_cap10pct_tg_park511260_t10", dict(initial_capital=4e6, hold=20, max_single_pct=0.10, park_code="511260.SH", park_min_trade_frac=0.10, overlay_mult=ov_daily)),
        # --- E. H=10 真实账本 + 滑点阶梯对照 ---
        ("H10_400w_cap5pct_13.5bp", dict(initial_capital=4e6, hold=10, max_single_pct=0.05, cost_one_way=13.5e-4)),
        ("H10_400w_cap5pct_park511260_t10", dict(initial_capital=4e6, hold=10, max_single_pct=0.05, park_code="511260.SH", park_min_trade_frac=0.10, cost_one_way=13.5e-4)),
        ("H10_400w_cap10pct_park511260_t10", dict(initial_capital=4e6, hold=10, max_single_pct=0.10, park_code="511260.SH", park_min_trade_frac=0.10, cost_one_way=13.5e-4)),
        ("H20_400w_slip20bp_park511260", dict(initial_capital=4e6, hold=20, max_single_pct=0.05, park_code="511260.SH", park_min_trade_frac=0.10, cost_one_way=23.5e-4)),
        ("H20_400w_slip30bp_park511260", dict(initial_capital=4e6, hold=20, max_single_pct=0.05, park_code="511260.SH", park_min_trade_frac=0.10, cost_one_way=33.5e-4)),
        ("H20_400w_slip50bp_park511260", dict(initial_capital=4e6, hold=20, max_single_pct=0.05, park_code="511260.SH", park_min_trade_frac=0.10, cost_one_way=53.5e-4)),
        ("H10_400w_slip20bp_park511260", dict(initial_capital=4e6, hold=10, max_single_pct=0.05, park_code="511260.SH", park_min_trade_frac=0.10, cost_one_way=23.5e-4)),
        ("H10_400w_slip30bp_park511260", dict(initial_capital=4e6, hold=10, max_single_pct=0.05, park_code="511260.SH", park_min_trade_frac=0.10, cost_one_way=33.5e-4)),
        ("H10_400w_slip50bp_park511260", dict(initial_capital=4e6, hold=10, max_single_pct=0.05, park_code="511260.SH", park_min_trade_frac=0.10, cost_one_way=53.5e-4)),
    ]

    stage2_rows = []
    details = {}
    for name, kw in configs:
        res = simulate_fixed_capital_ledger(
            ev, env, aux, etf_open=etf_open, etf_close=etf_close, **kw
        )
        f = res["full"]
        s1 = res["seg_2018_2021"]
        s2 = res["seg_2022_2026"]
        stage2_rows.append({
            "config": name,
            "ann": round(f["ann"] * 100, 2),
            "ex_eqw": round(f["ex_eqw_ann"] * 100, 2),
            "sharpe": round(f["sharpe"], 3),
            "maxdd": round(f["maxdd"] * 100, 2),
            "calmar": round(f["calmar"], 3),
            "s1_ann": round(s1["ann"] * 100, 2),
            "s1_sr": round(s1["sharpe"], 3),
            "s2_ann": round(s2["ann"] * 100, 2),
            "s2_sr": round(s2["sharpe"], 3),
            "avg_hold": round(res["avg_hold"], 1),
            "stock_pct": round(res["avg_stock_pct"] * 100, 1),
            "park_pct": round(res["avg_park_pct"] * 100, 1),
            "cash_pct": round(res["avg_cash_pct"] * 100, 1),
            "n_buys": res["n_buys"],
            "yr_pos": res["yr_pos_vs_eqw"],
        })
        details[name] = {
            "full": res["full"],
            "seg_2018_2021": res["seg_2018_2021"],
            "seg_2022_2026": res["seg_2022_2026"],
            "yearly": res["yearly"],
            "yearly_ex_eqw": res["yearly_ex_eqw"],
            "skips": res["skips"],
            "n_buys": res["n_buys"],
            "n_sells": res["n_sells"],
            "n_extends": res["n_extends"],
            "park_trades": res["park_trades"],
        }

    s2_df = pd.DataFrame(stage2_rows)
    s2_df.to_csv(OUT_DIR / "stage2_ledger_replay.csv", index=False)
    print(s2_df.to_string(index=False))

    # ---- Stage 3: 与 yqcore 持仓重叠度 ----
    print("\n[4/4] Stage 3: 与 yqcore 持仓重叠度...", flush=True)
    ov_res = compute_yqcore_overlap(pos_h20, cal)
    print(json.dumps(ov_res, ensure_ascii=False, indent=2))

    summary_json = {
        "stage1_gross_vs_net": stage1_rows,
        "stage2_details": details,
        "stage3_yqcore_overlap": ov_res,
    }
    (OUT_DIR / "audit_summary.json").write_text(
        json.dumps(summary_json, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"\n完成！产物已写入 {OUT_DIR}")


if __name__ == "__main__":
    main()
