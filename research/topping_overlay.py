"""「过热降仓」overlay 的落地实现（2026-11-26 建，2026-11-29 晋升库层，2026-12-04 升级阶梯降仓）。

规则（R2 阶梯版，参数全部从 ``config/baselines.yaml`` 的 ``overlays.topping-guard`` 读）
--------------------------------------------------------------------------------------
t 期收盘（周频 = 周五收盘，月频 = 月末收盘），计算 ``liquidity / nl_size / momentum / beta``
四个风格过去 12 个月（周频 52 周）复利收益在**自身扩张窗口**（仅用 t 及之前数据，严格 PIT）的分位：
- 任一风格分位 > ``quantile``（默认 0.90）⇒ t+1 期权重乘 ``weight``（默认 0.80）；
- 若配置了阶梯参数 ``extreme_weight``（默认 0.60），且任一风格分位 > ``extreme_quantile``
  （默认 0.95）**或** ≥ ``extreme_min_styles``（默认 2）个风格同时 > ``quantile`` ⇒
  t+1 期权重乘 ``extreme_weight``（0.60）。
- 未配置 ``extreme_weight`` 时退化为二值降仓（1.0 / ``weight``），完全向后兼容。

降仓部分留现金（rf=0），换手与成本由回测引擎按实际调仓计。

边界
----
- 只表达**事前已知**规则；断路器（依赖自身已实现超额）不能用本模块，须事后路径。
- 风格收益来自 ``research.style_returns``（Barra WLS 月/周频，已行业中性）。

用法::

    python -m research.topping_overlay --weights      # 打印月度倍率
    python -m research.topping_overlay --weekly       # 打印周频倍率
"""
from __future__ import annotations

import argparse
import dataclasses
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backtest.calendar import rebalance_days  # noqa: E402
from config import Config, load_baselines  # noqa: E402
from research.style_returns import style_monthly, style_weekly, week_last  # noqa: E402
from strategy.overlay import WeightScaleOverlay  # noqa: E402

DEFAULT_ID = "topping-guard"


def overlay_spec(overlay_id: str = DEFAULT_ID) -> dict:
    """从登记表取 overlay 参数（唯一真源；缺条目直接报错，不落回硬编码缺省）。"""
    reg = load_baselines()
    spec = ((reg.get("overlays") or {}).get(overlay_id))
    if not spec:
        raise KeyError(
            f"config/baselines.yaml 缺 overlays.{overlay_id}（参数不得写在代码里）")
    return spec


def expanding_pct(s: pd.Series, min_periods: int = 24) -> pd.Series:
    """扩张窗口分位（只用 t 及之前的数据，无前视；分母剔除窗口内 NaN）。"""
    def _one(x: np.ndarray) -> float:
        v = x[np.isfinite(x)]
        return float((v <= v[-1]).mean()) if len(v) else float("nan")

    return s.expanding(min_periods=int(min_periods)).apply(_one, raw=True)


def style_percentiles(styles: pd.DataFrame, trigger_styles: tuple[str, ...],
                      lookback: int = 12,
                      min_periods: int = 24) -> pd.DataFrame:
    """各触发风格的 ``lookback`` 期复利收益扩张分位矩阵（严格 PIT）。"""
    cols = {}
    for name in trigger_styles:
        f = styles[name]
        r = (1 + f).rolling(int(lookback)).apply(np.prod, raw=True) - 1
        cols[name] = expanding_pct(r, min_periods)
    return pd.DataFrame(cols, index=styles.index)


def hot_flags(styles: pd.DataFrame, trigger_styles: tuple[str, ...],
              quantile: float, lookback: int = 12,
              min_periods: int = 24) -> pd.Series:
    """任一触发风格的 ``lookback`` 期收益扩张分位 > ``quantile`` ⇒ 过热。"""
    pcts = style_percentiles(styles, trigger_styles, lookback, min_periods)
    return (pcts > float(quantile)).any(axis=1)


def raw_target_weights(styles: pd.DataFrame, spec: dict,
                       lookback: int, min_periods: int) -> pd.Series:
    """按 t 期收盘数据计算**面向 t+1 期**的未移位目标仓位倍率（支持二值与两档阶梯）。"""
    pcts = style_percentiles(styles, tuple(spec["trigger_styles"]),
                             lookback, min_periods)
    q = float(spec["quantile"])
    w_hot = float(spec["weight"])
    n_hot = (pcts > q).sum(axis=1)
    w = pd.Series(1.0, index=pcts.index, dtype=float)
    w[n_hot >= 1] = w_hot
    if spec.get("extreme_weight") is not None:
        eq = float(spec.get("extreme_quantile", 0.95))
        emin = int(spec.get("extreme_min_styles", 2))
        ew = float(spec["extreme_weight"])
        extreme = (pcts.max(axis=1) > eq) | (n_hot >= emin)
        w[extreme] = ew
    return w


def weights_from_styles(styles: pd.DataFrame, spec: dict,
                        lookback: int, min_periods: int) -> pd.Series:
    """由风格收益表计算严格 PIT 倍率序列（t 期过热 ⇒ t+1 期生效）。"""
    raw = raw_target_weights(styles, spec, lookback, min_periods)
    return raw.shift(1).fillna(1.0)


def monthly_weights(overlay_id: str = DEFAULT_ID) -> pd.Series:
    """t 月末过热 ⇒ t+1 月倍率。返回 ``PeriodIndex(freq="M")`` 的倍率序列。"""
    spec = overlay_spec(overlay_id)
    styles = style_monthly()
    styles.index = styles.index.to_period("M")
    return weights_from_styles(
        styles, spec,
        int(spec.get("lookback_months", 12)),
        int(spec.get("min_periods", 24)),
    )


def weekly_weights(overlay_id: str = DEFAULT_ID) -> pd.Series:
    """t 周（周五收盘）过热 ⇒ t+1 周倍率。返回 ``PeriodIndex(freq="W-FRI")``。

    参数从登记表读，月 → 周按 ``×52/12`` 换算（12 月 → 52 周、24 月 → 104 周）。
    """
    spec = overlay_spec(overlay_id)
    styles = style_weekly()
    look_w = int(round(float(spec.get("lookback_months", 12)) * 52 / 12))
    min_w = int(round(float(spec.get("min_periods", 24)) * 52 / 12))
    w = weights_from_styles(styles, spec, look_w, min_w)
    w.index = w.index.to_period("W-FRI")
    return w


def extended_weights(overlay_id: str = DEFAULT_ID) -> tuple[pd.Series, str]:
    """返回 ``(shifted_plus_next, period_freq)``，供实盘与回测共用唯一权重计算。

    - 历史期：``raw.shift(1).fillna(1.0)``（t 期收盘判定 ⇒ t+1 期生效）；
    - 末期后一期：``raw.iloc[-1]``（周五/月末收盘后查下周一/下月初执行，严格无前视）。
    """
    spec = overlay_spec(overlay_id)
    is_weekly = str(spec.get("freq", "M")).upper().startswith("W")
    if is_weekly:
        styles = style_weekly()
        look = int(round(float(spec.get("lookback_months", 12)) * 52 / 12))
        min_p = int(round(float(spec.get("min_periods", 24)) * 52 / 12))
        freq = "W-FRI"
    else:
        styles = style_monthly()
        look = int(spec.get("lookback_months", 12))
        min_p = int(spec.get("min_periods", 24))
        freq = "M"
    raw = raw_target_weights(styles, spec, look, min_p)
    raw.index = raw.index.to_period(freq)
    shifted = raw.shift(1).fillna(1.0)
    if raw.empty:
        return shifted, freq
    next_per = raw.index[-1] + 1
    extended = pd.concat([shifted, pd.Series([float(raw.iloc[-1])], index=[next_per])])
    return extended, freq


def live_weight(as_of: pd.Timestamp | str | None = None,
                overlay_id: str = DEFAULT_ID) -> tuple[float, pd.Period | None]:
    """实盘查询某执行日（或最新一期）对应的 PIT 仓位倍率，返回 ``(weight, period)``。

    处理周五收盘后查询下周一执行的边界：若目标期恰为风格收益表末期的下一期，
    直接取末期收盘算出的未移位目标倍率（严格无前视）。
    """
    extended, freq = extended_weights(overlay_id)
    if extended.empty:
        return 1.0, None
    if as_of is None:
        return float(extended.iloc[-1]), extended.index[-1]
    per = pd.Timestamp(as_of).to_period(freq)
    if per in extended.index:
        return float(extended.loc[per]), per
    past = extended.loc[extended.index <= per]
    if not past.empty:
        return float(past.iloc[-1]), past.index[-1]
    return 1.0, None


def overlay_plan(index: pd.DatetimeIndex, freq: str = "M",
                 overlay_id: str = DEFAULT_ID, execution: str = "open",
                 phase: int = 0) -> tuple[pd.DatetimeIndex, set]:
    """引擎调仓计划：``(signal_days, inner_exec_days)``。

    - ``signal_days``：调仓信号日 T —— 月频选股日（支持 ``phase`` 偏移）∪ 周频倍率变化日（周五）。
    - ``inner_exec_days``：需要**重新选股**的日期（引擎实际调用策略的日子）：
      ``execution="close"`` 时 = 选股日 T，T+1 成交时 = 执行日 E=T+1。
      其余周频调仓日复用上一次选股权重，只换倍率。

    月频 overlay 时 ``signal_days`` 就等于选股日，行为与旧版一致。
    """
    idx = pd.DatetimeIndex(index)
    msig = pd.DatetimeIndex(rebalance_days(idx, freq=freq, phase=phase))
    pos = {d: i for i, d in enumerate(idx)}
    if execution == "close":
        inner = set(msig)
    else:
        inner = {idx[pos[t] + 1] for t in msig if pos[t] + 1 < len(idx)}
    if not str(overlay_spec(overlay_id).get("freq", "M")).upper().startswith("W"):
        return msig, inner

    w = weekly_weights(overlay_id)
    chg = w[w.ne(w.shift(1))].index
    # w 的索引为「生效周」（已做 shift(1)）：
    # - T+1 开盘执行（production 口径）：须在生效周的上一周 (chg - 1) 末交易日发信号，
    #   使次一交易日 E=T+1 恰落于生效周首个交易日（与实盘 paper_run 逐日一致）；
    #   若上一周整周休市（春节/国庆长假），ffill 回退至休市前最后交易日。
    # - 当日收盘执行（close 口径）：直接在生效周首个交易日触发。
    if execution == "close":
        wf = pd.Series(idx, index=idx).groupby(idx.to_period("W-FRI")).first()
        extra = pd.DatetimeIndex(wf.reindex(chg).dropna().to_numpy())
    else:
        wl = week_last(idx).sort_index()
        extra = pd.DatetimeIndex(wl.reindex(chg - 1, method="ffill").dropna().to_numpy())
    extra = extra[(extra >= idx[0]) & (extra <= idx[-1])]
    return pd.DatetimeIndex(sorted(set(msig) | set(extra))), inner


def wrap(strategy, overlay_id: str = DEFAULT_ID, inner_dates=None):
    """把 overlay 套到已构造好的策略上（供 caliber --overlay 调用）。"""
    spec = overlay_spec(overlay_id)
    if str(spec.get("freq", "M")).upper().startswith("W"):
        return WeightScaleOverlay(strategy, weekly_weights(overlay_id),
                                  name=overlay_id, inner_dates=inner_dates)
    return WeightScaleOverlay(strategy, monthly_weights(overlay_id),
                              name=overlay_id)


# ---------------------------------------------------------------------------
# 降仓闲置资金停泊（cash_park：回测与实盘账本共用唯一实现）
# ---------------------------------------------------------------------------
def cash_park_spec(overlay_id: str = DEFAULT_ID) -> dict | None:
    """读取 ``overlays.<id>.cash_park``；未配置或 ``mode=none`` 返回 ``None``。"""
    cp = overlay_spec(overlay_id).get("cash_park")
    if not isinstance(cp, dict):
        return None
    mode = str(cp.get("mode", "") or "").strip().lower()
    if not mode or mode == "none":
        return None
    return cp


def park_etf_meta(overlay_id: str = DEFAULT_ID) -> dict[str, tuple[str, str]]:
    """停泊 ETF 代码 → (中文简称, 类别标签)，供纸面账本导出持仓/成交表使用。"""
    cp = cash_park_spec(overlay_id)
    if not cp:
        return {}
    out: dict[str, tuple[str, str]] = {}
    mode = str(cp.get("mode", "")).lower()
    default_bond = "511260.SH" if mode == "bond_10y" else "511010.SH"
    bond = str(cp.get("bond_code", default_bond))
    gold = str(cp.get("gold_code", "518880.SH"))
    bond_label = "十年国债ETF" if bond == "511260.SH" else "国债ETF"
    out[bond] = (bond_label, "防御停泊")
    if mode in ("def_bond_gold", "fixed_50_50"):
        out[gold] = ("黄金ETF", "防御停泊")
    return out


@lru_cache(maxsize=8)
def _load_park_prices_cached(
    cache_root_str: str,
    codes: tuple[str, ...],
    adjusted: bool,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """离线直读本地 ETF parquet（不触发 SDK 登录），返回 ``(open_df, close_df)``。"""
    root = Path(cache_root_str)
    etf_path = root / "daily_etf.parquet"
    if not etf_path.exists():
        raise FileNotFoundError(f"缺少本地 ETF 缓存: {etf_path}")
    raw = pd.read_parquet(etf_path)
    if isinstance(raw.index, pd.MultiIndex):
        rc = raw["close"].unstack("code").sort_index()
        ro = raw["open"].unstack("code").sort_index()
    else:
        rc = raw.pivot(index="date", columns="code", values="close").sort_index()
        ro = raw.pivot(index="date", columns="code", values="open").sort_index()
    cols = [c for c in codes if c in rc.columns]
    rc = rc[cols].astype(float)
    ro = ro[cols].astype(float)
    rc.index = pd.DatetimeIndex(rc.index).normalize()
    ro.index = pd.DatetimeIndex(ro.index).normalize()
    if not adjusted:
        return ro, rc

    bf_path = root / "backward_factor.parquet"
    if bf_path.exists():
        bf_raw = pd.read_parquet(bf_path)
        bf_raw.index = pd.DatetimeIndex(bf_raw.index).normalize()
        bf_cols = [c for c in cols if c in bf_raw.columns]
        if bf_cols:
            bf = bf_raw[bf_cols].reindex(rc.index).ffill().fillna(1.0)
            for c in bf_cols:
                rc[c] = rc[c] * bf[c]
                ro[c] = ro[c] * bf[c]
    return ro, rc


def load_etf_prices(
    codes: tuple[str, ...] | list[str],
    *,
    adjusted: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """离线读取指定 ETF 的 ``(open_df, close_df)``（无 SDK/网络依赖）。"""
    root = str(Path(str(Config.paths()["cache_root"])).resolve())
    return _load_park_prices_cached(root, tuple(sorted(set(codes))), bool(adjusted))


def load_park_etf_prices(
    overlay_id: str = DEFAULT_ID,
    *,
    adjusted: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """装载停泊 ETF 的 ``(open_df, close_df)``（离线读缓存，无网络依赖）。"""
    cp = cash_park_spec(overlay_id)
    if not cp:
        empty = pd.DataFrame()
        return empty, empty
    codes = (
        str(cp.get("bond_code", "511010.SH")),
        str(cp.get("gold_code", "518880.SH")),
    )
    return load_etf_prices(codes, adjusted=adjusted)


def gold_above_ma_series(etf_close: pd.DataFrame, gold_code: str, ma_window: int) -> pd.Series:
    """黄金趋势旗标（收盘价严格大于 N 日均线），按日序列计算。"""
    if gold_code not in etf_close.columns:
        return pd.Series(False, index=etf_close.index, dtype=bool)
    g = etf_close[gold_code].ffill()
    ma = g.rolling(int(ma_window), min_periods=int(ma_window)).mean()
    return (g > ma).fillna(False)


def park_weights_at(
    signal_date: pd.Timestamp | str,
    overlay_weight: float,
    overlay_id: str = DEFAULT_ID,
    *,
    etf_close: pd.DataFrame | None = None,
) -> dict[str, float]:
    """计算给定信号日 ``signal_date`` 收盘后的停泊 ETF 目标权重（严格 PIT，只用 ``<= signal_date``）。"""
    cp = cash_park_spec(overlay_id)
    if not cp:
        return {}
    idle = max(0.0, 1.0 - float(overlay_weight))
    if idle <= 1e-9:
        return {}
    mode = str(cp.get("mode", "")).lower()
    default_bond = "511260.SH" if mode == "bond_10y" else "511010.SH"
    bond = str(cp.get("bond_code", default_bond))
    if mode in ("bond_5y", "bond_10y"):
        return {bond: idle}
    if mode == "def_bond_gold":
        gold = str(cp.get("gold_code", "518880.SH"))
        ma_win = int(cp.get("gold_ma", 200))
        if etf_close is None:
            _, etf_close = load_park_etf_prices(overlay_id, adjusted=True)
        ts = pd.Timestamp(signal_date).normalize()
        sub = etf_close.loc[etf_close.index <= ts]
        if sub.empty or gold not in sub.columns:
            return {bond: idle}
        flag = gold_above_ma_series(sub, gold, ma_win)
        if bool(flag.iloc[-1]):
            return {bond: idle * 0.5, gold: idle * 0.5}
        return {bond: idle}
    raise ValueError(f"未知 cash_park.mode={mode!r}")


def apply_cash_park(
    res,
    overlay_id: str = DEFAULT_ID,
    *,
    etf_open: pd.DataFrame | None = None,
    etf_close: pd.DataFrame | None = None,
    park_spec_override: dict | None = None,
):
    """把降仓腾出的闲置资金收益（T+1 开盘调仓 + ETF 单边成本）叠加到回测结果。

    与实盘 ``paper_run`` 逐日同源：
    - 股票仓位倍率由 ``weekly_weights`` / ``monthly_weights`` 查表决定（已 shift(1)，无前视）；
    - 黄金趋势旗标默认按与 overlay 相同的周期末（周频 = 上周五收盘、月频 = 上月末收盘）
      判定，次周期首日开盘生效（严格 PIT，且与实盘 ``paper_run`` 的 ``period_ends`` 逐日一致；
      若显式设 ``park_freq: D`` 则按逐日 T-1 判定）；
    - 未配置 ``cash_park`` 或 ``mode=none`` 时原样返回 ``res``。
    """
    if not overlay_id and park_spec_override is None:
        return res
    cp = park_spec_override if park_spec_override is not None else cash_park_spec(overlay_id)
    if not cp or str(cp.get("mode", "")).strip().lower() in ("", "none"):
        return res
    dr = res.daily_returns
    if dr is None or len(dr) == 0:
        return res

    idx = pd.DatetimeIndex(dr.index)
    spec = overlay_spec(overlay_id) if overlay_id else {"freq": "W"}
    is_weekly = str(spec.get("freq", "M")).upper().startswith("W")
    w_ov = weekly_weights(overlay_id) if is_weekly else monthly_weights(overlay_id)
    per_freq = "W-FRI" if is_weekly else "M"
    w_stock = pd.Series(
        [float(w_ov.get(pd.Timestamp(d).to_period(per_freq), 1.0)) for d in idx],
        index=idx,
        dtype=float,
    )
    idle = (1.0 - w_stock).clip(lower=0.0)
    if float(idle.max()) <= 1e-12:
        return res

    if etf_open is None or etf_close is None:
        codes = tuple(sorted({
            str(cp.get("bond_code", "511010.SH")),
            str(cp.get("gold_code", "518880.SH")),
        }))
        root = str(Path(str(Config.paths()["cache_root"])).resolve())
        etf_open, etf_close = _load_park_prices_cached(root, codes, True)

    mode = str(cp.get("mode", "")).lower()
    default_bond = "511260.SH" if mode == "bond_10y" else "511010.SH"
    bond = str(cp.get("bond_code", default_bond))
    gold = str(cp.get("gold_code", "518880.SH"))
    cost_ow = float(cp.get("etf_cost_bp", 5.0)) / 1e4
    park_freq = str(cp.get("park_freq", "W" if is_weekly else "M")).upper()

    # 目标停泊权重表（date × code），信号严格用 T-1 / 上周期末判定
    w_park = pd.DataFrame(0.0, index=idx, columns=[bond, gold], dtype=float)
    if mode in ("bond_5y", "bond_10y"):
        w_park[bond] = idle
    elif mode == "fixed_50_50":
        w_park[bond] = idle * 0.5
        w_park[gold] = idle * 0.5
    elif mode == "def_bond_gold":
        ma_win = int(cp.get("gold_ma", 200))
        above_daily = gold_above_ma_series(etf_close, gold, ma_win)
        if park_freq == "D":
            above = above_daily.shift(1).reindex(idx, method="ffill").fillna(False).astype(bool)
        else:
            pf = "W-FRI" if park_freq.startswith("W") else "M"
            # 上周期末收盘判定 → 本周期生效（严格与 paper_run 的 period_ends 同口径）
            per_flag = above_daily.groupby(above_daily.index.to_period(pf)).last().shift(1).fillna(False)
            above = pd.Series(
                [bool(per_flag.get(pd.Timestamp(d).to_period(pf), False)) for d in idx],
                index=idx,
                dtype=bool,
            )
        w_park[bond] = np.where(above, idle * 0.5, idle)
        w_park[gold] = np.where(above, idle * 0.5, 0.0)
    else:
        raise ValueError(f"未知 cash_park.mode={mode!r}")

    park_ret = pd.Series(0.0, index=idx, dtype=float)
    extra_cost_frac = pd.Series(0.0, index=idx, dtype=float)
    for code in (bond, gold):
        wc = w_park[code]
        if float(wc.abs().max()) <= 1e-12 or code not in etf_close.columns:
            continue
        c_full = etf_close[code].ffill()
        o_full = etf_open[code].ffill() if code in etf_open.columns else c_full
        ov_full = (o_full / c_full.shift(1) - 1.0).fillna(0.0)
        intra_full = (c_full / o_full - 1.0).fillna(0.0)
        ov = ov_full.reindex(idx).fillna(0.0)
        intra = intra_full.reindex(idx).fillna(0.0)

        w_prev = wc.shift(1).fillna(0.0)
        dw = (wc - w_prev).abs()
        park_ret = park_ret + w_prev * ov + wc * intra - cost_ow * dw
        extra_cost_frac = extra_cost_frac + cost_ow * dw

    new_dr = dr + park_ret
    init_cap = (
        float(res.equity_curve.iloc[0] / (1.0 + float(dr.iloc[0])))
        if (res.equity_curve is not None and len(res.equity_curve) and (1.0 + float(dr.iloc[0])) != 0)
        else 1.0
    )
    new_eq = (1.0 + new_dr).cumprod() * init_cap
    new_cost = res.cost_series.copy() if res.cost_series is not None else pd.Series(0.0, index=idx, dtype=float)
    if len(new_cost):
        eq_prev = new_eq.shift(1).fillna(init_cap)
        new_cost = new_cost.reindex(idx).fillna(0.0) + extra_cost_frac * eq_prev
    return dataclasses.replace(
        res,
        daily_returns=new_dr,
        equity_curve=new_eq,
        cost_series=new_cost,
    )


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--overlay", default=DEFAULT_ID)
    ap.add_argument("--weights", action="store_true", help="打印月度倍率")
    ap.add_argument("--weekly", action="store_true", help="用周频决策（周五收盘）")
    a = ap.parse_args(argv)
    spec = overlay_spec(a.overlay)
    tier_str = (
        f"  extreme(q>{spec.get('extreme_quantile', 0.95)} or ≥{spec.get('extreme_min_styles', 2)}样式)→w={spec['extreme_weight']}"
        if spec.get("extreme_weight") is not None else ""
    )
    print(f"{a.overlay}: 触发 {spec['trigger_styles']}  "
          f"q={spec['quantile']}  w={spec['weight']}{tier_str}")
    w = weekly_weights(a.overlay) if a.weekly else monthly_weights(a.overlay)
    freq = "周" if a.weekly else "月"
    cut = w[w < 1.0]
    print(f"降仓 {len(cut)} / {len(w)} {freq}；平均倍率 {w.mean():.4f}")
    if a.weights:
        print(cut.to_string())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
