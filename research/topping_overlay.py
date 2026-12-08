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
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backtest.calendar import rebalance_days  # noqa: E402
from config import load_baselines  # noqa: E402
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
