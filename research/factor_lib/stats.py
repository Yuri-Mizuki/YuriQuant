"""因子库 IC / 窗口绩效 / 截面标准化统计工具（自 research/factor_library.py 拆分）。"""
from __future__ import annotations

import logging
import warnings

import numpy as np
import pandas as pd

from backtest.metrics import PERIODS_PER_YEAR, calc_all_metrics, sharpe_ratio
from research.factor_analysis import calc_ic_decay, calc_ic_series, calc_ir, factor_autocorr
from research.factor_lib.schema import CANONICAL_CONFIGS, IC_HORIZONS
from stats.ic import MIN_IC_SAMPLES

log = logging.getLogger("factor_library")


def finite(v) -> bool:
    """数值有限即为真；NaN/None/空串/all-NA 一律 False（registry 里三者都有）。"""
    try:
        return bool(np.isfinite(float(v)))
    except (TypeError, ValueError):
        return False


def fmt_num(v) -> float:
    """:func:`_finite` 的取值版：非有限值一律折成 ``nan``（便于统一比较）。"""
    return float(v) if finite(v) else float("nan")


def evidence_brief(rec) -> str:
    """一行证据摘要，写进 registry 的 ``note``（达标因子用）。

    目的：让 ``active`` / ``oos_verified`` 行在表里就能自证，不用回翻报告。
    """
    def g(k, fmt, scale=1.0):
        try:
            v = float(rec.get(k))
        except (TypeError, ValueError):
            return "-"
        return "-" if not np.isfinite(v) else format(v * scale, fmt)
    return (f"夏普 {g('sharpe', '.2f')}；后段 {g('sharpe_fwd', '.2f')}；"
            f"近250日 {g('sharpe_recent', '.2f')}；"
            f"IC后段 {g('ic_fwd', '+.1f', 100)}%")

def window_stats(dret: pd.Series, ic: pd.Series, *, split_frac: float = 0.7,
                  recent_days: int = 250, min_days: int = 60) -> dict:
    """把一条日收益序列 + 逐日 IC 切成"前段 / 后段 / 近 250 日"三段统计。

    分段的用途是**时间稳健性**（不是严格 OOS）：因子在全样本上被挑出来，
    所以后段表现带有选择偏差；但"前段挣钱、后段反向"仍能筛掉一批靠单段行情
    撑起来的因子，而且不需要重跑回测——eval 序列本来就是逐日的。

    Args:
        dret: 净多空日收益（``eval`` 的 ``dret_ls_M``）。
        ic: 逐日 IC（同文件 ``ic``），NaN 表示当日无有效截面。
        split_frac: 前段占比（默认 0.7，即后段为最近 30%）。
        recent_days: "近期"窗口交易日数。
        min_days: 少于这么多样本不算（返回 NaN，宁可判"证据不足"也不给噪声数字）。

    Returns:
        ``{"sharpe_back", "sharpe_fwd", "sharpe_recent", "ic_back", "ic_fwd"}``。
        夏普与库内 ``sharpe_ls_M`` **同口径**（:func:`backtest.metrics.sharpe_ratio`
        的几何年化），否则分段数字与 registry 的全样本数字不可比。
    """
    out = {"sharpe_back": np.nan, "sharpe_fwd": np.nan, "sharpe_recent": np.nan,
           "ic_back": np.nan, "ic_fwd": np.nan}
    r = pd.Series(dret).dropna()
    if len(r) < min_days:
        return out
    k = int(len(r) * split_frac)
    for key, seg in (("sharpe_back", r.iloc[:k]), ("sharpe_fwd", r.iloc[k:]),
                     ("sharpe_recent", r.iloc[-int(recent_days):])):
        if len(seg) >= min_days and seg.std(ddof=1) > 0:
            out[key] = float(sharpe_ratio(seg))
    i = pd.Series(ic).dropna()
    if len(i) >= min_days:
        ki = int(len(i) * split_frac)
        out["ic_back"] = float(i.iloc[:ki].mean())
        out["ic_fwd"] = float(i.iloc[ki:].mean())
    return out

def row_rank_zscore(a: np.ndarray) -> np.ndarray:
    """(R, C) 原始值 → 逐行截面 rank 后 z-score，NaN 记 0。

    冗余审计、入库门禁、口径探针共用这一份变换：只有三边口径完全一致，
    「入库时查到的相关」才等于「审计时入表的那个数」，探针的层间对拍才有意义。

    NaN 记 0 而不是剔除，是因为后面要走矩阵乘法；0 在 z-score 尺度上等于
    "当日该股票处于中位"，对缺失的假设与截面均值填补一致。
    """
    from scipy.stats import rankdata

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        r = rankdata(a, axis=1, nan_policy="omit")
        mu = np.nanmean(r, axis=1, keepdims=True)
        sd = np.nanstd(r, axis=1, keepdims=True)
        z = (r - mu) / sd
    z[~np.isfinite(z)] = 0.0
    return z.astype(np.float32)


def returns_panels_equal(a: pd.DataFrame | None, b: pd.DataFrame | None, *,
                         n_days: int = 120, n_codes: int = 2000,
                         rtol: float = 1e-6, atol: float = 1e-9,
                         min_cover: float = 0.99) -> bool:
    """两张收益面板是否**逐值一致**（抽样格子、NaN 感知）。

    只要求「调用方覆盖到的格子」全部一致：调用方可能只取子池/子区间
    （hs300、2022 起），这与库口径同源，不该因此判成 ``caller_supplied``。
    抽样（约 120 日 × 2000 股）是为了让「每个因子都核一次」的成本落在毫秒级。
    """
    if a is None or b is None or a.empty or b.empty:
        return False
    idx = a.index.intersection(b.index)
    cols = a.columns.intersection(b.columns)
    if len(idx) < 10 or len(cols) < 10:
        return False
    idx = idx[::max(1, len(idx) // n_days)]
    cols = cols[::max(1, len(cols) // n_codes)]
    try:
        x = a.reindex(index=idx, columns=cols).to_numpy(dtype=np.float64)
        y = b.reindex(index=idx, columns=cols).to_numpy(dtype=np.float64)
    except (TypeError, ValueError):
        return False
    fx, fy = np.isfinite(x), np.isfinite(y)
    nx = int(fx.sum())
    if nx == 0:
        return False
    both = fx & fy
    if int(both.sum()) < min_cover * nx:
        return False
    return bool(np.allclose(x[both], y[both], rtol=rtol, atol=atol))


def forward_returns(returns_panel: pd.DataFrame, horizon: int) -> pd.DataFrame:
    """h 日远期收益：由**同一张** 1 日远期收益面板累乘得到。

    这样多周期 IC 与 1 日 IC 严格同源（同一收益面板、同一 NaN 模式），
    不会出现「h20 列来自复权收盘、ic_mean 列来自未复权收盘」的双真源。
    窗口内任一缺失即整段 NaN，与 ``close.pct_change(h)`` 的行为一致。
    """
    if horizon <= 1:
        return returns_panel
    g = np.log1p(returns_panel.replace([np.inf, -np.inf], np.nan))
    return np.expm1(g.rolling(horizon, min_periods=horizon).sum().shift(-(horizon - 1)))


def registry_ic_stats(ic: pd.Series) -> dict:
    """IC 序列 → registry 的检验统计列（均值/IR/显著性/胜率）。

    从 ``_panel_ic_stats`` 抽出，供两处复用：ingest（算完就写）与
    evaluate（回填老因子时只有 eval 文件里的 ic 列，不必重算面板）。

    ⚠️ 与 :func:`stats.ic.ic_stats`（口径摘要）**不是同一个东西**：本函数产出
    registry 的 8 个列（含 ``p_value_nw`` / ``significant``），命名保持隔离。
    """
    from stats.ic import ic_stats
    from stats.significance import mean_inference

    ok = ic.notna()
    ic_mean = float(ic.mean()) if ok.any() else float("nan")
    ic_std = float(ic.std()) if ok.any() else float("nan")
    ic_valid = ic.dropna()
    n = len(ic_valid)
    _inf = mean_inference(ic_valid) if n >= 2 else {
        "t_stat": 0.0, "p_value": float("nan"),
        "t_stat_nw": 0.0, "p_value_nw": float("nan"),
    }
    return {
        "ic_mean": ic_mean,
        "ic_std": ic_std,
        "ic_ir": calc_ir(ic) if n >= 2 else 0.0,
        "t_stat": _inf["t_stat"],
        "t_stat_nw": _inf["t_stat_nw"],
        "p_value_nw": _inf["p_value_nw"],
        "ic_win_rate": float(ic_stats(ic)["win"]) if n else float("nan"),
        # |t_nw| > 2：ingest/evaluate 一次只处理一个因子，调用内不存在
        # 可言的"检验族"；整库校正走 significance_table(correction="fdr")。
        "significant": bool(abs(_inf["t_stat_nw"]) > 2.0),
    }


def panel_ic_stats(panel: pd.DataFrame, returns_panel: pd.DataFrame, *,
                    ic_method: str = "spearman",
                    horizons: tuple[int, ...] | None = (1, 5, 10, 20),
                    evidence: bool = True) -> dict:
    """一次算齐登记所需的全部统计量（IC 序列 + 显著性 + 多周期 IC）。

    从 ``register`` 抽出（2026-11-02），供 :meth:`FactorLibrary.ingest` 调用；
    返回 dict 中 ``_ic`` 为 IC 序列本身（落 eval 文件用），其余为 registry 列。

    耗时分布（all_a，2487 日 × 5822 只，2026-11-02 实测）：
    IC 3.1 s、autocorr 3.2 s、ic_decay 30.4 s、monotonicity 13.2 s、
    pfs 47.4 s。后三者是**报告列**（不参与入库门槛），``evidence=False``
    时不计算、置 NaN——批量入库靠这个开关把 109 s 压到 7 s。
    """
    ic = calc_ic_series(panel, returns_panel, method=ic_method,
                        min_samples=MIN_IC_SAMPLES)
    summary = registry_ic_stats(ic)
    ic_mean = summary["ic_mean"]

    if evidence:
        try:
            with np.errstate(all="ignore"):
                _decay = calc_ic_decay(panel, returns_panel, max_lag=10)
            ic_decay5 = float(_decay.get(5, float("nan")))
        except Exception:  # noqa: BLE001
            ic_decay5 = float("nan")
    else:
        ic_decay5 = float("nan")
    try:
        autocorr = factor_autocorr(panel)
    except Exception:  # noqa: BLE001
        autocorr = float("nan")

    # 结构化证据（2026-09-22 evals 改造包）：只做报告列、**不参与入库门槛**
    # （门槛仍是 |t_nw|>2 + FDR）。三列合计约 91 s，evidence=False 时跳过。
    monotonicity = float("nan")
    pfs = float("nan")
    if evidence:
        try:
            from stats.ic import monotonicity_ratio
            monotonicity = monotonicity_ratio(panel, returns_panel, n_quantiles=5)
        except Exception:  # noqa: BLE001
            pass
        try:
            from stats.ic import perturbation_fidelity
            pfs = perturbation_fidelity(panel)
        except Exception:  # noqa: BLE001
            pass

    h_stats = {}
    for h in (horizons or ()):
        if h == 1:
            h_stats["ic_mean_h1"] = ic_mean
            continue
        try:
            h_ic = calc_ic_series(panel, forward_returns(returns_panel, h),
                                  min_samples=MIN_IC_SAMPLES,
                                  method=ic_method)
            h_stats[f"ic_mean_h{h}"] = float(h_ic.mean()) if h_ic.notna().any() else float("nan")
        except Exception:  # noqa: BLE001
            h_stats[f"ic_mean_h{h}"] = float("nan")

    return {
        "_ic": ic,
        **summary,
        "ic_decay5": ic_decay5,
        "autocorr": autocorr,
        "monotonicity": monotonicity,
        "pfs": pfs,
        **h_stats,
    }
