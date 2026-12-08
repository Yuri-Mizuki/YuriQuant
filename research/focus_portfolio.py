"""旗舰信号与集中组合层变换（``p2_online`` 唯一真源，离线回测与实盘共用）。

收敛三件事到一处，避免离线评估（``evaluation.caliber`` / ``yqcore_report``）与实盘执行
（``scripts/live/paper_run.py``）各自写一套：
1. ``p2_g80r20``：8 维联合岭回归 ``meta_ridge_3e-3``（季度滚动 500d、``embargo=22``，
   对齐真实可交易收益 ``open_{T+1} → open_{T+21}``，权重落盘 ``meta_ridge_weights.json``
   保证训推逐位一致；历史不足 60 日的冷启动季回退固定秩平均 ``0.80·GBDT + 0.20·Ridge``）；
2. ``d3 + s30``（默认 ``size_tilt=0.0`` 关闭微盘旋钮，纯选股 alpha）：
   - **E4a 壳股地板**：剔除截面市值后 3%（``mcap_pct >= 0.03``，无上限）；
   - **E3 基本面底线**：剔除干净 B 族慢信号后 30%（``slow_pct >= 0.30``，
     ``panels_neu_fundind`` 口径，排除 ``factor_pool.pool_exclusions()``）；
3. ``p2_defv``：广度档旗舰信号 ``0.50 · rank(p2_g80r20) + 0.50 · rank(clean_slow_neu)``。

用法::

    python -m research.focus_portfolio --pred-dir reports/alla_rolling_p2_online
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from data.atomic_io import write_json_atomic, write_parquet_atomic
from research import alla_common as AC
from research import factor_pool as fp
from stats.rank_average import weighted_rank_average

ROOT = Path(__file__).resolve().parents[1]

DEFAULT_PRED_DIR = ROOT / "reports" / "alla_rolling_p2_online"
P2_HORIZONS: tuple[int, ...] = (1, 5, 10, 20)
P2_HORIZON_WEIGHTS: tuple[float, ...] = (2.0, 1.0, 1.0, 2.0)
P2_MODEL_WEIGHTS: dict[str, float] = {"gbdt": 0.80, "ridge": 0.20}
P2_META_KEYS: tuple[tuple[str, int], ...] = tuple(
    (m, h) for m in ("gbdt", "ridge") for h in P2_HORIZONS
)
P2_META_RIDGE_LAM: float = 3e-3
P2_META_WINDOW: int = 500
P2_META_EMBARGO: int = 22
P2_META_MIN_DAYS: int = 60
P2_META_WEIGHTS_FILE: str = "meta_ridge_weights.json"

# 集中档二阶段精排（2026-12-08 采纳：Top-150 池内 8 维 Ridge 重加权 + 50/50 融合，见 reports/two_stage_rerank_probe/）
P2_RERANK_TOP_N: int = 150
P2_RERANK_LAM: float = 0.05
P2_RERANK_BLEND_S1: float = 0.50
P2_RERANK_WEIGHTS_FILE: str = "focus_rerank_weights.json"

DEFAULT_DROP_MCAP_PCT: float = 0.03
DEFAULT_DROP_SLOW_PCT: float = 0.30
DEFAULT_SIZE_TILT: float = 0.0


def quarter_key(ts) -> str:
    """日历季度键（如 ``2026Q4``），供 8 维 meta-ridge 权重按季索引。"""
    t = pd.Timestamp(ts)
    return f"{t.year}Q{(t.month - 1) // 3 + 1}"


def _pred_dir_of(pred_dir: Path | str) -> Path:
    p = Path(pred_dir)
    return p / "pred" if (p / "pred").is_dir() else p


def load_meta_ridge_weights(pred_dir: Path | str = DEFAULT_PRED_DIR) -> dict[str, list[float]]:
    """读取落盘的季度 8 维 meta-ridge 权重表；文件缺失返回空字典。"""
    fp_w = _pred_dir_of(pred_dir) / P2_META_WEIGHTS_FILE
    if not fp_w.exists():
        return {}
    data = json.loads(fp_w.read_text(encoding="utf-8"))
    raw = data.get("weights", data) if isinstance(data, dict) else {}
    return {str(k): [float(x) for x in v] for k, v in raw.items()}


def fit_meta_ridge_weights(
    pred_dir: Path | str = DEFAULT_PRED_DIR,
    *,
    open_adj: pd.DataFrame | None = None,
    lam: float = P2_META_RIDGE_LAM,
    window: int = P2_META_WINDOW,
    embargo: int = P2_META_EMBARGO,
    min_days: int = P2_META_MIN_DAYS,
    save: bool = True,
) -> dict[str, list[float]]:
    """严格 PIT 按季拟合 8 维联合岭回归权重（目标 ``open_{T+1} → open_{T+21}``）。

    每季度仅用 ``[季初 - embargo - window : 季初 - embargo]`` 的历史预测与已实现
    20 日开盘收益做横截面秩标准化回归，解 ``(X'X + λI) w = X'y`` 并 L1 归一化；
    历史有效日不足 ``min_days`` 的冷启动季不写入（推理时回退静态秩平均）。
    """
    pdir = _pred_dir_of(pred_dir)
    raw_p: dict[tuple[str, int], pd.DataFrame] = {}
    for m, h in P2_META_KEYS:
        fp_h = pdir / f"{m}__h{h}.parquet"
        if not fp_h.exists():
            raise FileNotFoundError(f"缺失预测面板：{fp_h}")
        df = pd.read_parquet(fp_h)
        df.index = pd.DatetimeIndex(df.index).normalize()
        raw_p[(m, h)] = df

    idx_all = raw_p[P2_META_KEYS[0]].index
    cols_all = raw_p[P2_META_KEYS[0]].columns
    if len(idx_all) < min_days + embargo:
        return {}

    if open_adj is None:
        fp_open = AC.BASE_DIR / "open_adj.parquet"
        if not fp_open.exists():
            return {}
        open_adj = pd.read_parquet(fp_open)
    open_adj = open_adj.copy()
    open_adj.index = pd.DatetimeIndex(open_adj.index).normalize()
    open_al = open_adj.reindex(index=idx_all, columns=cols_all)
    if open_al.notna().sum().sum() == 0:
        return {}

    y_open20 = (open_al.shift(-21) / open_al.shift(-1) - 1.0).rank(axis=1, pct=True) - 0.5
    rk = {k: df.reindex(index=idx_all, columns=cols_all).rank(axis=1, pct=True) for k, df in raw_p.items()}
    valid_all = None
    for v in rk.values():
        valid_all = v.notna() if valid_all is None else (valid_all & v.notna())
    valid_np = valid_all.to_numpy()
    x_arrs = [(rk[k].to_numpy(dtype=np.float64) - 0.5) for k in P2_META_KEYS]
    y_np = y_open20.to_numpy(dtype=np.float64)
    n_days, n_dim = len(idx_all), len(P2_META_KEYS)

    xtx = np.zeros((n_days, n_dim, n_dim), dtype=np.float64)
    xty = np.zeros((n_days, n_dim), dtype=np.float64)
    has_day = np.zeros(n_days, dtype=bool)
    for t in range(n_days):
        mo = valid_np[t] & np.isfinite(y_np[t])
        cnt = int(mo.sum())
        if cnt >= 200:
            xm = np.column_stack([a[t, mo] for a in x_arrs])
            xtx[t] = (xm.T @ xm) / cnt
            xty[t] = (xm.T @ y_np[t, mo]) / cnt
            has_day[t] = True

    weights: dict[str, list[float]] = {}
    seen_q: set[str] = set()
    eye = float(lam) * np.eye(n_dim, dtype=np.float64)
    for t in range(n_days):
        qk = quarter_key(idx_all[t])
        if qk in seen_q:
            continue
        seen_q.add(qk)
        end = t - int(embargo)
        start = max(0, end - int(window))
        if end <= start:
            continue
        ok = has_day[start:end]
        if int(ok.sum()) < int(min_days):
            continue
        a_mat = xtx[start:end][ok].mean(axis=0)
        b_vec = xty[start:end][ok].mean(axis=0)
        w = np.linalg.solve(a_mat + eye, b_vec)
        l1 = float(np.sum(np.abs(w)))
        if l1 > 1e-12:
            w = w / l1
            weights[qk] = [round(float(x), 8) for x in w]

    if save and weights:
        payload = {
            "method": "meta_ridge_open",
            "lam": float(lam),
            "window": int(window),
            "embargo": int(embargo),
            "min_days": int(min_days),
            "keys": [f"{m}__h{h}" for m, h in P2_META_KEYS],
            "weights": weights,
        }
        write_json_atomic(payload, pdir / P2_META_WEIGHTS_FILE)
    return weights


def _build_static_p2_panel(raw_p: dict[tuple[str, int], pd.DataFrame]) -> pd.DataFrame:
    model_panels: list[pd.DataFrame] = []
    model_wts: list[float] = []
    for mdl, mw in P2_MODEL_WEIGHTS.items():
        hs = [raw_p[(mdl, h)] for h in P2_HORIZONS]
        model_panels.append(weighted_rank_average(hs, list(P2_HORIZON_WEIGHTS)))
        model_wts.append(float(mw))
    return weighted_rank_average(model_panels, model_wts)


def build_p2_g80r20_panel(
    pred_dir: Path | str = DEFAULT_PRED_DIR,
    *,
    use_meta_ridge: bool = True,
    open_adj: pd.DataFrame | None = None,
    save_weights: bool = True,
) -> pd.DataFrame:
    """构造基础异构复合面板（默认 8 维 ``meta_ridge_3e-3``；冷启动季回退静态秩平均）。"""
    pdir = _pred_dir_of(pred_dir)
    raw_p: dict[tuple[str, int], pd.DataFrame] = {}
    for m, h in P2_META_KEYS:
        fp_h = pdir / f"{m}__h{h}.parquet"
        if not fp_h.exists():
            raise FileNotFoundError(f"缺失预测面板：{fp_h}")
        df = pd.read_parquet(fp_h)
        df.index = pd.DatetimeIndex(df.index).normalize()
        raw_p[(m, h)] = df

    static_out = _build_static_p2_panel(raw_p)
    if not use_meta_ridge:
        return static_out

    weights = fit_meta_ridge_weights(pdir, open_adj=open_adj, save=save_weights)
    if not weights:
        return static_out

    idx_all, cols_all = static_out.index, static_out.columns
    rk = {k: df.reindex(index=idx_all, columns=cols_all).rank(axis=1, pct=True) for k, df in raw_p.items()}
    valid_all = None
    for v in rk.values():
        valid_all = v.notna() if valid_all is None else (valid_all & v.notna())
    valid_np = valid_all.to_numpy()
    x_arrs = [(rk[k].to_numpy(dtype=np.float64) - 0.5) for k in P2_META_KEYS]

    out = static_out.to_numpy(dtype=np.float32, copy=True)
    for t in range(len(idx_all)):
        qk = quarter_key(idx_all[t])
        w = weights.get(qk)
        if w is None:
            continue
        m = valid_np[t]
        row = np.full(len(cols_all), np.nan, dtype=np.float32)
        if m.any():
            s = np.zeros(int(m.sum()), dtype=np.float64)
            for j, wj in enumerate(w):
                if wj != 0.0:
                    s += float(wj) * x_arrs[j][t, m]
            row[m] = s.astype(np.float32)
        out[t] = row
    return pd.DataFrame(out, index=idx_all, columns=cols_all, dtype=np.float32)


def apply_focus_gates_and_tilt_day(
    scores: pd.Series,
    *,
    mcap: pd.Series | None = None,
    slow_score: pd.Series | None = None,
    drop_mcap_pct: float = DEFAULT_DROP_MCAP_PCT,
    drop_slow_pct: float = DEFAULT_DROP_SLOW_PCT,
    size_tilt: float = DEFAULT_SIZE_TILT,
) -> pd.Series:
    """单日截面施加 ``d3 + s30`` 门控与可选市值旋钮（默认 ``size_tilt=0`` 纯 alpha）。

    - 未提供 ``mcap`` 时跳过壳股地板与市值旋钮（降级透传原始分数）；
    - 未提供 ``slow_score`` 时跳过基本面底线；
    - 仅剔除 ``slow_pct < drop_slow_pct`` 的明确尾部差股，缺失慢分的新股不误杀。
    """
    s = scores.astype(float).copy()
    keep = s.notna()

    mcap_aligned = None
    if mcap is not None and not mcap.empty:
        mcap_aligned = mcap.reindex(s.index).astype(float)
        mcap_aligned = mcap_aligned.where(mcap_aligned > 0)
        if drop_mcap_pct > 0:
            mp = mcap_aligned.rank(pct=True)
            keep &= mp.isna() | (mp >= float(drop_mcap_pct))

    if slow_score is not None and not slow_score.empty and drop_slow_pct > 0:
        sp = slow_score.reindex(s.index).astype(float).rank(pct=True)
        keep &= sp.isna() | (sp >= float(drop_slow_pct))

    gated = s.where(keep)
    alpha = float(size_tilt)
    if alpha <= 0.0 or mcap_aligned is None or not mcap_aligned.notna().any():
        return gated
    sig_r = gated.rank(pct=True)
    neg_cap_r = (-mcap_aligned.where(keep)).rank(pct=True)
    # 缺市值但通过门控的票退回纯信号秩，避免平白 NaN 掉
    out = (1.0 - alpha) * sig_r + alpha * neg_cap_r.fillna(sig_r)
    return out.where(keep)


def apply_focus_gates_and_tilt(
    signal: pd.DataFrame,
    *,
    mcap: pd.DataFrame | None = None,
    slow_score: pd.DataFrame | None = None,
    drop_mcap_pct: float = DEFAULT_DROP_MCAP_PCT,
    drop_slow_pct: float = DEFAULT_DROP_SLOW_PCT,
    size_tilt: float = DEFAULT_SIZE_TILT,
) -> pd.DataFrame:
    """全历史面板向量化施加 ``d3 + s30`` 门控与可选市值旋钮，与单日版逐位一致。"""
    s = signal.astype(float)
    keep = s.notna()

    mcap_a = None
    if mcap is not None and not mcap.empty:
        mcap_a = mcap.reindex(index=s.index, columns=s.columns).astype(float)
        mcap_a = mcap_a.where(mcap_a > 0)
        if drop_mcap_pct > 0:
            mp = mcap_a.rank(axis=1, pct=True)
            keep &= mp.isna() | (mp >= float(drop_mcap_pct))

    if slow_score is not None and not slow_score.empty and drop_slow_pct > 0:
        sp = slow_score.reindex(index=s.index, columns=s.columns).astype(float).rank(axis=1, pct=True)
        keep &= sp.isna() | (sp >= float(drop_slow_pct))

    gated = s.where(keep)
    alpha = float(size_tilt)
    if alpha <= 0.0 or mcap_a is None:
        return gated.astype(np.float32)

    sig_r = gated.rank(axis=1, pct=True)
    neg_cap_r = (-mcap_a.where(keep)).rank(axis=1, pct=True).fillna(sig_r)
    out = sig_r * (1.0 - alpha) + neg_cap_r * alpha
    return out.where(keep).astype(np.float32)


def load_focus_rerank_weights(pred_dir: Path | str = DEFAULT_PRED_DIR) -> dict[str, list[float]]:
    """读取落盘的集中档二阶段 Top-N 8 维精排权重表；文件缺失返回空字典。"""
    fp_w = _pred_dir_of(pred_dir) / P2_RERANK_WEIGHTS_FILE
    if not fp_w.exists():
        return {}
    data = json.loads(fp_w.read_text(encoding="utf-8"))
    raw = data.get("weights", data) if isinstance(data, dict) else {}
    return {str(k): [float(x) for x in v] for k, v in raw.items()}


def _top_n_indices(row: np.ndarray, top_n: int) -> np.ndarray:
    """确定性取单日非空分数前 ``top_n`` 的列下标（平局按列序稳定破缺）。"""
    valid = np.flatnonzero(np.isfinite(row))
    if len(valid) <= top_n:
        return valid
    order = np.argsort(-row[valid], kind="mergesort")
    return np.sort(valid[order[:top_n]])


def _rank_pct_1d(vals: np.ndarray) -> np.ndarray:
    """单日候选池内分位秩（与 ``pd.Series.rank(pct=True)`` 一致，含平局平均秩）。"""
    return pd.Series(vals, dtype=np.float64).rank(pct=True).to_numpy(dtype=np.float64)


def apply_focus_rerank_day(
    focus_s1_row: pd.Series,
    raw_rows: dict[tuple[str, int], pd.Series],
    w_vec: list[float] | None,
    *,
    top_n: int = P2_RERANK_TOP_N,
    blend_s1: float = P2_RERANK_BLEND_S1,
) -> pd.Series:
    """单日集中档二阶段精排：仅重排 Top-N，151 名以后保持原序以不干扰 buffer 退出。

    ``w_vec`` 为 None 时原样透传（冷启动季或测试目录无权重文件）。
    """
    if w_vec is None:
        return focus_s1_row.astype(np.float32)
    cols = focus_s1_row.index
    s1_arr = focus_s1_row.to_numpy(dtype=np.float64, copy=True)
    top_idx = _top_n_indices(s1_arr, int(top_n))
    if len(top_idx) < 10:
        return focus_s1_row.astype(np.float32)

    top_cols = cols[top_idx]
    s2 = np.zeros(len(top_idx), dtype=np.float64)
    for k, wj in zip(P2_META_KEYS, w_vec):
        if float(wj) == 0.0:
            continue
        rv = raw_rows[k].reindex(top_cols).to_numpy(dtype=np.float64)
        rk = _rank_pct_1d(rv) - 0.5
        rk = np.nan_to_num(rk, nan=0.0)
        s2 += float(wj) * rk

    s2_rk = _rank_pct_1d(s2)
    s1_rk = _rank_pct_1d(s1_arr[top_idx])
    comb = (1.0 - float(blend_s1)) * s2_rk + float(blend_s1) * s1_rk

    in_pool = np.zeros(len(cols), dtype=bool)
    in_pool[top_idx] = True
    outside = np.isfinite(s1_arr) & (~in_pool)
    floor = float(np.nanmax(s1_arr[outside])) if outside.any() else 0.0
    s1_arr[top_idx] = floor + 1.0 + comb
    return pd.Series(s1_arr.astype(np.float32), index=cols)


def fit_focus_rerank_weights(
    focus_s1: pd.DataFrame,
    pred_dir: Path | str = DEFAULT_PRED_DIR,
    *,
    open_adj: pd.DataFrame | None = None,
    top_n: int = P2_RERANK_TOP_N,
    lam: float = P2_RERANK_LAM,
    blend_s1: float = P2_RERANK_BLEND_S1,
    window: int = P2_META_WINDOW,
    embargo: int = P2_META_EMBARGO,
    min_days: int = P2_META_MIN_DAYS,
    target_date: pd.Timestamp | str | None = None,
    save: bool = True,
) -> dict[str, list[float]]:
    """严格 PIT 按季拟合集中档 Top-N 池内 8 维岭回归权重（目标 ``open_{T+1} → open_{T+21}``）。"""
    pdir = _pred_dir_of(pred_dir)
    idx_all = pd.DatetimeIndex(focus_s1.index).normalize()
    cols_all = focus_s1.columns
    n_days = len(idx_all)
    if n_days < int(min_days) + int(embargo):
        return {}

    raw_p: dict[tuple[str, int], np.ndarray] = {}
    for m, h in P2_META_KEYS:
        fp_h = pdir / f"{m}__h{h}.parquet"
        if not fp_h.exists():
            raise FileNotFoundError(f"缺失预测面板：{fp_h}")
        df = pd.read_parquet(fp_h)
        df.index = pd.DatetimeIndex(df.index).normalize()
        raw_p[(m, h)] = df.reindex(index=idx_all, columns=cols_all).to_numpy(dtype=np.float64)

    if open_adj is None:
        fp_open = AC.BASE_DIR / "open_adj.parquet"
        if not fp_open.exists():
            return {}
        open_adj = pd.read_parquet(fp_open)
    open_adj = open_adj.copy()
    open_adj.index = pd.DatetimeIndex(open_adj.index).normalize()
    open_al = open_adj.reindex(index=idx_all, columns=cols_all)
    if open_al.notna().sum().sum() == 0:
        return {}
    fwd20 = (open_al.shift(-21) / open_al.shift(-1) - 1.0).to_numpy(dtype=np.float64)

    s1_arr = focus_s1.to_numpy(dtype=np.float64)
    n_dim = len(P2_META_KEYS)
    xtx = np.zeros((n_days, n_dim, n_dim), dtype=np.float64)
    xty = np.zeros((n_days, n_dim), dtype=np.float64)
    has_day = np.zeros(n_days, dtype=bool)

    for t in range(n_days):
        top_idx = _top_n_indices(s1_arr[t], int(top_n))
        if len(top_idx) < 30:
            continue
        yt_raw = fwd20[t, top_idx]
        ok = np.isfinite(yt_raw)
        if int(ok.sum()) < 30:
            continue
        xm = np.column_stack([
            np.nan_to_num(_rank_pct_1d(raw_p[k][t, top_idx]) - 0.5, nan=0.0)
            for k in P2_META_KEYS
        ])
        yt_rk = _rank_pct_1d(yt_raw[ok]) - 0.5
        xm_ok = xm[ok]
        cnt = float(ok.sum())
        xtx[t] = (xm_ok.T @ xm_ok) / cnt
        xty[t] = (xm_ok.T @ yt_rk) / cnt
        has_day[t] = True

    weights: dict[str, list[float]] = {}
    seen_q: set[str] = set()
    eye = float(lam) * np.eye(n_dim, dtype=np.float64)
    for t in range(n_days):
        qk = quarter_key(idx_all[t])
        if qk in seen_q:
            continue
        seen_q.add(qk)
        end = t - int(embargo)
        start = max(0, end - int(window))
        if end <= start:
            continue
        ok = has_day[start:end]
        if int(ok.sum()) < int(min_days):
            continue
        w = np.linalg.solve(xtx[start:end][ok].mean(axis=0) + eye, xty[start:end][ok].mean(axis=0))
        l1 = float(np.sum(np.abs(w)))
        if l1 > 1e-12:
            w = w / l1
            weights[qk] = [round(float(x), 8) for x in w]

    # 跨季首日实盘增量场景：当日尚未写入 focus_s1，但历史窗 [0..n_days - embargo) 已完备；
    # 显式补算 target_date 所在季度的 PIT 权重，与离线整段构建逐位一致。
    if target_date is not None:
        t_qk = quarter_key(pd.Timestamp(target_date))
        if t_qk not in seen_q:
            end = n_days - int(embargo)
            start = max(0, end - int(window))
            if end > start:
                ok = has_day[start:end]
                if int(ok.sum()) >= int(min_days):
                    w = np.linalg.solve(
                        xtx[start:end][ok].mean(axis=0) + eye,
                        xty[start:end][ok].mean(axis=0),
                    )
                    l1 = float(np.sum(np.abs(w)))
                    if l1 > 1e-12:
                        w = w / l1
                        weights[t_qk] = [round(float(x), 8) for x in w]

    if save and weights:
        payload = {
            "method": "focus_rerank_r8_open",
            "top_n": int(top_n),
            "lam": float(lam),
            "blend_s1": float(blend_s1),
            "window": int(window),
            "embargo": int(embargo),
            "min_days": int(min_days),
            "keys": [f"{m}__h{h}" for m, h in P2_META_KEYS],
            "weights": weights,
        }
        write_json_atomic(payload, pdir / P2_RERANK_WEIGHTS_FILE)
    return weights


def apply_focus_rerank_panel(
    focus_s1: pd.DataFrame,
    pred_dir: Path | str = DEFAULT_PRED_DIR,
    *,
    open_adj: pd.DataFrame | None = None,
    top_n: int = P2_RERANK_TOP_N,
    lam: float = P2_RERANK_LAM,
    blend_s1: float = P2_RERANK_BLEND_S1,
    save_weights: bool = True,
) -> pd.DataFrame:
    """全历史集中档面板施加二阶段 Top-N 8 维精排，与 :func:`apply_focus_rerank_day` 逐位一致。"""
    pdir = _pred_dir_of(pred_dir)
    weights = fit_focus_rerank_weights(
        focus_s1, pdir, open_adj=open_adj, top_n=top_n, lam=lam, save=save_weights,
    )
    if not weights:
        return focus_s1.astype(np.float32)

    idx_all = pd.DatetimeIndex(focus_s1.index).normalize()
    cols_all = focus_s1.columns
    raw_p: dict[tuple[str, int], np.ndarray] = {}
    for m, h in P2_META_KEYS:
        df = pd.read_parquet(pdir / f"{m}__h{h}.parquet")
        df.index = pd.DatetimeIndex(df.index).normalize()
        raw_p[(m, h)] = df.reindex(index=idx_all, columns=cols_all).to_numpy(dtype=np.float64)

    out = focus_s1.to_numpy(dtype=np.float32, copy=True)
    for t in range(len(idx_all)):
        qk = quarter_key(idx_all[t])
        w_vec = weights.get(qk)
        if w_vec is None:
            continue
        s1_arr = out[t].astype(np.float64)
        top_idx = _top_n_indices(s1_arr, int(top_n))
        if len(top_idx) < 10:
            continue
        s2 = np.zeros(len(top_idx), dtype=np.float64)
        for k, wj in zip(P2_META_KEYS, w_vec):
            if float(wj) == 0.0:
                continue
            rk = np.nan_to_num(_rank_pct_1d(raw_p[k][t, top_idx]) - 0.5, nan=0.0)
            s2 += float(wj) * rk
        comb = (1.0 - float(blend_s1)) * _rank_pct_1d(s2) + float(blend_s1) * _rank_pct_1d(s1_arr[top_idx])
        in_pool = np.zeros(len(cols_all), dtype=bool)
        in_pool[top_idx] = True
        outside = np.isfinite(s1_arr) & (~in_pool)
        floor = float(np.nanmax(s1_arr[outside])) if outside.any() else 0.0
        s1_arr[top_idx] = floor + 1.0 + comb
        out[t] = s1_arr.astype(np.float32)
    return pd.DataFrame(out, index=focus_s1.index, columns=cols_all, dtype=np.float32)


def load_live_slow_score_day(
    date: pd.Timestamp,
    codes: pd.Index,
    pred_dir: Path | str = DEFAULT_PRED_DIR,
) -> pd.Series | None:
    """实盘取 ``<= date`` 最近一期的干净基本面慢分（优先读落盘 ``p2_slow_fundind__h1.parquet``）。"""
    pdir = Path(pred_dir)
    if (pdir / "pred").is_dir():
        pdir = pdir / "pred"
    fp_slow = pdir / "p2_slow_fundind__h1.parquet"
    if not fp_slow.exists():
        return None
    panel = pd.read_parquet(fp_slow)
    usable = panel.index[panel.notna().any(axis=1)]
    usable = usable[usable <= pd.Timestamp(date)]
    if not len(usable):
        return None
    return panel.loc[usable[-1]].reindex(codes)


def materialize_p2_signals(
    pred_dir: Path | str = DEFAULT_PRED_DIR,
    *,
    drop_mcap_pct: float = DEFAULT_DROP_MCAP_PCT,
    drop_slow_pct: float = DEFAULT_DROP_SLOW_PCT,
    size_tilt: float = DEFAULT_SIZE_TILT,
    log=print,
) -> dict[str, Path]:
    """物化 ``p2_online`` 生产所需的复合/派生信号面板（均未 shift，收盘可得口径）。

    输出目录 ``<pred_dir>/pred/``：
    - ``p2_g80r20__h1.parquet``       基础异构复合信号（8 维联合 ``meta_ridge_3e-3``）
    - ``p2_slow_fundind__h1.parquet`` 干净 B 族慢信号（``panels_neu_fundind``，排除黑名单）
    - ``p2_focus_a15__h1.parquet``    集中档旗舰信号（``p2_g80r20 + d3 + s30``，默认纯 alpha）
    - ``p2_defv__h1.parquet``         广度档旗舰信号（``0.5·rank(p2_g80r20) + 0.5·rank(clean_slow_neu)``）
    """
    from research.slow_signal import build_slow_panel

    root = Path(pred_dir)
    pdir = root / "pred" if (root / "pred").is_dir() else root
    pdir.mkdir(parents=True, exist_ok=True)

    excl = fp.pool_exclusions()
    base = AC.load_base()
    mcap = pd.read_parquet(AC.BASE_DIR / "market_cap.parquet")

    log(f"[p2] 1/4 构造 p2_g80r20 (meta_ridge_3e-3, 8维联合季度滚动) ...")
    p2gr = build_p2_g80r20_panel(pdir)
    out_p2gr = pdir / "p2_g80r20__h1.parquet"
    write_parquet_atomic(p2gr, out_p2gr)

    log(f"[p2] 2/4 构造干净慢信号 (panels_neu_fundind, 排除 {sorted(excl)}) ...")
    slow_fi, _, _ = build_slow_panel(
        base, p2gr.index, 24, 2, 0.5, 12,
        exclude_family=excl, panels_subdir="panels_neu_fundind", log=log,
    )
    out_slow_fi = pdir / "p2_slow_fundind__h1.parquet"
    write_parquet_atomic(slow_fi.astype(np.float32), out_slow_fi)

    log(f"[p2] 3/4 构造集中档旗舰信号 p2_focus_a15 (d{int(drop_mcap_pct*100)}+s{int(drop_slow_pct*100)}+a{int(size_tilt*100)} + Top{P2_RERANK_TOP_N}二阶段精排) ...")
    focus_s1 = apply_focus_gates_and_tilt(
        p2gr, mcap=mcap, slow_score=slow_fi,
        drop_mcap_pct=drop_mcap_pct, drop_slow_pct=drop_slow_pct,
        size_tilt=size_tilt,
    )
    focus = apply_focus_rerank_panel(focus_s1, pdir, save_weights=True)
    out_focus = pdir / "p2_focus_a15__h1.parquet"
    write_parquet_atomic(focus, out_focus)

    log(f"[p2] 4/4 构造广度档旗舰信号 p2_defv (0.5·p2gr + 0.5·clean_slow_neu) ...")
    slow_neu, _, _ = build_slow_panel(
        base, p2gr.index, 24, 2, 0.5, 12,
        exclude_family=excl, panels_subdir="panels_neu", log=log,
    )
    write_parquet_atomic(slow_neu.astype(np.float32), pdir / "p2_slow_neu__h1.parquet")
    defv = (0.5 * p2gr.rank(axis=1, pct=True)
            + 0.5 * slow_neu.reindex(index=p2gr.index, columns=p2gr.columns).rank(axis=1, pct=True))
    out_defv = pdir / "p2_defv__h1.parquet"
    write_parquet_atomic(defv.astype(np.float32), out_defv)

    log(f"[p2] 全部完成 → {pdir}")
    return {
        "p2_g80r20": out_p2gr,
        "p2_slow_fundind": out_slow_fi,
        "p2_focus_a15": out_focus,
        "p2_defv": out_defv,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="物化 p2_online 旗舰信号面板")
    ap.add_argument("--pred-dir", default=str(DEFAULT_PRED_DIR))
    ap.add_argument("--drop-mcap-pct", type=float, default=DEFAULT_DROP_MCAP_PCT)
    ap.add_argument("--drop-slow-pct", type=float, default=DEFAULT_DROP_SLOW_PCT)
    ap.add_argument("--size-tilt", type=float, default=DEFAULT_SIZE_TILT)
    args = ap.parse_args(argv)
    materialize_p2_signals(
        args.pred_dir,
        drop_mcap_pct=args.drop_mcap_pct,
        drop_slow_pct=args.drop_slow_pct,
        size_tilt=args.size_tilt,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


def upsert_daily_panel(
    date,
    scores: pd.Series,
    path: Path | str | None = None,
) -> Path:
    """把**单日截面**并入 ``p2_focus_a15`` 面板（同日覆盖，其余日期保持不变）。

    出榜链每天算的这批分数就是面板的当日一行；写回后，回测（读面板）与纸面账户
    （跑回测到当日）看到的是同一份信号，不再各读一份 CSV / 面板。
    """
    p = Path(path) if path is not None else (
        DEFAULT_PRED_DIR / "pred" / "p2_focus_a15__h1.parquet")
    ts = pd.Timestamp(date)
    base = pd.read_parquet(p) if p.exists() else pd.DataFrame()
    if not base.empty:
        base = base.drop(index=ts, errors="ignore")
    row = scores.rename(ts).to_frame().T.astype("float32")
    out = pd.concat([base, row]).sort_index() if not base.empty else row
    write_parquet_atomic(out, p)
    return p
