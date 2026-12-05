"""旗舰信号与集中组合层变换（``p2_aligned`` 唯一真源，离线回测与实盘共用）。

收敛三件事到一处，避免离线评估（``evaluation.caliber`` / ``yqcore_report``）与实盘执行
（``scripts/live/solo_live.py``）各自写一套：
1. ``p2_g80r20``：``0.80 · rank(GBDT 2:1:1:2) + 0.20 · rank(Ridge 2:1:1:2)`` 异构秩融合；
2. ``d3 + s30 + a15``（可选 ``dynA``）：
   - **E4a 壳股地板**：剔除截面市值后 3%（``mcap_pct >= 0.03``，无上限）；
   - **E3 基本面底线**：剔除干净 B 族慢信号后 30%（``slow_pct >= 0.30``，
     ``panels_neu_fundind`` 口径，排除 ``factor_pool.pool_exclusions()``）；
   - **组合层显式市值旋钮**：``(1 - α) · rank(signal) + α · rank(-mcap)``（默认 ``α=0.15``）；
   - **可选动态市值旋钮（``dynA``）**：过热降仓周（``overlay_weight < 1.0``）将 ``α`` 降至 ``0.0``；
3. ``p2_defv``：广度档旗舰信号 ``0.50 · rank(p2_g80r20) + 0.50 · rank(clean_slow)``。

用法::

    python -m research.focus_portfolio --pred-dir reports/alla_rolling_p2_aligned
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from data.atomic_io import write_parquet_atomic
from research import alla_common as AC
from research import factor_pool as fp
from stats.rank_average import weighted_rank_average

ROOT = Path(__file__).resolve().parents[1]

DEFAULT_PRED_DIR = ROOT / "reports" / "alla_rolling_p2_aligned"
P2_HORIZONS: tuple[int, ...] = (1, 5, 10, 20)
P2_HORIZON_WEIGHTS: tuple[float, ...] = (2.0, 1.0, 1.0, 2.0)
P2_MODEL_WEIGHTS: dict[str, float] = {"gbdt": 0.80, "ridge": 0.20}

DEFAULT_DROP_MCAP_PCT: float = 0.03
DEFAULT_DROP_SLOW_PCT: float = 0.30
DEFAULT_SIZE_TILT: float = 0.15


def build_p2_g80r20_panel(pred_dir: Path | str = DEFAULT_PRED_DIR) -> pd.DataFrame:
    """构造 ``0.80·rank(GBDT 2:1:1:2) + 0.20·rank(Ridge 2:1:1:2)`` 异构复合面板。"""
    pdir = Path(pred_dir)
    if (pdir / "pred").is_dir():
        pdir = pdir / "pred"
    model_panels: list[pd.DataFrame] = []
    model_wts: list[float] = []
    for mdl, mw in P2_MODEL_WEIGHTS.items():
        hs = []
        for h in P2_HORIZONS:
            fp_h = pdir / f"{mdl}__h{h}.parquet"
            if not fp_h.exists():
                raise FileNotFoundError(f"缺失预测面板：{fp_h}")
            hs.append(pd.read_parquet(fp_h))
        model_panels.append(weighted_rank_average(hs, list(P2_HORIZON_WEIGHTS)))
        model_wts.append(float(mw))
    return weighted_rank_average(model_panels, model_wts)


def apply_focus_gates_and_tilt_day(
    scores: pd.Series,
    *,
    mcap: pd.Series | None = None,
    slow_score: pd.Series | None = None,
    drop_mcap_pct: float = DEFAULT_DROP_MCAP_PCT,
    drop_slow_pct: float = DEFAULT_DROP_SLOW_PCT,
    size_tilt: float = DEFAULT_SIZE_TILT,
    dynamic_size_tilt: bool = False,
    overlay_weight: float = 1.0,
) -> pd.Series:
    """单日截面施加 ``d3 + s30 + a15``（可选 ``dynA``）门控与显式市值旋钮。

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
    if float(size_tilt) <= 0.0 or mcap_aligned is None or not mcap_aligned.notna().any():
        return gated
    alpha = 0.0 if (dynamic_size_tilt and float(overlay_weight) < 1.0) else float(size_tilt)
    sig_r = gated.rank(pct=True)
    if alpha <= 0.0:
        return sig_r.where(keep)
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
    dynamic_size_tilt: bool = False,
    overlay_weights: pd.Series | None = None,
) -> pd.DataFrame:
    """全历史面板向量化施加 ``d3 + s30 + a15``（可选 ``dynA``），与单日版逐位一致。"""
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
    if size_tilt <= 0.0 or mcap_a is None:
        return gated.astype(np.float32)

    if dynamic_size_tilt and overlay_weights is not None:
        freq = (overlay_weights.index.freqstr
                if isinstance(overlay_weights.index, pd.PeriodIndex) else "W-FRI")
        day_w = pd.Series(
            [float(overlay_weights.get(pd.Timestamp(d).to_period(freq), 1.0)) for d in s.index],
            index=s.index,
            dtype=float,
        )
        alpha = pd.Series(
            np.where(day_w.to_numpy() < 1.0, 0.0, float(size_tilt)),
            index=s.index,
            dtype=float,
        )
    else:
        alpha = pd.Series(float(size_tilt), index=s.index, dtype=float)

    sig_r = gated.rank(axis=1, pct=True)
    neg_cap_r = (-mcap_a.where(keep)).rank(axis=1, pct=True).fillna(sig_r)
    out = sig_r.mul(1.0 - alpha, axis=0) + neg_cap_r.mul(alpha, axis=0)
    return out.where(keep).astype(np.float32)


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
    """物化 ``p2_aligned`` 生产所需的 4 份复合/派生信号面板（均未 shift，收盘可得口径）。

    输出目录 ``<pred_dir>/pred/``：
    - ``p2_g80r20__h1.parquet``       基础异构复合信号（GBDT 80% ⊕ Ridge 20%，2:1:1:2）
    - ``p2_slow_fundind__h1.parquet`` 干净 B 族慢信号（``panels_neu_fundind``，排除黑名单）
    - ``p2_focus_a15__h1.parquet``    集中档旗舰信号（``p2_g80r20 + d3 + s30 + a15``）
    - ``p2_defv__h1.parquet``         广度档旗舰信号（``0.5·rank(p2_g80r20) + 0.5·rank(clean_slow_neu)``）
    """
    from evaluation.fundamental_blend import build_slow_panel

    root = Path(pred_dir)
    pdir = root / "pred" if (root / "pred").is_dir() else root
    pdir.mkdir(parents=True, exist_ok=True)

    excl = fp.pool_exclusions()
    base = AC.load_base()
    mcap = pd.read_parquet(AC.BASE_DIR / "market_cap.parquet")

    log(f"[p2] 1/4 构造 p2_g80r20 (GBDT 80% + Ridge 20%, 2:1:1:2) ...")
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

    log(f"[p2] 3/4 构造集中档旗舰信号 p2_focus_a15 (d{int(drop_mcap_pct*100)}+s{int(drop_slow_pct*100)}+a{int(size_tilt*100)}) ...")
    focus = apply_focus_gates_and_tilt(
        p2gr, mcap=mcap, slow_score=slow_fi,
        drop_mcap_pct=drop_mcap_pct, drop_slow_pct=drop_slow_pct,
        size_tilt=size_tilt,
    )
    out_focus = pdir / "p2_focus_a15__h1.parquet"
    write_parquet_atomic(focus, out_focus)

    log(f"[p2] 4/4 构造广度档旗舰信号 p2_defv (0.5·p2gr + 0.5·clean_slow_neu) ...")
    slow_neu, _, _ = build_slow_panel(
        base, p2gr.index, 24, 2, 0.5, 12,
        exclude_family=excl, panels_subdir="panels_neu", log=log,
    )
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
    ap = argparse.ArgumentParser(description="物化 p2_aligned 旗舰信号面板")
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
