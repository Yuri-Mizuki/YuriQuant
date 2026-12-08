"""生产信号的**当日截面**构造（库层）：模型分 → p2 复合 → focus 门控。

为什么单独一份
--------------
此前「写 ``p2_focus_a15`` 面板」这一步是 ``scripts/pipelines/alla_daily_rank.py``
的副作用（出榜内部顺手 upsert 一行）。于是**展示功能握着账户信号的命**：
出榜漏跑 → 纸面账户信号停更；出榜换口径 → 账户选股跟着变。2026-12-06 重构：
信号构造独立成本库，出榜退化为纯下游（只读面板出榜）。

口径纪律
--------
本模块的单日构造与 :func:`research.focus_portfolio.materialize_p2_signals` 的
**历史行逐位一致**——两者都只用 ``stats.rank_average.weighted_rank_average``
（逐日 ``rank(axis=1, pct=True)``，当日截面秩与历史无关）。`tests/strategy/
test_signal_daily.py` 逐位锁死这条等价性。

用法::

    from research.signal_daily import build_focus_row
    row, meta = build_focus_row(pd.Timestamp("2026-12-04"))
    # row: Series(code → 分)，NaN = 未过门控/无分
"""
from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd

from research import alla_common as AC
from research.focus_portfolio import (
    DEFAULT_PRED_DIR,
    P2_HORIZON_WEIGHTS,
    P2_HORIZONS,
    P2_META_KEYS,
    P2_META_WEIGHTS_FILE,
    P2_MODEL_WEIGHTS,
    P2_RERANK_TOP_N,
    P2_RERANK_WEIGHTS_FILE,
    apply_focus_gates_and_tilt_day,
    apply_focus_rerank_day,
    fit_focus_rerank_weights,
    fit_meta_ridge_weights,
    load_focus_rerank_weights,
    load_live_slow_score_day,
    load_meta_ridge_weights,
    quarter_key,
)
from stats.rank_average import weighted_rank_average

log = logging.getLogger(__name__)

#: 面板名 → 文件名（写出/读回都走这一张表）
PANELS: dict[str, str] = {
    "p2_g80r20": "p2_g80r20__h1.parquet",
    "p2_focus_a15": "p2_focus_a15__h1.parquet",
    "p2_defv": "p2_defv__h1.parquet",
}


def pred_dir_of(pred_dir: Path | str = DEFAULT_PRED_DIR) -> Path:
    """``.../pred`` 子目录（去掉末尾重复的 ``pred``）。"""
    p = Path(pred_dir)
    return p / "pred" if (p / "pred").is_dir() else p


def latest_row(panel: pd.DataFrame, date: pd.Timestamp) -> tuple[pd.Series | None, pd.Timestamp | None]:
    """面板里 ``<= date`` 的最新**非空**截面。返回 ``(行, 该行日期)``。"""
    if panel.empty:
        return None, None
    usable = panel.index[panel.notna().any(axis=1)]
    usable = usable[usable <= pd.Timestamp(date)]
    if not len(usable):
        return None, None
    d = pd.Timestamp(usable[-1])
    return panel.loc[d], d


def _one_row(row: pd.Series, date: pd.Timestamp) -> pd.DataFrame:
    """Series → 单行 DataFrame，索引统一成 ``date``（供秩融合按日对齐）。"""
    out = row.to_frame().T.astype(float)
    out.index = pd.DatetimeIndex([pd.Timestamp(date)])
    return out


def build_p2_g80r20_row(
    date,
    pred_dir: Path | str = DEFAULT_PRED_DIR,
    *,
    on_lag=None,
) -> tuple[pd.Series, dict]:
    """当日 ``p2_g80r20`` 截面（与 ``build_p2_g80r20_panel`` 逐位一致）。

    若存在 ``meta_ridge_weights.json``（8 维联合岭回归，按季度索引；跨新季时自动
    增量拟合并落盘），则按当季 8 维权重对 8 面板共同非空交集做 ``Σ w_j·(rank_pct_j - 0.5)``；
    冷启动季或测试目录无权重文件时回退静态 ``0.80·GBDT + 0.20·Ridge (2:1:1:2)`` 秩融合。
    """
    pdir = pred_dir_of(pred_dir)
    ts = pd.Timestamp(date)
    raw_rows: dict[tuple[str, int], pd.Series] = {}
    used: dict[str, str] = {}
    for mdl, h in P2_META_KEYS:
        fp_h = pdir / f"{mdl}__h{h}.parquet"
        if not fp_h.exists():
            raise FileNotFoundError(f"缺失预测面板：{fp_h}")
        row, d = latest_row(pd.read_parquet(fp_h), ts)
        if row is None:
            raise ValueError(f"{fp_h.name} 无 <= {ts.date()} 的非空预测行")
        used[f"{mdl}_h{h}"] = str(d.date())
        raw_rows[(mdl, h)] = row

    qk = quarter_key(ts)
    weights_map = load_meta_ridge_weights(pdir)
    w_vec = weights_map.get(qk)
    if w_vec is None and (pdir / P2_META_WEIGHTS_FILE).exists():
        # 跨入新季度（如 2027Q1）：严格 PIT 拟合新季权重并落盘
        weights_map = fit_meta_ridge_weights(pdir, save=True)
        w_vec = weights_map.get(qk)

    if w_vec is not None:
        base_cols = raw_rows[P2_META_KEYS[0]].index
        rk_list = [raw_rows[k].reindex(base_cols).astype(float).rank(pct=True) for k in P2_META_KEYS]
        valid = pd.Series(True, index=base_cols)
        for r in rk_list:
            valid &= r.notna()
        acc = pd.Series(0.0, index=base_cols, dtype=np.float64)
        for r, wj in zip(rk_list, w_vec):
            if float(wj) != 0.0:
                acc = acc + float(wj) * (r.fillna(0.5) - 0.5)
        out_ser = acc.where(valid).astype(np.float32)
        fusion_mode = f"meta_ridge@{qk}"
    else:
        model_rows: list[pd.DataFrame] = []
        model_wts: list[float] = []
        for mdl, mw in P2_MODEL_WEIGHTS.items():
            hs = [_one_row(raw_rows[(mdl, h)], ts) for h in P2_HORIZONS]
            model_rows.append(weighted_rank_average(hs, list(P2_HORIZON_WEIGHTS)))
            model_wts.append(float(mw))
        out_ser = weighted_rank_average(model_rows, model_wts).iloc[0]
        fusion_mode = "static_rank"

    lags = sorted(set(used.values()))
    meta = {
        "panel_date": lags[-1] if lags else "",
        "panel_dates": used,
        "panel_lag": len(lags) > 1 or (bool(lags) and lags[-1] != str(ts.date())),
        "fusion_mode": fusion_mode,
    }
    if meta["panel_lag"] and on_lag is not None:
        on_lag(f"模型面板日期不齐/落后：{used}（请求 {ts.date()}）—— 当日截面按各面板"
               f"最新可得行融合，与历史同日口径不同源")
    return out_ser, meta


def _slow_row_for_date(date: pd.Timestamp, codes: pd.Index,
                       pred_dir: Path | str) -> pd.Series | None:
    """当日干净基本面慢分（E3 底线用）—— **读物化落盘的 ``p2_slow_fundind``**。

    为什么不用 ``build_slow_panel`` 现场重算：那份面板是**月度物化**的（信号日 = 月首），
    与 ``materialize_p2_signals`` 同源；现场重算要传对 ``oos_days`` 才能逐位相同，
    参数一偏就与历史 2161 行不同源（2026-12-06 实测：11-30 重算出 3644，面板是 3712）。
    读落盘面板取 ``<= date`` 最新行，天然与历史同一口径。
    """
    slow = load_live_slow_score_day(date, codes, pred_dir)
    if slow is None:
        log.warning("落盘慢信号面板缺失或未覆盖 %s，本次跳过基本面底线（s30）",
                    pd.Timestamp(date).date())
    return slow


def build_focus_row(
    date,
    pred_dir: Path | str = DEFAULT_PRED_DIR,
    *,
    drop_mcap_pct: float | None = None,
    drop_slow_pct: float | None = None,
    size_tilt: float | None = None,
) -> tuple[pd.Series, dict]:
    """当日 ``p2_focus_a15`` 截面 = 8 维 ``meta_ridge`` → 门控（``d3+s30``）→ Top-150 ``s2_blend50_r8`` 精排。

    门控与精排参数缺省即 :mod:`research.focus_portfolio` 的定版值；
    市值取当日（缺则最近可得）、慢分取物化面板最新行，保证与全历史面板逐位同源。
    """
    ts = pd.Timestamp(date)
    base_row, meta = build_p2_g80r20_row(ts, pred_dir, on_lag=log.warning)

    mcap_row, mcap_d = latest_row(
        pd.read_parquet(AC.BASE_DIR / "market_cap.parquet"), ts)
    if mcap_row is None:
        log.warning("市值面板无 <= %s 的行，跳过壳股地板与市值旋钮（降级）", ts.date())

    slow_row = _slow_row_for_date(ts, base_row.index, pred_dir)
    kw = {}
    if drop_mcap_pct is not None:
        kw["drop_mcap_pct"] = float(drop_mcap_pct)
    if drop_slow_pct is not None:
        kw["drop_slow_pct"] = float(drop_slow_pct)
    if size_tilt is not None:
        kw["size_tilt"] = float(size_tilt)
    out_s1 = apply_focus_gates_and_tilt_day(
        base_row, mcap=mcap_row, slow_score=slow_row, **kw)

    # 二阶段 Top-N 8 维精排（有落盘权重文件时生效，跨新季自动增量拟合并落盘）
    pdir = pred_dir_of(pred_dir)
    qk = quarter_key(ts)
    rr_map = load_focus_rerank_weights(pdir)
    w_rr = rr_map.get(qk)
    if w_rr is None and (pdir / P2_RERANK_WEIGHTS_FILE).exists():
        fp_focus = pdir / PANELS["p2_focus_a15"]
        if fp_focus.exists():
            rr_map = fit_focus_rerank_weights(
                pd.read_parquet(fp_focus), pdir, target_date=ts, save=True,
            )
            w_rr = rr_map.get(qk)

    if w_rr is not None:
        raw_rows: dict[tuple[str, int], pd.Series] = {}
        for mdl, h in P2_META_KEYS:
            row_h, _ = latest_row(pd.read_parquet(pdir / f"{mdl}__h{h}.parquet"), ts)
            if row_h is None:
                raise ValueError(f"{mdl}__h{h}.parquet 无 <= {ts.date()} 的非空预测行")
            raw_rows[(mdl, h)] = row_h
        out = apply_focus_rerank_day(out_s1, raw_rows, w_rr)
        rerank_mode = f"rerank_r8_top{P2_RERANK_TOP_N}@{qk}"
    else:
        out = out_s1
        rerank_mode = "off"

    meta.update({
        "n_g80r20": int(base_row.notna().sum()),
        "n_focus": int(out.notna().sum()),
        "mcap_date": str(mcap_d.date()) if mcap_d is not None else "",
        "slow_ok": slow_row is not None,
        "rerank_mode": rerank_mode,
    })
    return out.astype(np.float32), meta


def _slow_neu_rank_for_date(
    date: pd.Timestamp,
    codes: pd.Index,
    pred_dir: Path | str,
) -> tuple[pd.Series | None, str]:
    """当日 ``panels_neu`` 慢分秩（与 ``materialize_p2_signals`` 同源）。

    优先读显式落盘的 ``p2_slow_neu__h1.parquet``；若无该文件，则从已有
    ``p2_defv`` 与 ``p2_g80r20`` 的最近共同行无损反解冻结慢分秩
    ``2 * p2_defv - rank(p2_g80r20)``（月度重建之间慢分严格前向填充不变）；
    冷启动两表皆缺时退化读 ``p2_slow_fundind``。
    """
    pdir = pred_dir_of(pred_dir)
    slow_neu_fp = pdir / "p2_slow_neu__h1.parquet"
    if slow_neu_fp.exists():
        row, d = latest_row(pd.read_parquet(slow_neu_fp), date)
        if row is not None:
            return row.reindex(codes).astype(float).rank(pct=True), f"p2_slow_neu@{d.date()}"

    defv_fp = pdir / PANELS["p2_defv"]
    g80_fp = pdir / PANELS["p2_g80r20"]
    if defv_fp.exists() and g80_fp.exists():
        defv_df = pd.read_parquet(defv_fp)
        g80_df = pd.read_parquet(g80_fp)
        common = defv_df.index.intersection(g80_df.index)
        common = common[common <= pd.Timestamp(date)]
        if len(common):
            ref_d = pd.Timestamp(common[-1])
            defv_prev = defv_df.loc[ref_d].astype(float)
            g80_prev = g80_df.loc[ref_d].astype(float)
            slow_rk = (2.0 * defv_prev - g80_prev.rank(pct=True)).clip(0.0, 1.0)
            return slow_rk.reindex(codes), f"derived@{ref_d.date()}"

    slow_fi = load_live_slow_score_day(date, codes, pred_dir)
    if slow_fi is not None:
        return slow_fi.astype(float).rank(pct=True), "fallback_fundind"
    return None, "missing"


def build_defv_row(
    date,
    pred_dir: Path | str = DEFAULT_PRED_DIR,
    *,
    base_row: pd.Series | None = None,
) -> tuple[pd.Series, dict]:
    """当日 ``p2_defv`` 截面：``0.50·rank(p2_g80r20) + 0.50·rank(clean_slow_neu)``。"""
    ts = pd.Timestamp(date)
    meta: dict = {}
    if base_row is None:
        base_row, meta = build_p2_g80r20_row(ts, pred_dir, on_lag=log.warning)
    fast_rk = base_row.astype(float).rank(pct=True)
    slow_rk, slow_src = _slow_neu_rank_for_date(ts, base_row.index, pred_dir)
    if slow_rk is None:
        log.warning("无法构造 %s 的慢分秩，p2_defv 退化为纯 p2_g80r20 秩", ts.date())
        out = fast_rk
    else:
        out = 0.5 * fast_rk + 0.5 * slow_rk
    meta.update({
        "n_defv": int(out.notna().sum()),
        "slow_neu_source": slow_src,
    })
    return out.astype(np.float32), meta


def load_panel_row(
    date,
    panel: str = "p2_focus_a15",
    pred_dir: Path | str = DEFAULT_PRED_DIR,
) -> tuple[pd.Series, pd.Timestamp]:
    """读落盘面板 ``<= date`` 的最新非空行（出榜/账户共用；缺行即抛错）。"""
    if panel not in PANELS:
        raise KeyError(f"未知信号面板 {panel!r}，可选 {sorted(PANELS)}")
    fp = pred_dir_of(pred_dir) / PANELS[panel]
    if not fp.exists():
        raise FileNotFoundError(f"信号面板不存在：{fp}（先跑 scripts.pipelines.signal_daily）")
    row, d = latest_row(pd.read_parquet(fp), pd.Timestamp(date))
    if row is None:
        raise ValueError(f"{fp.name} 无 <= {pd.Timestamp(date).date()} 的非空行")
    return row, d
