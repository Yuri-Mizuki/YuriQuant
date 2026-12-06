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
    P2_HORIZONS,
    P2_HORIZON_WEIGHTS,
    P2_MODEL_WEIGHTS,
    apply_focus_gates_and_tilt_day,
    load_live_slow_score_day,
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
    """当日 ``p2_g80r20`` 截面：``0.80·rank(GBDT 2:1:1:2) + 0.20·rank(Ridge 2:1:1:2)``。

    各周期/模型面板取 ``<= date`` 的最新非空行；**正常情形下 8 份面板同日**（与
    历史面板口径一致），任一份落后时照常出分但记进 ``meta["panel_lag"]`` 并告警。
    """
    pdir = pred_dir_of(pred_dir)
    ts = pd.Timestamp(date)
    model_rows: list[pd.DataFrame] = []
    model_wts: list[float] = []
    used: dict[str, str] = {}
    for mdl, mw in P2_MODEL_WEIGHTS.items():
        hs: list[pd.DataFrame] = []
        for h in P2_HORIZONS:
            fp_h = pdir / f"{mdl}__h{h}.parquet"
            if not fp_h.exists():
                raise FileNotFoundError(f"缺失预测面板：{fp_h}")
            row, d = latest_row(pd.read_parquet(fp_h), ts)
            if row is None:
                raise ValueError(f"{fp_h.name} 无 <= {ts.date()} 的非空预测行")
            used[f"{mdl}_h{h}"] = str(d.date())
            hs.append(_one_row(row, ts))
        model_rows.append(weighted_rank_average(hs, list(P2_HORIZON_WEIGHTS)))
        model_wts.append(float(mw))
    out = weighted_rank_average(model_rows, model_wts)
    lags = sorted(set(used.values()))
    meta = {
        "panel_date": lags[-1] if lags else "",
        "panel_dates": used,
        "panel_lag": len(lags) > 1 or (bool(lags) and lags[-1] != str(ts.date())),
    }
    if meta["panel_lag"] and on_lag is not None:
        on_lag(f"模型面板日期不齐/落后：{used}（请求 {ts.date()}）—— 当日截面按各面板"
               f"最新可得行融合，与历史同日口径不同源")
    return out.iloc[0], meta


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
    """当日 ``p2_focus_a15`` 截面 = ``p2_g80r20`` 当日行 再过 ``d3 + s30 + a15``。

    门控参数缺省即 :mod:`research.focus_portfolio` 的定版值（3% / 30% / 0.15）；
    市值取当日（缺则最近可得）、慢分取物化面板最新行，保证与全历史面板同源。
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
    out = apply_focus_gates_and_tilt_day(
        base_row, mcap=mcap_row, slow_score=slow_row, **kw)

    meta.update({
        "n_g80r20": int(base_row.notna().sum()),
        "n_focus": int(out.notna().sum()),
        "mcap_date": str(mcap_d.date()) if mcap_d is not None else "",
        "slow_ok": slow_row is not None,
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
