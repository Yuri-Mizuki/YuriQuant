"""全A实盘出榜的模型推理、多模型异构融合与缓冲带落盘辅助（库层）。

从 ``scripts/pipelines/alla_daily_rank.py`` 拆出，同时支持 ``p2_aligned`` 旗舰方案的
``GBDT 80% ⊕ Ridge 20%`` 多模型异构秩融合（panel 模式与 daily 模式同口径）。
"""
from __future__ import annotations

import json
import logging
import os
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd

from config import Config
from stats.rank_average import rank_average_single_day

ROOT = Path(__file__).resolve().parents[1]
_MP_CFG = Config.get().get("model_portfolio") or {}
DEFAULT_WINDOW = int(_MP_CFG.get("train_window", 500))
MIN_TRAIN = int(_MP_CFG.get("min_train", 250))


def load_selection(
    predict_date: pd.Timestamp,
    sel_dir: Path,
    horizon: int = 1,
    exclude: tuple[str, ...] = (),
    logger: logging.Logger | None = None,
) -> tuple[list[str], int]:
    """读当年 ``y{year}__h{horizon}.json`` 特征选择；跨年缺失回退最近年份并硬剔除 ``exclude``。"""
    p = sel_dir / f"y{predict_date.year}__h{horizon}.json"
    if p.exists():
        names, sel_year = json.loads(p.read_text(encoding="utf-8")), predict_date.year
    else:
        cands = sorted(sel_dir.glob(f"y*__h{horizon}.json"))
        if not cands:
            raise FileNotFoundError(f"{sel_dir} 下无任何 y*__h{horizon}.json 选择文件")
        p = cands[-1]
        sel_year = int(p.name[1:5])
        if logger is not None:
            logger.warning(
                "y%d__h%d.json 不存在，回退最近年份 %d 的特征选择",
                predict_date.year, horizon, sel_year,
            )
        names = json.loads(p.read_text(encoding="utf-8"))

    if exclude:
        excl = set(exclude)
        dropped = [n for n in names if n in excl]
        if dropped:
            names = [n for n in names if n not in excl]
            if logger is not None:
                logger.info("h%d 特征硬剔除 %s → %d 个（原 %d 个）",
                            horizon, dropped, len(names), len(names) + len(dropped))
    if not names:
        raise ValueError(f"h{horizon} 特征清单为空（剔除后）")
    return names, sel_year


def load_panel_pred(
    pred_dir: Path,
    predict_date: pd.Timestamp,
    h: int,
    model_type: str = "gbdt",
    logger: logging.Logger | None = None,
) -> tuple[pd.Series, dict]:
    """读回测预生成的 ``{model_type}__h{h}.parquet`` 在 ``<= predict_date`` 的最新非空截面。"""
    fp = pred_dir / f"{model_type}__h{h}.parquet"
    if not fp.exists():
        raise FileNotFoundError(
            f"预测面板不存在：{fp}（--model-mode panel 需先跑 "
            f"rolling_grid_alla --stage predict）"
        )
    panel = pd.read_parquet(fp)
    usable = panel.index[panel.notna().any(axis=1)]
    usable = usable[usable <= predict_date]
    if not len(usable):
        raise ValueError(f"{fp.name} 无 <= {predict_date.date()} 的非空预测行")
    d = usable[-1]
    lag = int((predict_date - d).days)
    if lag > 3 and logger is not None:
        logger.warning(
            "%s h%d panel 落后 %d 天（面板末行 %s，请求 %s）；请先跑 --stage predict 增量更新",
            model_type, h, lag, d.date(), predict_date.date(),
        )
    meta = {
        "model_mode": "panel",
        "model_type": model_type,
        "panel_date": str(d.date()),
        "lag_days": lag,
        "horizon": h,
    }
    return panel.loc[d], meta


def select_train_days(
    close_adj: pd.DataFrame,
    labels: pd.DataFrame,
    cutoff: pd.Timestamp,
    embargo: int,
    window: int,
) -> pd.DatetimeIndex:
    """严格对齐 ``factor.cv.forward_roll_folds`` 的训练日选择（含 embargo 隔离带）。

    在交易日历上切 ``< cutoff`` 并剔除末尾 ``embargo`` 个交易日，确保任何训练样本
    的 ``[t+1..t+horizon]`` 均严格早于 ``cutoff``，供 ``predict_daily`` 与
    ``train_and_predict_model`` 共用（单一真源）。
    """
    pre_days = close_adj.index[close_adj.index < cutoff]
    if embargo > 0:
        pre_days = pre_days[:-embargo]
    if len(pre_days) == 0:
        return pd.DatetimeIndex([])
    valid = pre_days[labels.reindex(pre_days).notna().any(axis=1).to_numpy()]
    return valid[-window:]


def train_and_predict_model(
    feats: dict[str, pd.DataFrame],
    close_adj: pd.DataFrame,
    predict_date: pd.Timestamp,
    window: int,
    horizon: int = 1,
    tradable_mask: pd.DataFrame | None = None,
    model_type: str = "gbdt",
    logger: logging.Logger | None = None,
):
    """在最近 ``window`` 个有效标签日重训 ``gbdt`` / ``ridge`` 并预测 ``predict_date`` 截面。"""
    from model.labels import build_labels
    from model.params import DEFAULT_MODEL_PARAMS
    from model.predictor import LGBMPredictor, RidgePredictor

    labels, embargo = build_labels(
        close_adj, horizon=horizon, mode="rank", tradable_mask=tradable_mask,
    )
    tr = select_train_days(close_adj, labels, predict_date, embargo, window)
    if len(tr) < MIN_TRAIN:
        raise ValueError(f"训练段不足 {MIN_TRAIN} 日（现 {len(tr)}）")
    if logger is not None:
        logger.info("训练 %s h%d: %d 日（%s ~ %s，窗=%d）→ 预测 %s",
                    model_type, horizon, len(tr), tr[0].date(), tr[-1].date(),
                    window, predict_date.date())

    if model_type == "gbdt":
        predictor = LGBMPredictor(**DEFAULT_MODEL_PARAMS["gbdt"])
    elif model_type == "ridge":
        predictor = RidgePredictor(**DEFAULT_MODEL_PARAMS["ridge"])
    else:
        raise KeyError(f"不支持的实盘模型类型：{model_type!r}（可选 gbdt / ridge）")

    predictor.fit({k: v.loc[tr] for k, v in feats.items()}, labels.loc[tr])
    pred = predictor.predict({k: v.loc[[predict_date]] for k, v in feats.items()})
    meta = {
        "model_type": model_type,
        "n_train_days": len(tr),
        "train_begin": str(tr[0].date()),
        "train_end": str(tr[-1].date()),
        "window": window,
        "horizon": horizon,
    }
    return pred.iloc[0], meta, predictor


def blend_model_horizon_scores(
    model_preds: dict[str, list[pd.DataFrame]],
    horizons: tuple[int, ...],
    *,
    horizon_weights: list[float] | None = None,
    h1_weight: float | None = None,
    model_weights: dict[str, float] | None = None,
) -> tuple[pd.Series, str]:
    """单日多模型 × 多周期秩融合（与离线 ``weighted_rank_average`` 严格同口径）。

    - 单模型单周期：直接透传原始分数（tag = ``none``）；
    - 单模型多周期：按 ``horizon_weights`` / ``h1_weight`` / 等权 做 ``rank_average_single_day``；
    - 多模型（如 ``gbdt:0.8, ridge:0.2``）：每个模型先跨 horizon 做秩平均，再按
      ``model_weights`` 做模型间截面秩平均。
    """
    hw_list: list[float] | None = None
    if horizon_weights is not None:
        hw_list = [float(w) for w in horizon_weights]
    elif h1_weight is not None and len(horizons) > 1:
        rest = (1.0 - float(h1_weight)) / (len(horizons) - 1)
        hw_list = [float(h1_weight) if h == 1 else rest for h in horizons]

    per_model: list[pd.DataFrame] = []
    m_names: list[str] = []
    m_wts: list[float] = []
    for m_name, panels in model_preds.items():
        if len(panels) == 1:
            s_m = panels[0].iloc[0]
        else:
            s_m = rank_average_single_day(panels, weights=hw_list)
        per_model.append(s_m.to_frame().T)
        m_names.append(m_name)
        m_wts.append(float((model_weights or {}).get(m_name, 1.0)))

    if len(per_model) == 1:
        scores = per_model[0].iloc[0]
        if len(horizons) == 1:
            return scores, "none"
        tag = "+".join(f"h{h}" for h in horizons) + "_rank_avg"
        if horizon_weights is not None:
            tag += "_w" + ":".join(f"{w:g}" for w in hw_list)
        elif h1_weight is not None:
            tag += f"_h1w{float(h1_weight):g}"
        return scores, tag

    scores = rank_average_single_day(per_model, min_panels=len(per_model), weights=m_wts)
    m_tag = "+".join(f"{m}({w:g})" for m, w in zip(m_names, m_wts))
    h_tag = "+".join(f"h{h}" for h in horizons)
    if hw_list is not None:
        h_tag += "_w" + ":".join(f"{w:g}" for w in hw_list)
    return scores, f"{m_tag}__{h_tag}"


def load_prev_holdings(out_dir: Path, before: pd.Timestamp,
                       logger: logging.Logger | None = None) -> set:
    """读严格早于 ``before`` 的最近一期 ``picks_*.csv`` 作为缓冲带期初持仓。"""
    ds = before.strftime("%Y%m%d")
    cands = sorted(
        p for p in out_dir.glob("picks_*.csv")
        if p.stem.rsplit("_", 1)[-1].isdigit()
        and p.stem.rsplit("_", 1)[-1] < ds
    )
    if not cands:
        return set()
    df = pd.read_csv(cands[-1], dtype={"code": str}, index_col="code")
    if logger is not None:
        logger.info("缓冲带期初持仓 ← %s（%d 只）", cands[-1].name, len(df))
    return set(df.index.astype(str))


def apply_buffer(scores: pd.Series, tradable: pd.Series, prev: set,
                 entry: float, exit_frac: float) -> set:
    """缓冲带单期持仓（复用回测同款 ``BufferedTopFracLongOnly``）。"""
    from strategy.cross_section import BufferedTopFracLongOnly

    strat = BufferedTopFracLongOnly(entry, exit_frac)
    strat.seed_holdings(prev)
    masked = scores.where(tradable.reindex(scores.index).fillna(False))
    return set(strat.get_weights(masked).index.astype(str))


def append_history(row: dict, out_dir: Path) -> None:
    """``history.csv`` 追加一行（同 ``predict_date`` 重跑则覆盖，幂等）。"""
    p = out_dir / "history.csv"
    p.parent.mkdir(parents=True, exist_ok=True)
    if p.exists():
        old = pd.read_csv(p, dtype={"predict_date": str})
        old = old[old["predict_date"] != row["predict_date"]]
        out = pd.concat([old, pd.DataFrame([row])], ignore_index=True)
        out = out.sort_values("predict_date", ignore_index=True)
    else:
        out = pd.DataFrame([row])
    out.to_csv(p, index=False, encoding="utf-8-sig")


def atomic_or_direct_write(path: Path, write: Callable[[Path], None],
                           logger: logging.Logger | None = None) -> bool:
    """优先原子替换（tmp + os.replace），Windows 被占用时降级直接覆写。"""
    tmp = path.with_name(path.name + ".tmp")
    try:
        write(tmp)
        os.replace(tmp, path)
        return True
    except OSError:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass
    try:
        write(path)
        if logger is not None:
            logger.warning("%s 原子替换被占用阻挡，已降级为直接覆写", path.name)
        return True
    except OSError:
        return False
