"""日频增量模型预测步骤：续算 ``p2_online`` 8 份模型预测面板（GBDT + Ridge × h1/5/10/20）。

设计（2026-12-06 日频闭环）
-------------------------
此前 ``gbdt/ridge__h{1,5,10,20}.parquet`` 只由实验脚本 ``rolling_grid_alla`` 离线生成，
日更链中无任何生产者负责推进；``signal_daily`` 与 ``alla_daily_rank``（默认 panel 模式）
只能静默复用上月末旧预测截面。

本脚本在 ``base_prep`` 之后、``signal_daily`` 之前运行，实现**幂等、零历史回改的日频增量推理**：
1. 对比行情真实交易日历与 8 份预测面板末日，找出缺失交易日（已全覆盖则秒过退出）；
2. **混合特征面板构造**：
   - 历史训练窗口直接读 ``panels_neu_fundind``（回退 ``panels_neu``），与离线回测逐位同源；
   - 超出离线面板末日的新交易日，对所有可在线计算的因子族（量价 / 基本面 / 构造 / P5 /
     股东 / 事件 / SUE质押 / 两融 / 资金流 / 状态）走 ``scripts.builders.registry.compute_tail_features``
     按 ``ortho_fundind`` 口径实时计算并**仅拼接新日期行**（不改动任何历史训练行）；
   - 无日频原始源的分钟/离线因子（``fd_*`` / ``im_*`` / ``llm_*``）保留历史面板、新日期置 NaN
     （与离线回测一致：GBDT 原生处理 NaN，Ridge 按截面填充），并在日志中如实打印覆盖数。
3. 严格 PIT 训练（``valid_labels < first_missing_day``，最近 500 有效日，``tradable_labels=False``，
   参数取 ``model.params.DEFAULT_MODEL_PARAMS``），一次批量推理全部缺失日，经
   ``existence_mask`` 掩码后**仅 upsert 新日期行**写入 8 份 parquet（老行逐位不变）。

用法::

    python -m scripts.pipelines.predict_daily                      # 增量补齐到行情最新交易日
    python -m scripts.pipelines.predict_daily --date 20261204
    python -m scripts.pipelines.predict_daily --force --date 20261204
    python -m scripts.pipelines.predict_daily --dry-run
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config import Config  # noqa: E402
from data.atomic_io import (  # noqa: E402
    parquet_last_timestamp,
    parquet_unique_dates,
    write_parquet_atomic,
)
from data.cache import DataCache  # noqa: E402
from data.industry import IndustryClassification  # noqa: E402
from data.offline import OfflineQuietDataSource  # noqa: E402
from model.labels import build_labels  # noqa: E402
from model.params import DEFAULT_MODEL_PARAMS  # noqa: E402
from model.predictor import LGBMPredictor, RidgePredictor  # noqa: E402
from research.alla_common import (  # noqa: E402
    BASE_DIR,
    FUNDAMENTAL_FAMILY_SETS,
    FUNDIND_SUBDIR,
    existence_mask,
    layer_panel_file,
)
from research.factor_pool import (  # noqa: E402
    is_offline_only,
    neutralize_factor_panel,
    pool_exclusions,
)
from research.focus_portfolio import (  # noqa: E402
    DEFAULT_PRED_DIR,
    P2_HORIZONS,
    P2_MODEL_WEIGHTS,
)
from research.live_scoring import (  # noqa: E402
    DEFAULT_WINDOW,
    MIN_TRAIN,
    load_selection,
)
from research.live_scoring import (
    select_train_days as _select_train_days,
)
from scripts.builders.registry import compute_tail_features, load_long_tables  # noqa: E402
from scripts.common.cli_common import setup_logging  # noqa: E402

log = setup_logging("predict_daily")

#: 在线计算新日期特征时的最小滚动预热交易日数（覆盖 252d / 60d 窗口 + 缓冲）
ONLINE_WARMUP_DAYS = 320


def _pred_subdir(pred_dir: Path) -> Path:
    return pred_dir / "pred" if (pred_dir / "pred").is_dir() else pred_dir


def _selection_subdir(pred_dir: Path) -> Path:
    if (pred_dir / "selection").is_dir():
        return pred_dir / "selection"
    return pred_dir.parent / "selection"


def _missing_dates_map(
    pdir: Path,
    tdays: pd.DatetimeIndex,
    models: tuple[str, ...],
    horizons: tuple[int, ...],
    *,
    force_date: pd.Timestamp | None = None,
) -> dict[tuple[str, int], pd.DatetimeIndex]:
    out: dict[tuple[str, int], pd.DatetimeIndex] = {}
    for m in models:
        for h in horizons:
            fp = pdir / f"{m}__h{h}.parquet"
            if force_date is not None:
                out[(m, h)] = pd.DatetimeIndex([force_date])
                continue
            last = parquet_last_timestamp(fp)
            if last is None:
                out[(m, h)] = pd.DatetimeIndex([tdays[-1]])
            else:
                out[(m, h)] = tdays[tdays > last]
    return out


def _load_tail_raw(tail_dates: pd.DatetimeIndex) -> dict:
    """加载最近 N 日原始行情 + 后复权价 + 行业，供在线特征扩展。"""
    cache_root = Path(str(Config.cache()["root"]))
    daily = pd.read_parquet(cache_root / "daily_all_a.parquet")
    daily.index = daily.index.set_levels(daily.index.levels[0].normalize(), level=0)
    d = daily[daily.index.get_level_values(0).isin(tail_dates)].reset_index()
    d["date"] = d["date"].dt.normalize()

    def _piv(col: str) -> pd.DataFrame:
        return d.pivot(index="date", columns="code", values=col).sort_index()

    o, hi, lo, c = _piv("open"), _piv("high"), _piv("low"), _piv("close")
    v, amt = _piv("volume"), _piv("amount")
    raw_close = c.copy()

    bf = pd.read_parquet(cache_root / "backward_factor.parquet")
    bf = bf[[x for x in c.columns if x in bf.columns]]
    f = bf.reindex(index=c.index, columns=c.columns).ffill()
    for pnl in (o, hi, lo, c):
        pnl[:] = pnl.values * f.values
    vwap = ((amt / v).replace([np.inf, -np.inf], np.nan) * f).astype(np.float32)

    ind_p = BASE_DIR / "industry.parquet"
    if ind_p.exists():
        industry = pd.read_parquet(ind_p).reindex(index=c.index, columns=c.columns)
    else:
        cache = DataCache(OfflineQuietDataSource())
        industry = IndustryClassification(cache, level=1).get_industry_panel(
            list(c.columns), c.index
        )

    px = {
        k: df.astype(np.float32)
        for k, df in (
            ("open", o), ("high", hi), ("low", lo), ("close", c),
            ("volume", v), ("amount", amt), ("vwap", vwap),
        )
    }
    return {
        "px": px,
        "close_adj": px["close"],
        "close_raw": raw_close,
        "bwd": f,
        "industry": industry,
    }


def _load_offline_feature(name: str, keep_dates: pd.DatetimeIndex) -> pd.DataFrame | None:
    """从因子库中性化层读取历史面板（优先 ``panels_neu_fundind``，回退 ``panels_neu``）。"""
    p = layer_panel_file(name, FUNDIND_SUBDIR)
    if not p.exists():
        p = layer_panel_file(name, "panels_neu")
    if not p.exists():
        return None
    df = pd.read_parquet(p)
    df.index = pd.DatetimeIndex(df.index).normalize()
    df.columns = df.columns.astype(str)
    sub = df.loc[df.index.isin(keep_dates)]
    return sub.astype(np.float32)


def _build_hybrid_features(
    feature_names: list[str],
    train_dates: pd.DatetimeIndex,
    predict_dates: pd.DatetimeIndex,
    all_tdays: pd.DatetimeIndex,
    *,
    columns: pd.Index | None = None,
) -> tuple[dict[str, pd.DataFrame], int, int]:
    """构造「历史读离线中性化面板 + 新日期在线增量续算」的混合特征字典。

    历史行（``<= offline_last``）逐位沿用离线因子库面板，确保训练样本与离线回测一致；
    超出离线末日的新交易日由 ``compute_tail_features`` 按 ``ortho_fundind`` 实时算出并拼接。
    """
    keep_dates = pd.DatetimeIndex(sorted(set(train_dates) | set(predict_dates)))
    last_pred = predict_dates.max()

    feats: dict[str, pd.DataFrame] = {}
    offline_last_by_name: dict[str, pd.Timestamp] = {}
    need_online: list[str] = []
    offline_only: list[str] = []

    for name in feature_names:
        off = _load_offline_feature(name, keep_dates)
        if off is not None and not off.empty:
            feats[name] = off
            off_last = pd.Timestamp(off.index.max())
            offline_last_by_name[name] = off_last
            if off_last >= last_pred:
                continue
        if is_offline_only(name):
            offline_only.append(name)
        else:
            need_online.append(name)

    n_online_ok = 0
    if need_online:
        # 仅取末尾 ONLINE_WARMUP_DAYS + 新日期数，大幅缩短每日推理耗时
        n_tail = min(len(all_tdays), ONLINE_WARMUP_DAYS + len(predict_dates))
        tail_dates = all_tdays[-n_tail:]
        tail = _load_tail_raw(tail_dates)
        # 仅需为离线末日之后的新日期算 O(N²) 日线 FD 矩阵（其余窗口行无需输出，提速 ~200×）
        if offline_last_by_name:
            min_cut = min(offline_last_by_name.values())
            tail["tail_new_days"] = max(len(predict_dates), int((tail_dates > min_cut).sum())) + 2
        else:
            tail["tail_new_days"] = len(predict_dates) + 2
        mktcap = pd.read_parquet(BASE_DIR / "market_cap.parquet").reindex(
            index=tail["close_raw"].index, columns=tail["close_raw"].columns
        )
        industry = tail.get("industry")
        fam_set = set(FUNDAMENTAL_FAMILY_SETS)

        def _preproc(p: pd.DataFrame, fname: str) -> pd.DataFrame:
            # 截面中性化逐日独立：仅对离线末日之后的新日期做 OLS/zscore，
            # 省去对 320 天历史预热段的冗余中性化（与全段中性化后切片逐位等价）。
            cutoff = offline_last_by_name.get(fname)
            if cutoff is not None and len(p):
                p_idx = pd.DatetimeIndex(p.index).normalize()
                sub = p.loc[p_idx > cutoff]
                if sub.empty:
                    return sub.astype(np.float32)
                sub_idx = pd.DatetimeIndex(sub.index).normalize()
                return neutralize_factor_panel(
                    sub, name=fname,
                    market_cap=mktcap.reindex(sub_idx),
                    industry=(industry.reindex(sub_idx) if industry is not None else None),
                    industry_only=(fname in fam_set),
                )
            return neutralize_factor_panel(
                p, name=fname, market_cap=mktcap, industry=industry,
                industry_only=(fname in fam_set),
            )

        log.info("在线续算 %d 个特征（尾部 %d 日，仅拼接离线末日之后的新日期）...",
                 len(need_online), len(tail_dates))
        long_tables = load_long_tables(["balance"])
        online_panels = compute_tail_features(
            need_online, tail, preprocess=_preproc, long_tables=long_tables,
        )
        for name in need_online:
            on_df = online_panels[name].astype(np.float32)
            on_df.index = pd.DatetimeIndex(on_df.index).normalize()
            on_df.columns = on_df.columns.astype(str)
            if name in feats and not feats[name].empty:
                old = feats[name]
                old_last = pd.Timestamp(old.index.max())
                add = on_df.loc[on_df.index > old_last]
                if not add.empty:
                    combined = pd.concat([old, add]).sort_index()
                    combined = combined[~combined.index.duplicated(keep="last")]
                    feats[name] = combined.astype(np.float32)
            else:
                feats[name] = on_df
            n_online_ok += 1

    # 统一对齐时间轴与股票列到 (keep_dates, close_adj.columns)，与离线 rolling_grid_alla 逐位同口径
    for name in list(feats.keys()):
        if columns is not None:
            feats[name] = feats[name].reindex(index=keep_dates, columns=columns)
        else:
            feats[name] = feats[name].reindex(keep_dates)

    log.info(
        "特征就绪 %d/%d：离线已覆盖 %d / 在线续算 %d / 离线缺尾按 NaN 延展 %d",
        len(feats), len(feature_names),
        len(feature_names) - len(need_online) - len(offline_only),
        n_online_ok, len(offline_only),
    )
    if offline_only:
        log.warning(
            "以下 %d 个无在线路径特征超出离线末日，预测期按全 NaN 延展（建议以 --online-only 重筛重训）：%s",
            len(offline_only), offline_only[:10],
        )
    return feats, n_online_ok, len(offline_only)


def _upsert_pred_rows(path: Path, new_rows: pd.DataFrame) -> Path:
    """把新预测日期行原子并入既有预测面板（仅覆盖/追加新日期，老行逐位不变）。"""
    new_rows = new_rows.astype(np.float32)
    new_rows.index = pd.DatetimeIndex(new_rows.index).normalize()
    new_rows.columns = new_rows.columns.astype(str)
    if path.exists():
        old = pd.read_parquet(path)
        old.index = pd.DatetimeIndex(old.index).normalize()
        old.columns = old.columns.astype(str)
        old = old.drop(index=new_rows.index, errors="ignore")
        out = pd.concat([old, new_rows]).sort_index().astype(np.float32)
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        out = new_rows.sort_index().astype(np.float32)
    write_parquet_atomic(out, path)
    return path


def _quarter_anchor(ts: pd.Timestamp) -> tuple[str, pd.Timestamp]:
    """返回自然季度标签与季度首日（严格 PIT：该季度模型仅使用 ``< q_start`` 样本训练）。"""
    t = pd.Timestamp(ts)
    q = (t.month - 1) // 3 + 1
    q_start = pd.Timestamp(year=t.year, month=(q - 1) * 3 + 1, day=1)
    return f"{t.year}Q{q}", q_start


def _fold_anchor(ts: pd.Timestamp, horizon: int) -> tuple[str, pd.Timestamp]:
    """按视野返回重训折锚点：``h>=10`` 半年度（对齐离线 N_FOLDS_LONG=2），``h<10`` 自然季。"""
    t = pd.Timestamp(ts)
    if int(horizon) >= 10:
        half = 1 if t.month <= 6 else 2
        h_start = pd.Timestamp(year=t.year, month=1 if half == 1 else 7, day=1)
        return f"{t.year}H{half}", h_start
    return _quarter_anchor(t)


def _model_cache_path(
    model_dir: Path,
    qtag: str,
    model_type: str,
    horizon: int,
    window: int,
    feat_names: list[str],
) -> Path:
    sig_obj = {
        "feats": sorted(feat_names),
        "params": DEFAULT_MODEL_PARAMS.get(model_type, {}),
        "window": int(window),
        "embargo": int(horizon),
    }
    h10 = hashlib.sha1(
        json.dumps(sig_obj, sort_keys=True, ensure_ascii=False).encode("utf-8")
    ).hexdigest()[:10]
    return model_dir / f"{qtag}_{model_type}_h{horizon}_{h10}.pkl"


def _save_model_atomic(path: Path, predictor) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("wb") as fh:
        pickle.dump(predictor, fh, protocol=pickle.HIGHEST_PROTOCOL)
    os.replace(tmp, path)


def _fit_or_load_predictor(
    model_type: str,
    feats_h: dict[str, pd.DataFrame],
    close_adj: pd.DataFrame,
    horizon: int,
    qtag: str,
    q_start: pd.Timestamp,
    window: int,
    cache_path: Path,
    *,
    refit: bool = False,
):
    """季度模型缓存：同季度直接加载 .pkl 推理，不再每日重训。"""
    if not refit and cache_path.exists():
        with cache_path.open("rb") as fh:
            predictor = pickle.load(fh)
        log.info("命中季度模型缓存 %s（跳过重训）", cache_path.name)
        return predictor, True

    labels, embargo = build_labels(
        close_adj, horizon=horizon, mode="rank", tradable_mask=None,
    )
    tr = _select_train_days(close_adj, labels, q_start, embargo, window)
    if len(tr) < MIN_TRAIN:
        raise ValueError(
            f"{model_type} h{horizon} 训练样本不足 {MIN_TRAIN} 日（实际 {len(tr)}）"
        )
    log.info("折训练 %s %s h%d（embargo=%d）: %d 日（%s ~ %s）→ 缓存 %s",
             qtag, model_type, horizon, embargo, len(tr), tr[0].date(), tr[-1].date(), cache_path.name)

    if model_type == "gbdt":
        predictor = LGBMPredictor(**DEFAULT_MODEL_PARAMS["gbdt"])
    elif model_type == "ridge":
        predictor = RidgePredictor(**DEFAULT_MODEL_PARAMS["ridge"])
    else:
        raise KeyError(f"不支持的模型类型：{model_type!r}")

    tr_feats = {k: v.reindex(tr) for k, v in feats_h.items()}
    predictor.fit(tr_feats, labels.loc[tr])
    _save_model_atomic(cache_path, predictor)
    return predictor, False


def _fit_predict_batch(
    model_type: str,
    feats_h: dict[str, pd.DataFrame],
    close_adj: pd.DataFrame,
    horizon: int,
    predict_dates: pd.DatetimeIndex,
    window: int,
    *,
    model_dir: Path | None = None,
    refit: bool = False,
) -> tuple[pd.DataFrame, int]:
    """按折锚点复用/训练模型（严格 PIT：标签日 < fold_start 且扣 embargo），并批量推理 ``predict_dates``。"""
    by_q: dict[tuple[str, pd.Timestamp], list[pd.Timestamp]] = {}
    for d in predict_dates:
        qa = _fold_anchor(pd.Timestamp(d), horizon)
        by_q.setdefault(qa, []).append(pd.Timestamp(d))

    parts: list[pd.DataFrame] = []
    n_hits = 0
    feat_names = sorted(feats_h.keys())
    for (qtag, q_start), q_dates_list in sorted(by_q.items(), key=lambda x: x[0][1]):
        q_dates = pd.DatetimeIndex(sorted(q_dates_list))
        if model_dir is not None:
            cpath = _model_cache_path(model_dir, qtag, model_type, horizon, window, feat_names)
            predictor, hit = _fit_or_load_predictor(
                model_type, feats_h, close_adj, horizon, qtag, q_start, window, cpath, refit=refit,
            )
            if hit:
                n_hits += 1
        else:
            labels, embargo = build_labels(
                close_adj, horizon=horizon, mode="rank", tradable_mask=None,
            )
            tr = _select_train_days(close_adj, labels, q_start, embargo, window)
            if len(tr) < MIN_TRAIN:
                raise ValueError(f"{model_type} h{horizon} 训练样本不足 {MIN_TRAIN} 日（实际 {len(tr)}）")
            predictor = (
                LGBMPredictor(**DEFAULT_MODEL_PARAMS["gbdt"])
                if model_type == "gbdt"
                else RidgePredictor(**DEFAULT_MODEL_PARAMS["ridge"])
            )
            predictor.fit({k: v.reindex(tr) for k, v in feats_h.items()}, labels.loc[tr])

        pred_feats = {k: v.reindex(q_dates) for k, v in feats_h.items()}
        pred = predictor.predict(pred_feats)
        valid_mask = existence_mask(pred_feats, close_adj, q_dates)
        parts.append(pred.reindex(index=q_dates, columns=valid_mask.columns).where(valid_mask))

    out = pd.concat(parts, axis=0).sort_index() if len(parts) > 1 else parts[0]
    return out.astype(np.float32), n_hits


def run_predict_daily(
    *,
    date: str | None = None,
    pred_dir: Path | str = DEFAULT_PRED_DIR,
    window: int = DEFAULT_WINDOW,
    force: bool = False,
    refit: bool = False,
    dry_run: bool = False,
) -> dict:
    t0 = time.time()
    root = Path(pred_dir)
    pdir = _pred_subdir(root)
    sdir = _selection_subdir(root)
    models = tuple(P2_MODEL_WEIGHTS.keys())
    horizons = tuple(P2_HORIZONS)

    asof = pd.Timestamp(date) if date else None
    daily_fp = Path(str(Config.cache()["root"])) / "daily_all_a.parquet"
    tdays = parquet_unique_dates(daily_fp, asof=asof)
    if len(tdays) == 0:
        raise ValueError("daily_all_a.parquet 无可用交易日")
    target = pd.Timestamp(tdays[-1])

    missing_map = _missing_dates_map(
        pdir, tdays, models, horizons, force_date=(target if force else None),
    )
    todo_pairs = [(m, h, ds) for (m, h), ds in missing_map.items() if len(ds)]
    if not todo_pairs:
        log.info("8 份模型预测面板已全部覆盖至 %s，跳过日频推理", target.date())
        return {"target": str(target.date()), "updated": 0, "skipped": True}

    all_missing = pd.DatetimeIndex(sorted({d for _, _, ds in todo_pairs for d in ds}))
    log.info("待增量推理 %d 份面板，涉及 %d 个交易日（%s ~ %s）",
             len(todo_pairs), len(all_missing), all_missing[0].date(), all_missing[-1].date())
    if dry_run:
        for m, h, ds in todo_pairs:
            log.info("[dry-run] %s__h%d 将补充 %d 日：%s .. %s",
                     m, h, len(ds), ds[0].date(), ds[-1].date())
        return {"target": str(target.date()), "updated": 0, "dry_run": True}

    excl = tuple(sorted(pool_exclusions()))
    missing_years = sorted({pd.Timestamp(d).year for d in all_missing})
    sel_by_yr_h: dict[tuple[int, int], list[str]] = {}
    all_feat_names: set[str] = set()
    for yr in missing_years:
        yr_ts = max(pd.Timestamp(d) for d in all_missing if pd.Timestamp(d).year == yr)
        for h in horizons:
            names_h, _yr = load_selection(yr_ts, sdir, horizon=h, exclude=excl, logger=log)
            sel_by_yr_h[(yr, h)] = names_h
            all_feat_names.update(names_h)

    close_adj = pd.read_parquet(BASE_DIR / "close_adj.parquet")
    close_adj.index = pd.DatetimeIndex(close_adj.index).normalize()
    close_adj.columns = close_adj.columns.astype(str)
    close_adj = close_adj.loc[close_adj.index <= target]

    model_dir = root / "models" if (root / "pred").is_dir() else root.parent / "models"
    # 若全部待预测 (模型, 周期, 年份, 折) 均已命中模型缓存，则跳过加载多年历史训练特征
    need_train = refit
    if not need_train:
        for m, h, ds in todo_pairs:
            for d in ds:
                ts_d = pd.Timestamp(d)
                qt = _fold_anchor(ts_d, h)[0]
                cp = _model_cache_path(model_dir, qt, m, h, window, sel_by_yr_h[(ts_d.year, h)])
                if not cp.exists():
                    need_train = True
                    break
            if need_train:
                break

    if need_train:
        # 训练历史起点：覆盖 window + max(horizons) + 60 缓冲日
        train_span = window + max(horizons) + 60
        earliest_q_start = min(
            _fold_anchor(pd.Timestamp(d), h)[1]
            for _, h, ds in todo_pairs for d in ds
        )
        train_dates = tdays[tdays < earliest_q_start][-train_span:]
        if len(train_dates) < MIN_TRAIN:
            raise ValueError(f"历史交易日不足 {MIN_TRAIN} 日（仅 {len(train_dates)}）")
    else:
        log.info("全部季度模型缓存已就绪，仅加载预测日特征（跳过多年训练面板）")
        train_dates = pd.DatetimeIndex([])

    feats_all, n_online, n_off_only = _build_hybrid_features(
        sorted(all_feat_names), train_dates, all_missing, tdays,
        columns=close_adj.columns,
    )

    updated = 0
    cache_hits = 0
    for m, h, ds in todo_pairs:
        parts_new: list[pd.DataFrame] = []
        for yr in sorted({pd.Timestamp(d).year for d in ds}):
            ds_yr = pd.DatetimeIndex([d for d in ds if pd.Timestamp(d).year == yr])
            feats_h = {k: feats_all[k] for k in sel_by_yr_h[(yr, h)] if k in feats_all}
            part, hits = _fit_predict_batch(
                m, feats_h, close_adj, h, ds_yr, window=window,
                model_dir=model_dir, refit=refit,
            )
            cache_hits += hits
            parts_new.append(part)
        pred_new = pd.concat(parts_new).sort_index()
        n_valid = int(pred_new.iloc[-1].notna().sum())
        if n_valid == 0:
            raise RuntimeError(f"{m}__h{h} 在 {ds[-1].date()} 推理结果全 NaN，中止写盘")
        _upsert_pred_rows(pdir / f"{m}__h{h}.parquet", pred_new)
        updated += 1
        log.info("写入 %s__h%d.parquet（+%d 日，末日 %s 有效 %d 股）",
                 m, h, len(ds), ds[-1].date(), n_valid)

    elapsed = time.time() - t0
    log.info("日频增量预测完成：%d 份面板更新至 %s（季度缓存命中 %d，耗时 %.1fs）",
             updated, target.date(), cache_hits, elapsed)
    return {
        "target": str(target.date()),
        "updated": updated,
        "cache_hits": cache_hits,
        "n_days": int(len(all_missing)),
        "n_online_features": n_online,
        "n_offline_only_features": n_off_only,
        "elapsed_s": round(elapsed, 1),
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="p2_online 日频增量模型推理（GBDT + Ridge × 4H，按季度/半年度缓存模型）")
    ap.add_argument("--date", default=None, help="目标日期 YYYYMMDD，缺省 = 行情最新交易日")
    ap.add_argument("--pred-dir", default=str(DEFAULT_PRED_DIR))
    ap.add_argument("--window", type=int, default=DEFAULT_WINDOW)
    ap.add_argument("--force", action="store_true", help="即使已覆盖也强制重算目标日")
    ap.add_argument("--refit", action="store_true", help="忽略季度模型缓存，强制重新训练")
    ap.add_argument("--dry-run", action="store_true", help="仅检查缺口，不训练不写盘")
    a = ap.parse_args(argv)
    run_predict_daily(
        date=a.date, pred_dir=a.pred_dir, window=a.window,
        force=a.force, refit=a.refit, dry_run=a.dry_run,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
