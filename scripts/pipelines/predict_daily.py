"""日频增量模型预测步骤：续算 ``p2_aligned`` 8 份模型预测面板（GBDT + Ridge × h1/5/10/20）。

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
from research.factor_pool import neutralize_factor_panel, pool_exclusions  # noqa: E402
from research.focus_portfolio import (  # noqa: E402
    DEFAULT_PRED_DIR,
    P2_HORIZONS,
    P2_MODEL_WEIGHTS,
)
from research.live_scoring import DEFAULT_WINDOW, MIN_TRAIN, load_selection  # noqa: E402
from scripts.builders.registry import compute_tail_features, load_long_tables  # noqa: E402
from scripts.common.cli_common import setup_logging  # noqa: E402

log = setup_logging("predict_daily")

#: 依赖分钟线或链外离线构建、无日频在线计算路径的因子前缀
OFFLINE_ONLY_PREFIXES: tuple[str, ...] = ("fd_", "im_", "llm_", "e4_", "senti_")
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
        if name.startswith(OFFLINE_ONLY_PREFIXES):
            offline_only.append(name)
        else:
            need_online.append(name)

    n_online_ok = 0
    if need_online:
        # 仅取末尾 ONLINE_WARMUP_DAYS + 新日期数，大幅缩短每日推理耗时
        n_tail = min(len(all_tdays), ONLINE_WARMUP_DAYS + len(predict_dates))
        tail_dates = all_tdays[-n_tail:]
        tail = _load_tail_raw(tail_dates)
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

    # 统一对齐时间轴到 keep_dates（离线/分钟因子超出覆盖末日自然为 NaN）
    for name in list(feats.keys()):
        feats[name] = feats[name].reindex(keep_dates)

    log.info(
        "特征就绪 %d/%d：离线已覆盖 %d / 在线续算 %d / 离线缺尾按 NaN 延展 %d",
        len(feats), len(feature_names),
        len(feature_names) - len(need_online) - len(offline_only),
        n_online_ok, len(offline_only),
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


def _fit_predict_batch(
    model_type: str,
    feats_h: dict[str, pd.DataFrame],
    close_adj: pd.DataFrame,
    horizon: int,
    predict_dates: pd.DatetimeIndex,
    window: int,
) -> pd.DataFrame:
    """严格 PIT 训练（标签日 < earliest predict_date）并批量推理 ``predict_dates``。"""
    labels, _embargo = build_labels(
        close_adj, horizon=horizon, mode="rank", tradable_mask=None,
    )
    valid = labels.index[labels.notna().any(axis=1)]
    first_pred = pd.Timestamp(predict_dates.min())
    valid = valid[valid < first_pred]
    tr = valid[-window:]
    if len(tr) < MIN_TRAIN:
        raise ValueError(
            f"{model_type} h{horizon} 训练样本不足 {MIN_TRAIN} 日（实际 {len(tr)}）"
        )
    log.info("训练 %s h%d: %d 日（%s ~ %s）→ 预测 %d 日（%s ~ %s）",
             model_type, horizon, len(tr), tr[0].date(), tr[-1].date(),
             len(predict_dates), predict_dates[0].date(), predict_dates[-1].date())

    if model_type == "gbdt":
        predictor = LGBMPredictor(**DEFAULT_MODEL_PARAMS["gbdt"])
    elif model_type == "ridge":
        predictor = RidgePredictor(**DEFAULT_MODEL_PARAMS["ridge"])
    else:
        raise KeyError(f"不支持的模型类型：{model_type!r}")

    tr_feats = {k: v.reindex(tr) for k, v in feats_h.items()}
    predictor.fit(tr_feats, labels.loc[tr])

    pred_feats = {k: v.reindex(predict_dates) for k, v in feats_h.items()}
    pred = predictor.predict(pred_feats)
    valid_mask = existence_mask(pred_feats, close_adj, predict_dates)
    pred = pred.reindex(index=predict_dates, columns=valid_mask.columns).where(valid_mask)
    return pred.astype(np.float32)


def run_predict_daily(
    *,
    date: str | None = None,
    pred_dir: Path | str = DEFAULT_PRED_DIR,
    window: int = DEFAULT_WINDOW,
    force: bool = False,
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
    sel_by_h: dict[int, list[str]] = {}
    all_feat_names: set[str] = set()
    for h in horizons:
        names_h, _yr = load_selection(target, sdir, horizon=h, exclude=excl, logger=log)
        sel_by_h[h] = names_h
        all_feat_names.update(names_h)

    close_adj = pd.read_parquet(BASE_DIR / "close_adj.parquet")
    close_adj.index = pd.DatetimeIndex(close_adj.index).normalize()
    close_adj.columns = close_adj.columns.astype(str)
    close_adj = close_adj.loc[close_adj.index <= target]

    # 训练历史起点：覆盖 window + max(horizons) + 40 缓冲日
    train_span = window + max(horizons) + 60
    train_dates = tdays[tdays < all_missing[0]][-train_span:]
    if len(train_dates) < MIN_TRAIN:
        raise ValueError(f"历史交易日不足 {MIN_TRAIN} 日（仅 {len(train_dates)}）")

    feats_all, n_online, n_off_only = _build_hybrid_features(
        sorted(all_feat_names), train_dates, all_missing, tdays,
    )

    updated = 0
    for m, h, ds in todo_pairs:
        feats_h = {k: feats_all[k] for k in sel_by_h[h] if k in feats_all}
        pred_new = _fit_predict_batch(
            m, feats_h, close_adj, h, ds, window=window,
        )
        n_valid = int(pred_new.iloc[-1].notna().sum())
        if n_valid == 0:
            raise RuntimeError(f"{m}__h{h} 在 {ds[-1].date()} 推理结果全 NaN，中止写盘")
        _upsert_pred_rows(pdir / f"{m}__h{h}.parquet", pred_new)
        updated += 1
        log.info("写入 %s__h%d.parquet（+%d 日，末日 %s 有效 %d 股）",
                 m, h, len(ds), ds[-1].date(), n_valid)

    elapsed = time.time() - t0
    log.info("日频增量预测完成：%d 份面板更新至 %s（耗时 %.1fs）",
             updated, target.date(), elapsed)
    return {
        "target": str(target.date()),
        "updated": updated,
        "n_days": int(len(all_missing)),
        "n_online_features": n_online,
        "n_offline_only_features": n_off_only,
        "elapsed_s": round(elapsed, 1),
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="p2_aligned 日频增量模型推理（GBDT + Ridge × 4H）")
    ap.add_argument("--date", default=None, help="目标日期 YYYYMMDD，缺省 = 行情最新交易日")
    ap.add_argument("--pred-dir", default=str(DEFAULT_PRED_DIR))
    ap.add_argument("--window", type=int, default=DEFAULT_WINDOW)
    ap.add_argument("--force", action="store_true", help="即使已覆盖也强制重算目标日")
    ap.add_argument("--dry-run", action="store_true", help="仅检查缺口，不训练不写盘")
    a = ap.parse_args(argv)
    run_predict_daily(
        date=a.date, pred_dir=a.pred_dir, window=a.window,
        force=a.force, dry_run=a.dry_run,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
