"""全A滚动模型每日选股排名 —— 生产出榜编排 CLI（精简薄入口）。

核心计算已下沉库层，本脚本只做参数/预设解析与流程编排：
- 特征面板与中性化：``research.factor_pool`` + ``scripts.builders.registry``
- 多模型/多周期推理与融合：``research.live_scoring``（支持 ``p2_aligned`` 的 ``GBDT 80% ⊕ Ridge 20%``）
- 排名/行业聚合/因子释义与 SHAP 归因：``research.daily_rank_explain``
- 可交易性与状态表守卫：``data.tradability`` + ``data.status_guard``

用法::

    python -m scripts.pipelines.alla_daily_rank --skip-update                # 定版 dingban (p2_aligned)
    python -m scripts.pipelines.alla_daily_rank --preset focus --skip-update # 集中档 (GBDT 80% + Ridge 20%)
    python -m scripts.pipelines.alla_daily_rank --date 20261120 --skip-update
"""
from __future__ import annotations

import argparse
import inspect
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from data.tradability import signal_day_tradable  # noqa: E402, F401
from research.daily_rank_explain import (  # noqa: E402, F401
    FACTOR_GLOSSARY,
    build_deliverable,
    build_industry_table,
    build_industry_table_l1,
    build_ranking,
    explain_features,
    explain_stocks,
    factor_family,
    industry_series,
    lookup_glossary,
    merge_industry_tables,
)
from research.factor_pool import (  # noqa: E402
    neutralize_factor_panel as _neutralize_factor_panel,
    pool_exclusions as _pool_exclusions,
)
from research.live_scoring import (  # noqa: E402
    DEFAULT_WINDOW,
    MIN_TRAIN,
    append_history as _append_history,
    apply_buffer,
    atomic_or_direct_write as _atomic_or_direct,
    blend_model_horizon_scores,
    load_panel_pred as _load_panel_pred,
    load_prev_holdings as _load_prev_holdings,
    load_selection as _load_selection,
    train_and_predict_model,
)
from scripts.builders.registry import (  # noqa: E402, F401
    ALPHA_PREFIXES as _ALPHA_PREFIXES,
    CONSTRUCTED_KEYS as _CONSTRUCTED_KEYS,
    HOLDER_NUM_KEYS as _HOLDER_NUM_KEYS,
    HOLDER_TOP_KEYS as _HOLDER_TOP_KEYS,
    P5_KEYS as _P5_KEYS,
    PLEDGE_KEYS as _PLEDGE_KEYS,
    compute_tail_features,
    load_long_tables as _load_long_tables,
)
from scripts.common.cli_common import setup_logging  # noqa: E402

log = setup_logging("alla_daily_rank")

# ---------------------------------------------------------------------------
# 常量与预设（单一真源对齐 rolling_grid_alla & config/factor_pool.yaml）
# ---------------------------------------------------------------------------
HORIZON = 1
HORIZONS: tuple[int, ...] = (1, 5)
EXCLUDE_FEATURES: tuple[str, ...] = tuple(sorted(_pool_exclusions()))
DEFAULT_TRADABLE_LABELS = False
WARMUP = 260
TAIL_BUFFER = 40
DEFAULT_FRAC = 0.10
DEFAULT_PREPROC = "ortho"

SELECTION_DIR = ROOT / "reports" / "alla_rolling" / "selection"
ORTHO_SELECTION_DIR = ROOT / "reports" / "alla_rolling_ortho" / "selection"
FUNDIND_SELECTION_DIR = ROOT / "reports" / "alla_rolling_ortho920fundind" / "selection"
FUNDIND_SELECTION_DIR_NEW = ROOT / "reports" / "alla_rolling_ab_f50" / "selection"
P2_SELECTION_DIR = ROOT / "reports" / "alla_rolling_p2_aligned" / "selection"
OUT_DIR = ROOT / "reports" / "alla_daily"
MARKET_FEATURE_INDICES: tuple[str, ...] = ("000001_SH", "399317_SZ")
TASK_NAME = "YuriQuant AllaDailyRank"

PRESETS: dict[str, dict] = {
    "legacy": {},
    # 2026-12-04 升级 p2_aligned：训练对齐选特征 + GBDT 80% ⊕ Ridge 20% (2:1:1:2)
    # ⊕ 干净慢信号 s0.5（无 limit_pos/ln_mktcap、100% st=1 合并财报、tradable_labels=False）
    "dingban": {
        "preproc": "ortho_fundind",
        "horizons": (1, 5, 10, 20),
        "horizon_weights": (2.0, 1.0, 1.0, 2.0),
        "models": ("gbdt", "ridge"),
        "model_weights": (0.8, 0.2),
        "slow_blend": 0.5,
        "slow_panels_subdir": "panels_neu",
        "selection_dir": P2_SELECTION_DIR,
        "out_tag": "_defv",
        "buffer_entry": 0.15,
        "buffer_exit": 0.40,
        "tradable_labels": False,
    },
    # 集中档出榜预设（供 solo_live.py 消费：纯 p2_g80r20 异构快信号，门控与市值旋钮由 solo_live 施加）
    "focus": {
        "preproc": "ortho_fundind",
        "horizons": (1, 5, 10, 20),
        "horizon_weights": (2.0, 1.0, 1.0, 2.0),
        "models": ("gbdt", "ridge"),
        "model_weights": (0.8, 0.2),
        "slow_blend": 0.0,
        "selection_dir": P2_SELECTION_DIR,
        "out_tag": "_solo",
        "tradable_labels": False,
    },
    "dingban_f50": {
        "preproc": "ortho_fundind",
        "horizons": (1, 5, 10, 20),
        "slow_blend": 0.5,
        "slow_panels_subdir": "panels_neu",
        "selection_dir": FUNDIND_SELECTION_DIR_NEW,
        "out_tag": "_defv_f50",
        "buffer_entry": 0.15,
        "buffer_exit": 0.40,
        "tradable_labels": True,
    },
    "rank_short": {
        "preproc": "ortho_fundind",
        "horizons": (1,),
        "slow_blend": 0.0,
        "selection_dir": P2_SELECTION_DIR,
        "out_tag": "_short",
        "buffer_entry": 0.15,
        "buffer_exit": 0.40,
        "tradable_labels": False,
    },
    "rank_mid": {
        "preproc": "ortho_fundind",
        "horizons": (10, 20),
        "slow_blend": 0.0,
        "selection_dir": P2_SELECTION_DIR,
        "out_tag": "_mid",
        "buffer_entry": 0.15,
        "buffer_exit": 0.40,
        "tradable_labels": False,
    },
    "v1w2-cheap": {
        "preproc": "ortho_fundind",
        "horizons": (1, 5, 10, 20),
        "slow_blend": 0.5,
        "slow_panels_subdir": "panels_neu",
        "selection_dir": FUNDIND_SELECTION_DIR,
        "out_tag": "_v1w2",
        "buffer_entry": 0.08,
        "buffer_exit": 0.40,
        "h1_weight": 0.125,
        "tradable_labels": True,
    },
}


# ---------------------------------------------------------------------------
# 面板预处理与兼容薄封装
# ---------------------------------------------------------------------------
def attach_file_log(template: str) -> Path:
    from datetime import datetime

    path = Path(str(template).format(date=datetime.now().strftime("%Y%m%d")))
    if not path.is_absolute():
        path = ROOT / path
    path.parent.mkdir(parents=True, exist_ok=True)
    setup_logging("alla_daily_rank", file=path)
    log.info("日志落盘 → %s", path)
    return path


def tail_n_days(window: int) -> int:
    return window + WARMUP + HORIZON + TAIL_BUFFER


_PANEL_TRANSFORM = None


def set_panel_transform(fn) -> None:
    global _PANEL_TRANSFORM
    if fn is None:
        _PANEL_TRANSFORM = None
        return
    try:
        n_params = len(inspect.signature(fn).parameters)
    except (TypeError, ValueError):
        n_params = 2
    if n_params == 1:
        def _one_arg(p: pd.DataFrame, name: str | None = None) -> pd.DataFrame:
            return fn(p)
        _PANEL_TRANSFORM = _one_arg
    else:
        _PANEL_TRANSFORM = fn


def make_ortho_transform(market_cap_panel: pd.DataFrame,
                         industry_panel: pd.DataFrame | None):
    def _transform(p: pd.DataFrame,
                   name: str | None = None) -> pd.DataFrame:  # noqa: ARG001
        return _neutralize_factor_panel(
            p, market_cap=market_cap_panel, industry=industry_panel,
            industry_only=False,
        )
    return _transform


def make_ortho_fundind_transform(market_cap_panel: pd.DataFrame,
                                 industry_panel: pd.DataFrame | None,
                                 family_names):
    fam = set(family_names)

    def _transform(p: pd.DataFrame,
                   name: str | None = None) -> pd.DataFrame:
        return _neutralize_factor_panel(
            p, name=name, market_cap=market_cap_panel, industry=industry_panel,
            industry_only=(name is not None and name in fam),
        )
    return _transform


def preprocess_panel(p: pd.DataFrame, name: str | None = None) -> pd.DataFrame:
    if _PANEL_TRANSFORM is not None:
        return _PANEL_TRANSFORM(p, name)
    from factor.preprocessing import standardize_zscore

    p = p.astype(np.float32).replace([np.inf, -np.inf], np.nan)
    return standardize_zscore(p).clip(-10.0, 10.0).astype(np.float32)


def load_selection(predict_date: pd.Timestamp,
                   sel_dir: Path | None = None,
                   horizon: int = HORIZON,
                   exclude: tuple[str, ...] = ()) -> tuple[list[str], int]:
    return _load_selection(
        predict_date, sel_dir or SELECTION_DIR,
        horizon=horizon, exclude=exclude, logger=log,
    )


def load_panel_pred(pred_dir: Path, predict_date: pd.Timestamp,
                    h: int, model_type: str = "gbdt") -> tuple[pd.Series, dict]:
    return _load_panel_pred(pred_dir, predict_date, h, model_type=model_type, logger=log)


def _rank_average_single_day(panels: list[pd.DataFrame],
                             min_panels: int = 2,
                             weights: list[float] | None = None) -> pd.Series:
    from stats.rank_average import rank_average_single_day

    return rank_average_single_day(panels, min_panels=min_panels, weights=weights)


def train_and_predict(feats: dict, close_adj: pd.DataFrame,
                      predict_date: pd.Timestamp, window: int,
                      horizon: int = HORIZON,
                      tradable_mask: pd.DataFrame | None = None,
                      model_type: str = "gbdt"):
    return train_and_predict_model(
        feats, close_adj, predict_date, window,
        horizon=horizon, tradable_mask=tradable_mask,
        model_type=model_type, logger=log,
    )


def load_prev_holdings(out_dir: Path, before: pd.Timestamp) -> set:
    return _load_prev_holdings(out_dir, before, logger=log)


def append_history(row: dict, out_dir: Path | None = None) -> None:
    _append_history(row, out_dir or OUT_DIR)


# ---------------------------------------------------------------------------
# 数据加载与 IO
# ---------------------------------------------------------------------------
def load_stock_names(codes: pd.Index, cache_root: str | None = None) -> pd.Series:
    from config import Config

    root = Path(cache_root or str(Config.cache()["root"]))
    p = root / "code_info.parquet"
    df = pd.read_parquet(p) if p.exists() else None
    if (df is None or df.empty) and not p.exists():
        try:
            from data.cache import DataCache
            from data.datasource import create_datasource
            df = DataCache(create_datasource()).get_code_info()
        except Exception as e:  # noqa: BLE001
            log.warning("股票名称不可用: %s", str(e)[:80])
    if df is None or df.empty or "symbol" not in getattr(df, "columns", []):
        return pd.Series("", index=codes, dtype=object)
    names = df["symbol"].astype(str)
    names.index = df.index.astype(str)
    return names.reindex(codes).fillna("")


def load_industry_names(cache_root: str | None = None, level: int = 1) -> pd.Series:
    from config import Config

    p = Path(cache_root or str(Config.cache()["root"])) / f"industry_classification_level{level}.parquet"
    if not p.exists():
        return pd.Series(dtype=object)
    df = pd.read_parquet(p)
    if "industry_code" not in df.columns or "industry_name" not in df.columns:
        return pd.Series(dtype=object)
    return df.drop_duplicates("industry_code").set_index("industry_code")["industry_name"].astype(str)


def run_data_update(max_attempts: int = 3) -> None:
    from config import Config

    cmd = [sys.executable, "-m", "scripts.ingest.update_data", "--pool", "all_a", "--no-minute"]
    timeout_s = int(Config.get().get("fetch", {}).get("update_total_timeout_s", 1800))
    log_path = ROOT / "logs" / "update_data_task.log"
    for attempt in range(1, max_attempts + 1):
        log.info("数据更新(%d/%d, 预算 %ds): %s", attempt, max_attempts, timeout_s, " ".join(cmd))
        try:
            with log_path.open("ab") as errf:
                errf.write(f"\n===== {time.strftime('%Y-%m-%d %H:%M:%S')} attempt {attempt} =====\n".encode())
                errf.flush()
                proc = subprocess.run(cmd, cwd=ROOT, timeout=timeout_s, stderr=errf)
        except subprocess.TimeoutExpired:
            log.warning("数据更新超过 %ds 预算；改用已推进缓存继续出榜", timeout_s)
            return
        if proc.returncode == 0:
            return
        log.warning("数据更新失败（exit=%d，详见 %s）", proc.returncode, log_path)
        if attempt < max_attempts:
            time.sleep(60)
    log.warning("数据更新连续 %d 次失败；改用现有缓存继续出榜", max_attempts)


def load_tail(predict_date: pd.Timestamp | None, n_days: int) -> dict:
    from config import Config
    from data.cache import DataCache
    from data.industry import IndustryClassification
    from data.offline import OfflineQuietDataSource

    cache_root = Path(str(Config.cache()["root"]))
    daily = pd.read_parquet(cache_root / "daily_all_a.parquet")
    daily.index = daily.index.set_levels(daily.index.levels[0].normalize(), level=0)
    dates = daily.index.get_level_values(0).unique().sort_values()
    if predict_date is not None:
        dates = dates[dates <= predict_date]
    if len(dates) == 0:
        raise ValueError("daily_all_a 缓存为空（先跑 scripts.ingest.update_data --pool all_a）")
    tail_dates = dates[-n_days:]
    predict_date = tail_dates[-1]
    d = daily[daily.index.get_level_values(0).isin(tail_dates)].reset_index()
    d["date"] = d["date"].dt.normalize()

    def _panel(col: str) -> pd.DataFrame:
        return d.pivot(index="date", columns="code", values=col).sort_index()

    o, hi, lo, c = _panel("open"), _panel("high"), _panel("low"), _panel("close")
    v, amt = _panel("volume"), _panel("amount")
    raw_close = c.copy()

    bf = pd.read_parquet(cache_root / "backward_factor.parquet")
    bf = bf[[x for x in c.columns if x in bf.columns]]
    f = bf.reindex(index=c.index, columns=c.columns).ffill()
    for pnl in (o, hi, lo, c):
        pnl[:] = pnl.values * f.values
    vwap = ((amt / v).replace([np.inf, -np.inf], np.nan) * f).astype(np.float32)
    log.info("尾部面板: %d 日 × %d 股（%s ~ %s，预测日=%s）",
             len(c), c.shape[1], tail_dates[0].date(), tail_dates[-1].date(), predict_date.date())

    industry, industry_l2 = None, None
    try:
        cache = DataCache(OfflineQuietDataSource())
        ind1 = IndustryClassification(cache, level=1).get_industry_panel(list(c.columns), c.index)
        if not ind1.isna().all().all():
            industry = ind1
        ind2 = IndustryClassification(cache, level=2).get_industry_panel(list(c.columns), c.index)
        if not ind2.isna().all().all():
            industry_l2 = ind2
    except Exception as e:  # noqa: BLE001
        log.warning("行业面板不可用（%s）", str(e)[:80])

    px = {k: df.astype(np.float32) for k, df in (
        ("open", o), ("high", hi), ("low", lo), ("close", c),
        ("volume", v), ("amount", amt), ("vwap", vwap),
    )}
    return {
        "px": px, "close_adj": px["close"], "close_raw": raw_close,
        "bwd": f, "industry": industry, "industry_l2": industry_l2,
        "predict_date": predict_date,
    }


def compute_market_cap(close_raw: pd.DataFrame,
                       long_tables: dict[str, pd.DataFrame] | None = None) -> pd.DataFrame:
    from data.financials import build_pit_panel

    tables = long_tables if long_tables is not None else _load_long_tables(["balance"])
    balance = tables.get("balance")
    if balance is None or "TOT_SHARE" not in balance.columns:
        return pd.DataFrame(np.nan, index=close_raw.index, columns=close_raw.columns)
    tot_share = build_pit_panel(balance, close_raw.index, "TOT_SHARE").reindex(
        index=close_raw.index, columns=close_raw.columns)
    return (tot_share.astype(float) * close_raw.astype(float)) / 1e8


def compute_features(names: list[str], tail: dict,
                     long_tables: dict[str, pd.DataFrame] | None = None) -> dict[str, pd.DataFrame]:
    return compute_tail_features(names, tail, preprocess=preprocess_panel, long_tables=long_tables)


def _write_table(path: Path, df: pd.DataFrame) -> bool:
    return _atomic_or_direct(path, lambda t: df.to_csv(t, encoding="utf-8-sig"), logger=log)


def write_outputs(ranking: pd.DataFrame, picks: pd.DataFrame,
                  predict_date: pd.Timestamp, meta: dict,
                  industry_table: pd.DataFrame | None = None,
                  feature_importance: pd.DataFrame | None = None,
                  explain_top: pd.DataFrame | None = None,
                  deliverable: pd.DataFrame | None = None,
                  out_dir: Path | None = None) -> dict[str, str]:
    d = out_dir or OUT_DIR
    d.mkdir(parents=True, exist_ok=True)
    ds = predict_date.strftime("%Y%m%d")

    rank_path, picks_path = d / f"ranking_{ds}.csv", d / f"picks_{ds}.csv"
    ranking.index.name = "code"
    picks.index.name = "code"
    if not (_write_table(rank_path, ranking) and _write_table(picks_path, picks)):
        raise PermissionError(
            f"主输出写入失败：{rank_path.name} / {picks_path.name} 被其他进程占用"
        )

    paths = {"ranking": str(rank_path), "picks": str(picks_path)}
    optional = [
        ("industry", industry_table, f"industry_rank_{ds}.csv", "industry"),
        ("feature_importance", feature_importance, f"feature_importance_{ds}.csv", None),
        ("explain_top", explain_top, f"explain_top_{ds}.csv", None),
        ("deliverable", deliverable, f"portfolio_{ds}.csv", "code"),
    ]
    for key, tbl, fname, idx_name in optional:
        if tbl is not None and len(tbl):
            p = d / fname
            if idx_name:
                tbl.index.name = idx_name
            if not _write_table(p, tbl):
                raise PermissionError(f"{fname} 被其他进程占用，请关闭后重跑")
            paths[key] = str(p)

    append_history({"predict_date": ds, **meta}, out_dir=d)
    return paths


def install_task(time_str: str | None = None) -> str:
    from scripts.common.task_scheduler import install_from_registry

    return install_from_registry("alla_daily_rank", time_str=time_str)


def remove_task() -> str:
    from scripts.common.task_scheduler import remove_task as _remove

    return _remove(TASK_NAME)


# ---------------------------------------------------------------------------
# 主流程
# ---------------------------------------------------------------------------
def _check_status_guard(predict_date: pd.Timestamp, strict: bool) -> None:
    try:
        from data.status_guard import check_status_freshness

        fresh = check_status_freshness(predict_date, logger=log)
        if fresh.is_stale:
            log.error("🚨 本次出榜的 ST/停牌判定不可信：%s", fresh.message)
            if strict:
                raise SystemExit(
                    f"状态表断更（{fresh.message}），已按 --strict-status 中止出榜。"
                )
    except SystemExit:
        raise
    except Exception as exc:  # noqa: BLE001
        log.warning("状态表守卫检查失败（继续出榜）：%s", exc)


def _setup_preproc(preproc: str, model_mode: str, tail: dict,
                   long_tables: dict) -> pd.DataFrame | None:
    if model_mode == "panel":
        set_panel_transform(None)
        return None
    if preproc == "ortho":
        cap = compute_market_cap(tail["close_raw"], long_tables)
        set_panel_transform(make_ortho_transform(cap, tail.get("industry")))
        return cap
    if preproc == "ortho_fundind":
        from research.alla_common import FUNDAMENTAL_FAMILY_SETS

        cap = compute_market_cap(tail["close_raw"], long_tables)
        set_panel_transform(make_ortho_fundind_transform(
            cap, tail.get("industry"), FUNDAMENTAL_FAMILY_SETS))
        return cap
    set_panel_transform(None)
    return None


def run(args) -> dict:
    from research.alla_common import existence_mask

    t0 = time.time()
    if not args.skip_update:
        run_data_update()

    tail = load_tail(pd.Timestamp(str(args.date)) if args.date else None,
                     tail_n_days(args.window))
    predict_date = tail["predict_date"]
    _check_status_guard(predict_date, getattr(args, "strict_status", False))

    horizons = tuple(args.horizons)
    models = tuple(getattr(args, "models", ("gbdt",)) or ("gbdt",))
    model_weights_map = dict(zip(
        models,
        getattr(args, "model_weights", None) or [1.0] * len(models),
    ))
    exclude = tuple(args.exclude_features)
    out_dir = OUT_DIR if not args.out_tag else OUT_DIR.with_name(OUT_DIR.name + args.out_tag)
    preproc = str(getattr(args, "preproc", DEFAULT_PREPROC))
    sel_dir = Path(getattr(args, "selection_dir", None) or {
        "ortho": ORTHO_SELECTION_DIR,
        "ortho_fundind": FUNDIND_SELECTION_DIR,
    }.get(preproc, SELECTION_DIR))

    sel = {
        h: dict(zip(("names", "year"), load_selection(
            predict_date, sel_dir=sel_dir, horizon=h, exclude=exclude)))
        for h in horizons
    }
    names_all = sorted({n for d_ in sel.values() for n in d_["names"]})
    log.info("口径: preproc=%s | models=%s | horizons=%s | 特征并集 %d | 输出 → %s",
             preproc, model_weights_map, list(horizons), len(names_all), out_dir.name)

    long_keys: set[str] = set()
    if any(n in (_HOLDER_NUM_KEYS | _HOLDER_TOP_KEYS) for n in names_all):
        long_keys |= {"income", "balance", "cashflow", "equity", "dividend"}
    if any(n in _PLEDGE_KEYS for n in names_all):
        long_keys |= {"balance", "pledge", "notice", "express"}
    if any(n in _CONSTRUCTED_KEYS for n in names_all):
        long_keys |= {"income", "balance", "cashflow", "dividend"}
    if preproc in ("ortho", "ortho_fundind"):
        long_keys.add("balance")
    long_tables = {} if args.model_mode == "panel" else _load_long_tables(sorted(long_keys))

    cap_panel = _setup_preproc(preproc, args.model_mode, tail, long_tables)
    feats_all = {} if args.model_mode == "panel" else compute_features(
        names_all, tail, long_tables=long_tables)
    close_adj = tail["close_adj"]

    mkt_meta, mkt_feats = {}, {}
    if getattr(args, "market_features", False):
        from data.cache_helpers import load_index_close_level
        from model.index_features import build_market_state_features

        closes = {tag: s for tag in MARKET_FEATURE_INDICES
                  if (s := load_index_close_level(tag)) is not None}
        if closes:
            mkt_feats = build_market_state_features(closes, close_adj.index, close_adj.columns)
        _last = max((s.index.max() for s in closes.values()), default=None)
        mkt_meta = {
            "market_feature_indices": sorted(closes),
            "n_market_features": len(mkt_feats),
            "market_feature_last_date": str(_last.date()) if _last is not None else "",
        }

    lab_mask = None
    if args.tradable_labels and args.model_mode != "panel":
        from data.tradability import build_tradable_mask
        lab_mask = build_tradable_mask(close_adj, bwd=tail.get("bwd"))

    pred_dir = sel_dir.parent / "pred"
    model_preds: dict[str, list[pd.DataFrame]] = {m: [] for m in models}
    per_h_meta, predictors = [], {}
    for m_type in models:
        for h in horizons:
            feats_h = ({} if args.model_mode == "panel"
                       else {k: feats_all[k] for k in sel[h]["names"] if k in feats_all})
            if mkt_feats and args.model_mode != "panel":
                feats_h.update(mkt_feats)
            if args.model_mode == "panel":
                pred_h, meta_h = load_panel_pred(pred_dir, predict_date, h, model_type=m_type)
                mdl_h = None
            else:
                pred_h, meta_h, mdl_h = train_and_predict(
                    feats_h, close_adj, predict_date, args.window,
                    horizon=h, tradable_mask=lab_mask, model_type=m_type,
                )
            valid_h = existence_mask(feats_h, close_adj, pd.DatetimeIndex([predict_date]))
            pred_h = pred_h.where(valid_h.iloc[0])
            model_preds[m_type].append(pred_h.to_frame().T)
            per_h_meta.append(meta_h)
            if m_type == "gbdt" or h not in predictors:
                predictors[h] = (mdl_h, feats_h)

    scores, ens_tag = blend_model_horizon_scores(
        model_preds, horizons,
        horizon_weights=getattr(args, "horizon_weights", None),
        h1_weight=getattr(args, "h1_weight", None),
        model_weights=model_weights_map,
    )

    slow_lam = float(getattr(args, "slow_blend", 0.0) or 0.0)
    slow_meta: dict = {}
    if slow_lam > 0:
        from backtest.calendar import month_firsts
        from evaluation.fundamental_blend import build_slow_panel
        from research import alla_common as _AC

        _base = _AC.load_base()
        _bmf = month_firsts(pd.DatetimeIndex(_base["close"].index))
        _oos = pd.DatetimeIndex(sorted(set(_bmf[-24:]) | {predict_date}))
        slow_panel, _, _ = build_slow_panel(
            _base, _oos, 24, 2, 0.5, 12,
            exclude_family=set(exclude) or None,
            panels_subdir=str(getattr(args, "slow_panels_subdir", None) or "panels_neu"),
            log=log.info,
        )
        slow_row = slow_panel.loc[predict_date].reindex(scores.index)
        scores = (1.0 - slow_lam) * scores.rank(pct=True) + slow_lam * slow_row.rank(pct=True)
        ens_tag = f"{ens_tag}+s{slow_lam:.1f}"
        _msrc = _bmf[_bmf <= predict_date]
        slow_meta = {
            "slow_blend": slow_lam,
            "slow_signal_month": str(_msrc[-1].date()) if len(_msrc) else "",
            "slow_n_valid": int(slow_row.notna().sum()),
        }

    expl_h = 1 if 1 in predictors else horizons[0]
    predictor, feats = predictors[expl_h]
    tradable = signal_day_tradable(tail["close_raw"], predict_date)
    stock_names = load_stock_names(tail["close_raw"].columns)
    ind_panel = tail.get("industry")
    name_map = load_industry_names() if ind_panel is not None else pd.Series(dtype=object)
    ind_panel_l2 = tail.get("industry_l2")
    name_map_l2 = load_industry_names(level=2) if ind_panel_l2 is not None else pd.Series(dtype=object)
    if name_map_l2.empty:
        ind_panel_l2 = None
    industry = industry_series(ind_panel, predict_date, name_map,
                               panel_l2=ind_panel_l2, name_map_l2=name_map_l2)
    ranking, picks = build_ranking(scores, tradable, args.frac,
                                   names=stock_names, industry=industry if len(industry) else None)

    _buf = getattr(args, "buffer", None)
    if _buf:
        _entry, _exit = float(_buf[0]), float(_buf[1])
        _prev = load_prev_holdings(out_dir, predict_date)
        _hold = apply_buffer(scores, tradable, _prev, _entry, _exit)
        ranking["buffer_hold"] = ranking.index.isin(_hold)
        picks = ranking[ranking["buffer_hold"]].copy()
        if len(picks):
            picks["weight"] = 1.0 / len(picks)

    has_l2 = "industry_l2" in ranking.columns and (ranking["industry_l2"].fillna("") != "").any()
    ind_table = merge_industry_tables(
        build_industry_table(ranking) if has_l2 else pd.DataFrame(),
        build_industry_table_l1(ranking) if "industry_l1" in ranking.columns else pd.DataFrame(),
    )

    if predictor is None or not hasattr(predictor, "feature_importance"):
        imp_table, explain_top = pd.DataFrame(), pd.DataFrame()
    else:
        imp_table = explain_features(predictor.feature_importance("gain"))
        contrib = predictor.predict_contrib({k: v.loc[[predict_date]] for k, v in feats.items()})
        contrib_t = contrib.xs(predict_date, level="date")
        explain_top = explain_stocks(contrib_t, {f: feats[f].loc[predict_date] for f in feats},
                                     ranking.head(20))

    if cap_panel is None:
        cap_panel = compute_market_cap(tail["close_raw"], long_tables or None)
    mktcap = cap_panel.loc[predict_date]
    _cap = mktcap.reindex(ranking.index).dropna().sort_values(ascending=False)
    ranking["cap_rank"] = _cap.rank(ascending=False, method="first").reindex(ranking.index).astype("Int64")
    ranking["mktcap"] = mktcap.reindex(ranking.index)

    _dlv_k = int(getattr(args, "deliverable_k", 0) or 0)
    deliverable = build_deliverable(ranking, _dlv_k)
    n_raw = int(scores.notna().sum())

    meta = {
        "model": "+".join(models),
        "horizons": list(horizons),
        "excluded_features": list(exclude),
        "ensemble": ens_tag,
        "explain_horizon": expl_h,
        "per_horizon": per_h_meta,
        **slow_meta,
        **mkt_meta,
        "frac": args.frac,
        "preproc": preproc,
        "preset": getattr(args, "preset", None) or "legacy",
        "slow_blend": slow_lam,
        "buffer": f"{_buf[0]:.2f}/{_buf[1]:.2f}" if _buf else "",
        "tradable_labels": bool(getattr(args, "tradable_labels", False)),
        "selection_dir": sel_dir.name,
        "n_features": len(sel[expl_h]["names"]),
        "n_features_union": len(names_all),
        "selection_year": sel[expl_h]["year"],
        "n_scored": n_raw,
        "n_top_frac": int(ranking["top_frac"].sum()),
        "n_picks": len(picks),
        "n_industries": 0 if ind_table.empty else int((ind_table["level"] == "L2").sum()),
        "top5": "|".join(ranking.index[:5].astype(str)),
        "runtime_sec": round(time.time() - t0, 1),
    }
    if _dlv_k:
        meta["n_deliverable"] = len(deliverable)

    paths = write_outputs(
        ranking, picks, predict_date, meta,
        industry_table=ind_table, feature_importance=imp_table,
        explain_top=explain_top, deliverable=deliverable, out_dir=out_dir,
    )
    log.info("预测日 %s: 有分 %d | picks %d | 耗时 %.1fs → %s",
             predict_date.date(), n_raw, len(picks), time.time() - t0, paths["ranking"])
    return {"predict_date": str(predict_date.date()), "meta": meta, "paths": paths}


def main() -> None:
    ap = argparse.ArgumentParser(description="全A滚动模型每日选股排名")
    ap.add_argument("--skip-update", action="store_true", help="跳过数据增量更新")
    ap.add_argument("--date", default=None, help="预测日 YYYYMMDD（默认缓存最新交易日）")
    ap.add_argument("--window", type=int, default=DEFAULT_WINDOW)
    ap.add_argument("--frac", type=float, default=DEFAULT_FRAC)
    ap.add_argument("--horizons", default=None, metavar="H[,H...]")
    ap.add_argument("--models", default=None, metavar="M[,M...]",
                    help="模型列表（如 gbdt,ridge；缺省按 preset）")
    ap.add_argument("--model-weights", default=None, metavar="W[,W...]",
                    help="模型权重（如 0.8,0.2；与 --models 一一对应）")
    ap.add_argument("--exclude-features", default=",".join(EXCLUDE_FEATURES), metavar="F[,F...]")
    ap.add_argument("--preproc", choices=("zscore", "ortho", "ortho_fundind"), default=None)
    ap.add_argument("--model-mode", default="panel", choices=("panel", "daily"))
    ap.add_argument("--preset", choices=tuple(PRESETS), default=None)
    ap.add_argument("--h1-weight", type=float, default=None, metavar="W")
    ap.add_argument("--horizon-weights", default=None, metavar="W[,W...]")
    ap.add_argument("--slow-blend", type=float, default=None, metavar="LAMBDA")
    ap.add_argument("--slow-panels-subdir", default=None, metavar="SUBDIR")
    ap.add_argument("--selection-dir", default=None, metavar="DIR")
    ap.add_argument("--buffer-entry", type=float, default=None, metavar="F")
    ap.add_argument("--buffer-exit", type=float, default=None, metavar="F")
    ap.add_argument("--deliverable-k", type=int, default=0, metavar="N")
    ap.add_argument("--strict-status", action="store_true")
    ap.add_argument("--tradable-labels", action="store_true", default=DEFAULT_TRADABLE_LABELS)
    ap.add_argument("--market-features", dest="market_features", action="store_true")
    ap.add_argument("--out-tag", default=None, metavar="TAG")
    ap.add_argument("--log-file", default=None, metavar="PATH")
    ap.add_argument("--install-task", nargs="?", const="__registry__", default=None, metavar="HH:MM")
    ap.add_argument("--remove-task", action="store_true")
    args = ap.parse_args()

    _explicit_preproc, _explicit_sel, _explicit_out = args.preproc, args.selection_dir, args.out_tag
    preset_name = args.preset or "dingban"
    preset = PRESETS.get(preset_name, {})
    args.preset = preset_name
    args.preproc = args.preproc or preset.get("preproc", DEFAULT_PREPROC)

    _h = args.horizons if args.horizons is not None else preset.get("horizons", HORIZONS)
    args.horizons = tuple(
        int(x) for x in (str(_h) if isinstance(_h, str) else ",".join(str(v) for v in _h)).split(",")
        if str(x).strip()
    )
    _m = args.models if args.models is not None else preset.get("models", ("gbdt",))
    args.models = tuple(
        x.strip() for x in (str(_m) if isinstance(_m, str) else ",".join(str(v) for v in _m)).split(",")
        if x.strip()
    )
    _mw = args.model_weights if args.model_weights is not None else preset.get("model_weights")
    if _mw is not None:
        args.model_weights = [
            float(x) for x in (str(_mw) if isinstance(_mw, str) else ",".join(str(v) for v in _mw)).split(",")
            if x.strip()
        ]
        if len(args.model_weights) != len(args.models):
            ap.error("--model-weights 长度必须等于 --models")
    else:
        args.model_weights = None

    if args.out_tag is None:
        args.out_tag = preset.get("out_tag", "")
    if args.market_features and _explicit_out is None:
        ap.error("--market-features 须显式配 --out-tag，避免污染生产目录")
    if args.slow_blend is None:
        args.slow_blend = float(preset.get("slow_blend", 0.0) or 0.0)
    if args.slow_panels_subdir is None:
        args.slow_panels_subdir = preset.get("slow_panels_subdir", "panels_neu")
    if args.selection_dir is None:
        args.selection_dir = preset.get("selection_dir")
    if (_explicit_preproc and preset.get("preproc")
            and _explicit_preproc != preset["preproc"]
            and (_explicit_sel is None or _explicit_out is None)):
        ap.error(f"--preproc={_explicit_preproc} 与 --preset={preset_name} 不一致，须显式给 --selection-dir 与 --out-tag")

    _be = args.buffer_entry if args.buffer_entry is not None else preset.get("buffer_entry")
    _bx = args.buffer_exit if args.buffer_exit is not None else preset.get("buffer_exit")
    args.buffer = (_be, _bx) if _be is not None else None
    if args.buffer and (_bx is None or not 0 < _be <= _bx <= 1):
        ap.error(f"--buffer-entry/--buffer-exit 须满足 0 < entry <= exit <= 1（现 entry={_be}, exit={_bx}）")
    if preset.get("tradable_labels"):
        args.tradable_labels = True
    if args.h1_weight is None:
        args.h1_weight = preset.get("h1_weight")

    _hws = args.horizon_weights if args.horizon_weights is not None else preset.get("horizon_weights")
    if _hws is not None:
        args.horizon_weights = [
            float(x) for x in (str(_hws) if isinstance(_hws, str) else ",".join(str(v) for v in _hws)).split(",")
            if x.strip()
        ]
        if len(args.horizon_weights) != len(args.horizons):
            ap.error("--horizon-weights 长度必须等于 --horizons")
    else:
        args.horizon_weights = None

    args.exclude_features = tuple(
        s.strip() for s in str(args.exclude_features).split(",") if s.strip()
    )

    if args.install_task is not None:
        print(install_task(None if args.install_task == "__registry__" else args.install_task))
        return
    if args.remove_task:
        print(remove_task())
        return
    if args.log_file:
        attach_file_log(args.log_file)
    run(args)


if __name__ == "__main__":
    main()
