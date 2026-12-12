"""全A滚动模型每日选股排名 —— 生产出榜编排 CLI（精简薄入口）。

核心计算已下沉库层，本脚本只做参数/预设解析与流程编排：
- 特征面板与中性化：``research.factor_pool`` + ``scripts.builders.registry``
- 多模型/多周期推理与融合：``research.live_scoring``（支持 ``p2_aligned`` 的 ``GBDT 80% ⊕ Ridge 20%``）
- 排名/行业聚合/因子释义与 SHAP 归因：``research.daily_rank_explain``
- 可交易性与状态表守卫：``data.tradability`` + ``data.status_guard``

用法::

    python -m scripts.pipelines.alla_daily_rank                    # 定版 dingban (p2_aligned)
    python -m scripts.pipelines.alla_daily_rank --preset focus     # 集中档 (GBDT 80% + Ridge 20%)
    python -m scripts.pipelines.alla_daily_rank --date 20261120

数据更新不在本脚本内：由 ``scripts.ingest.update_data``（计划任务 daily_close 第 3 步）
统一负责，出榜只读缓存。历史上这里内嵌过一份带重试的拉数副本，两条入口谁生效取决于
参数组合 —— 2026-12-05 删除，数据侧只保留一个入口。
"""
from __future__ import annotations

import argparse
import inspect
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backtest.calendar import period_anchor  # noqa: E402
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
)
from research.factor_pool import (
    pool_exclusions as _pool_exclusions,
)
from research.live_scoring import (  # noqa: E402, F401
    DEFAULT_WINDOW,
    MIN_TRAIN,
    apply_buffer,
    blend_model_horizon_scores,
    train_and_predict_model,
)
from research.live_scoring import (
    append_history as _append_history,
)
from research.live_scoring import (
    atomic_or_direct_write as _atomic_or_direct,
)
from research.live_scoring import (
    load_panel_pred as _load_panel_pred,
)
from research.live_scoring import (
    load_prev_holdings as _load_prev_holdings,
)
from research.live_scoring import (
    load_selection as _load_selection,
)
from scripts.builders.registry import ALPHA_PREFIXES as _ALPHA_PREFIXES  # noqa: E402, F401
from scripts.builders.registry import CONSTRUCTED_KEYS as _CONSTRUCTED_KEYS  # noqa: E402, F401
from scripts.builders.registry import HOLDER_NUM_KEYS as _HOLDER_NUM_KEYS  # noqa: E402, F401
from scripts.builders.registry import HOLDER_TOP_KEYS as _HOLDER_TOP_KEYS  # noqa: E402, F401
from scripts.builders.registry import P5_KEYS as _P5_KEYS  # noqa: E402, F401
from scripts.builders.registry import PLEDGE_KEYS as _PLEDGE_KEYS  # noqa: E402, F401
from scripts.builders.registry import compute_tail_features  # noqa: E402
from scripts.builders.registry import load_long_tables as _load_long_tables  # noqa: E402
from scripts.common.cli_common import (  # noqa: E402
    attach_file_log as _attach_file_log,
)
from scripts.common.cli_common import (
    setup_logging,
)
from strategy.registry import get_tier  # noqa: E402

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
P2_SELECTION_DIR = ROOT / "reports" / "alla_rolling_p2_online" / "selection"
OUT_DIR = ROOT / "reports" / "alla_daily"
MARKET_FEATURE_INDICES: tuple[str, ...] = ("000001_SH", "399317_SZ")

PRESETS: dict[str, dict] = {
    # 2026-12-07 升级 p2_online：全在线 1083 因子 + 8 维 meta_ridge_3e-3
    # ⊕ 干净慢信号 s0.5（无 limit_pos/ln_mktcap、100% st=1 合并财报、tradable_labels=False）
    # → ``reports/alla_daily_defv``（breadth 档消费）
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
        "buffer_entry": 0.08,
        "buffer_exit": 0.40,
        "tradable_labels": False,
    },
    # 集中档出榜（纯 p2_g80r20 异构快信号；实际盘后出榜时由 signal_daily 写入
    # p2_focus_a15 面板，本步只读面板出 ranking/picks）→ ``reports/alla_daily_solo``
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
}

#: 生产预设与落盘信号面板的唯一映射：两档均直读 ``scripts.pipelines.signal_daily``
#: 生产的同源面板（与离线回测 / 纸面账本逐位一致），不再在出榜环节重复融合或重算慢分。
PRESET_SIGNAL_PANELS: dict[str, str] = {
    "dingban": "p2_defv",
    "focus": "p2_focus_a15",
}


def preset_out_dir(name: str) -> Path:
    """返回指定预设的出榜目录（供下游导出与契约测试共用单一真源）。"""
    return OUT_DIR.with_name(OUT_DIR.name + str(PRESETS[name].get("out_tag", "")))


#: **生产出榜 = 一次运行产两份榜**（2026-12-05）：
#: breadth 档吃 ``_defv``、集中档吃 ``_solo``（配合 ``paper_run`` 账本展示）。
PRODUCTION_PRESETS: tuple[str, ...] = ("dingban", "focus")

#: 出榜产物的**消费方换期频率**（读登记表，单一真源）。兜底补榜与期号都用它。
#: 2026-12-12：breadth 改周频 W 后两档期号不再相同（breadth 周锚点 / focus 月首），
#: 补榜必须**按预设分别判定**；否则拿月首文件名去查周榜会永远判定缺失。
PRESET_TIER: dict[str, str] = {"dingban": "yqcore-breadth", "focus": "yqcore-focus-k8"}
PERIOD_FREQ: dict[str, str] = {n: get_tier(t).rebalance_freq
                               for n, t in PRESET_TIER.items()}


# ---------------------------------------------------------------------------
# 面板预处理与兼容薄封装
# ---------------------------------------------------------------------------
def attach_file_log(template: str) -> Path:
    return _attach_file_log("alla_daily_rank", template, root=ROOT)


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


def _out_dir(spec: dict) -> Path:
    tag = spec.get("out_tag", "")
    return OUT_DIR if not tag else OUT_DIR.with_name(OUT_DIR.name + tag)


def _check_shared_presets(specs: dict[str, dict]) -> None:
    """多预设必须共用**同一次**模型训练：口径不同就不能一次产（宁可报错）。"""
    keys = ("preproc", "horizons", "models", "model_weights", "selection_dir")
    ref_name, ref = next(iter(specs.items()))
    for name, spec in specs.items():
        for k in keys:
            if spec.get(k) != ref.get(k):
                raise ValueError(
                    f"preset {name!r} 的 {k}={spec.get(k)!r} 与 {ref_name!r} 的 "
                    f"{ref.get(k)!r} 不同 ⇒ 不能共用一次模型训练，请分开运行")


def ensure_period_rankings(args, specs: dict[str, dict],
                          predict_date: pd.Timestamp,
                          idx: pd.DatetimeIndex) -> list[str]:
    """保证**各预设当期信号日**的榜存在（日更失败时的自动补榜）。

    各预设按自己档位的 ``rebalance_freq`` 换期（breadth=W、focus=M），
    所以「当期」并非同一个日期：先按 per 分组，再每组补跑一次（只带缺榜的预设）。
    正常日零成本；缺了不补，纸面账户整期都只能人工介入 —— 2026-12-01 就是这样丢的一期。
    """
    groups: dict[pd.Timestamp, list[str]] = {}
    for name, spec in specs.items():
        per = period_anchor(idx, predict_date, PERIOD_FREQ.get(name, "M"))
        if per >= predict_date:
            continue
        if not (_out_dir(spec) / f"ranking_{per:%Y%m%d}.csv").exists():
            groups.setdefault(per, []).append(name)
    if not groups:
        return []
    missing = [n for names in groups.values() for n in names]
    for per, names in sorted(groups.items()):
        log.warning("信号日 %s 的榜缺失（%s），补跑一次出榜", per.date(), ",".join(names))
        sub = argparse.Namespace(**vars(args))
        sub.date = per.strftime("%Y%m%d")
        sub.presets = tuple(names)
        run(sub, allow_catchup=False)
    return missing


def run(args, *, allow_catchup: bool = True) -> dict:
    from research.alla_common import existence_mask

    t0 = time.time()
    tail = load_tail(pd.Timestamp(str(args.date)) if args.date else None,
                     tail_n_days(args.window))
    predict_date = tail["predict_date"]
    if allow_catchup:
        _check_status_guard(predict_date, getattr(args, "strict_status", False))

    names = tuple(getattr(args, "presets", None) or PRODUCTION_PRESETS)
    specs = {n: PRESETS[n] for n in names}
    _check_shared_presets(specs)
    out_dirs = {n: _out_dir(s) for n, s in specs.items()}

    horizons = tuple(args.horizons)
    models = tuple(getattr(args, "models", ("gbdt",)) or ("gbdt",))
    model_weights_map = dict(zip(
        models,
        getattr(args, "model_weights", None) or [1.0] * len(models),
    ))
    exclude = tuple(args.exclude_features)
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
    log.info("口径: preproc=%s | models=%s | horizons=%s | 预设=%s | 特征并集 %d",
             preproc, model_weights_map, list(horizons), ",".join(names), len(names_all))

    # 仅在 daily 在线训练且需市值中性化时预加载 balance；其余长表由
    # scripts.builders.registry.compute_tail_features 按声明式注册表按需加载。
    long_tables = (
        _load_long_tables(["balance"])
        if (args.model_mode != "panel" and preproc in ("ortho", "ortho_fundind"))
        else {}
    )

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

    base_scores, base_tag = blend_model_horizon_scores(
        model_preds, horizons,
        horizon_weights=getattr(args, "horizon_weights", None),
        h1_weight=getattr(args, "h1_weight", None),
        model_weights=model_weights_map,
    )

    # 慢信号仅在存在未走落盘信号面板（或显式传了 --slow-blend-override）的预设时构造
    slow_override = getattr(args, "slow_blend_override", None)
    need_live_slow = any(
        (slow_override is not None and float(slow_override) > 0)
        or (n not in PRESET_SIGNAL_PANELS and float(s.get("slow_blend", 0.0) or 0.0) > 0)
        for n, s in specs.items()
    )
    slow_row, slow_meta = None, {}
    if need_live_slow:
        from backtest.calendar import month_firsts
        from research import alla_common as _AC
        from research.slow_signal import build_slow_panel

        _base = _AC.load_base()
        _bmf = month_firsts(pd.DatetimeIndex(_base["close"].index))
        _oos = pd.DatetimeIndex(sorted(set(_bmf[-24:]) | {predict_date}))
        slow_panel, _, _ = build_slow_panel(
            _base, _oos, 24, 2, 0.5, 12,
            exclude_family=set(exclude) or None,
            panels_subdir=str(getattr(args, "slow_panels_subdir", None) or "panels_neu"),
            log=log.info,
        )
        slow_row = slow_panel.loc[predict_date].reindex(base_scores.index)
        _msrc = _bmf[_bmf <= predict_date]
        slow_meta = {
            "slow_n_valid": int(slow_row.notna().sum()),
            "slow_signal_month": str(_msrc[-1].date()) if len(_msrc) else "",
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
    if predictor is None or not hasattr(predictor, "feature_importance"):
        imp_table, contrib_t, feats_day = pd.DataFrame(), None, None
    else:
        imp_table = explain_features(predictor.feature_importance("gain"))
        contrib = predictor.predict_contrib({k: v.loc[[predict_date]] for k, v in feats.items()})
        contrib_t = contrib.xs(predict_date, level="date")
        feats_day = {f: feats[f].loc[predict_date] for f in feats}
    if cap_panel is None:
        cap_panel = compute_market_cap(tail["close_raw"], long_tables or None)
    mktcap = cap_panel.loc[predict_date]

    results: dict[str, dict] = {}
    for name, spec in specs.items():
        out_dir = out_dirs[name]
        lam = (float(args.slow_blend_override)
               if getattr(args, "slow_blend_override", None) is not None
               else float(spec.get("slow_blend", 0.0) or 0.0))
        scores, ens_tag, smeta = base_scores, base_tag, {}
        # 生产预设（dingban → p2_defv，focus → p2_focus_a15）：**只读** ``signal_daily``
        # 落盘的同源面板，保证出榜与回测/纸面账本 100% 同源；仅在显式传
        # ``--slow-blend-override`` 实验时走上方现场混合。
        panel_key = PRESET_SIGNAL_PANELS.get(name) if slow_override is None else None
        if panel_key is not None:
            from research.signal_daily import load_panel_row
            try:
                scores, panel_d = load_panel_row(predict_date, panel_key, pred_dir)
            except (FileNotFoundError, ValueError) as e:
                log.error("%s 榜需要 %s 面板的当日行，但它读取失败：%s", name, panel_key, e)
                raise SystemExit(
                    "先跑 `python -m scripts.pipelines.signal_daily "
                    f"--date {predict_date:%Y%m%d}` 写信号面板，再出榜"
                ) from e
            if str(panel_d.date()) != f"{predict_date:%Y-%m-%d}":
                log.warning("%s 面板沿用 %s 的行（请求 %s）——出榜榜面与面板同源，"
                            "但该日信号并未更新", name, panel_d.date(), predict_date.date())
            ens_tag = f"{panel_key}(panel)"
            smeta = {"signal_panel": panel_key, "signal_panel_date": str(panel_d.date())}
        elif lam > 0:
            scores = (1.0 - lam) * base_scores.rank(pct=True) + lam * slow_row.rank(pct=True)
            ens_tag = f"{base_tag}+s{lam:.1f}"
            smeta = {**slow_meta, "slow_blend": lam}

        ranking, picks = build_ranking(scores, tradable, args.frac,
                                       names=stock_names,
                                       industry=industry if len(industry) else None)
        _buf = getattr(args, "buffer", None)
        if _buf is None and spec.get("buffer_entry") is not None:
            _buf = (float(spec["buffer_entry"]), float(spec.get("buffer_exit") or 1.0))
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
        explain_top = (pd.DataFrame() if contrib_t is None
                       else explain_stocks(contrib_t, feats_day, ranking.head(20)))
        _cap = mktcap.reindex(ranking.index).dropna().sort_values(ascending=False)
        ranking["cap_rank"] = _cap.rank(ascending=False, method="first").reindex(
            ranking.index).astype("Int64")
        ranking["mktcap"] = mktcap.reindex(ranking.index)
        deliverable = build_deliverable(ranking, int(getattr(args, "deliverable_k", 0) or 0))

        meta = {
            "model": "+".join(models),
            "horizons": list(horizons),
            "excluded_features": list(exclude),
            "ensemble": ens_tag,
            "explain_horizon": expl_h,
            "per_horizon": per_h_meta,
            **smeta,
            **mkt_meta,
            "frac": args.frac,
            "preproc": preproc,
            "preset": name,
            "buffer": f"{_buf[0]:.2f}/{_buf[1]:.2f}" if _buf else "",
            "tradable_labels": bool(getattr(args, "tradable_labels", False)),
            "selection_dir": sel_dir.name,
            "n_features": len(sel[expl_h]["names"]),
            "n_features_union": len(names_all),
            "selection_year": sel[expl_h]["year"],
            "n_scored": int(scores.notna().sum()),
            "n_top_frac": int(ranking["top_frac"].sum()),
            "n_picks": len(picks),
            "n_industries": 0 if ind_table.empty else int((ind_table["level"] == "L2").sum()),
            "top5": "|".join(ranking.index[:5].astype(str)),
            "runtime_sec": round(time.time() - t0, 1),
        }
        _dlv_k = int(getattr(args, "deliverable_k", 0) or 0)
        if _dlv_k:
            meta["n_deliverable"] = len(deliverable)

        paths = write_outputs(
            ranking, picks, predict_date, meta,
            industry_table=ind_table, feature_importance=imp_table,
            explain_top=explain_top, deliverable=deliverable, out_dir=out_dir,
        )
        log.info("预测日 %s [%s]: 有分 %d | picks %d | 耗时 %.1fs → %s",
                 predict_date.date(), name, meta["n_scored"], len(picks),
                 time.time() - t0, paths["ranking"])
        results[name] = {"meta": meta, "paths": paths}

    if allow_catchup:
        ensure_period_rankings(args, specs, predict_date, tail["px"]["close"].index)

    return {"predict_date": str(predict_date.date()), "presets": results}


def main() -> None:
    ap = argparse.ArgumentParser(description="全A滚动模型每日选股排名")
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
    ap.add_argument("--preset", default=None, metavar="NAME[,NAME...]",
                    help=f"口径预设（逗号分隔）；缺省 = 生产出齐两份榜 {list(PRODUCTION_PRESETS)}。"
                         f"可选 {sorted(PRESETS)}。显式只给一个时只产那一份（研究用）")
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
    args = ap.parse_args()

    _explicit_preproc, _explicit_sel, _explicit_out = args.preproc, args.selection_dir, args.out_tag
    names = [x.strip() for x in str(args.preset or "").split(",") if x.strip()]
    names = names or list(PRODUCTION_PRESETS)
    unknown = [n for n in names if n not in PRESETS]
    if unknown:
        ap.error(f"未知 preset {unknown}，可选 {sorted(PRESETS)}")
    if len(names) > 1 and _explicit_out:
        ap.error("--out-tag 只对单个 preset 有效；多预设各写自己的输出目录")
    args.presets = names
    preset_name = names[0]
    preset = PRESETS[preset_name]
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

    args.out_tag = args.out_tag if _explicit_out else None
    if args.market_features and _explicit_out is None:
        ap.error("--market-features 须显式配 --out-tag，避免污染生产目录")
    # 慢信号混合权重是**每个预设自己的**口径（breadth 0.5 / focus 0），
    # 只有显式 `--slow-blend` 才覆盖全部预设。
    args.slow_blend_override = args.slow_blend
    if args.slow_panels_subdir is None:
        args.slow_panels_subdir = preset.get("slow_panels_subdir", "panels_neu")
    if args.selection_dir is None:
        args.selection_dir = preset.get("selection_dir")
    if (_explicit_preproc and preset.get("preproc")
            and _explicit_preproc != preset["preproc"]
            and (_explicit_sel is None or _explicit_out is None)):
        ap.error(f"--preproc={_explicit_preproc} 与 --preset={preset_name} 不一致，须显式给 --selection-dir 与 --out-tag")

    _be, _bx = args.buffer_entry, args.buffer_exit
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

    if args.log_file:
        attach_file_log(args.log_file)
    run(args)


if __name__ == "__main__":
    main()