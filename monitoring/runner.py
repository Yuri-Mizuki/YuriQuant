"""精简版因子库健康度巡检（纯计算 + JSON 落盘，展示交给统一前端 web/）。

扫描因子库 registry（优先直读 ``reports/factor_board/cache/<name>.parquet``
的 ``ic`` 列，缺失回退 ``evals/``），按双窗口（60d / 252d）计算 IC 漂移、
触发阈值告警，输出结构化 ``factor_health.json``（及 ``snapshots.csv``）。
"""

from __future__ import annotations

import logging
import math
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from config import Config
from data.atomic_io import write_json_atomic
from monitoring.alerts import attach_alerts
from monitoring.metrics import (
    MonitorMetrics,
    compute_factor_metrics,
    data_lag_days,
    load_close_panel,
    load_returns_panel,
    load_style_covariates,
    load_trading_calendar,
)

log = logging.getLogger("monitoring")

_PANEL_FIELDS = ("coverage_recent", "monotonicity_recent", "ls_daily_recent", "stale_days")
_NEUTRAL_FIELDS = (
    "ic_neutral_mean_full",
    "ic_neutral_mean_recent",
    "ic_neutral_drift",
    "ic_neutral_retention",
    "style_exposure_ratio",
)


def _clean_num(v: Any, digits: int = 4) -> float | None:
    if v is None:
        return None
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return None if (math.isnan(f) or math.isinf(f)) else round(f, digits)


def load_ic_series(
    name: str,
    lib,
    row: pd.Series,
    board_cache_dir: Path | None,
    ic_source: str = "auto",
) -> pd.Series:
    """取因子的逐日 IC 序列（优先读因子看板缓存，缺失回退库 evals/）。"""
    if ic_source in ("auto", "board") and board_cache_dir is not None:
        p = Path(board_cache_dir) / f"{name}.parquet"
        if p.exists():
            try:
                d = pd.read_parquet(p, columns=["ic"])
            except (KeyError, ValueError):
                d = pd.DataFrame()
            if not d.empty and "ic" in d.columns:
                s = pd.to_numeric(d["ic"], errors="coerce").dropna()
                s.index = pd.to_datetime(s.index)
                return s.sort_index()
    if ic_source in ("auto", "evals"):
        ep = lib._resolve_eval_path(row)
        if ep is not None:
            try:
                d = pd.read_parquet(ep)
            except Exception:  # noqa: BLE001
                d = pd.DataFrame()
            if not d.empty and "ic" in d.columns:
                s = pd.to_numeric(d["ic"], errors="coerce").dropna()
                s.index = pd.to_datetime(s.index)
                return s.sort_index()
    return pd.Series(dtype=float)


def _build_source_summary(snapshots: list[MonitorMetrics]) -> list[dict[str, Any]]:
    groups: dict[str, list[MonitorMetrics]] = {}
    for m in snapshots:
        groups.setdefault(m.source_group, []).append(m)
    rows = []
    for grp, items in sorted(groups.items(), key=lambda kv: -len(kv[1])):
        ics_full = [abs(x.ic_mean_full) for x in items if x.ic_mean_full == x.ic_mean_full]
        ics_60 = [abs(x.ic_mean_recent) for x in items if x.ic_mean_recent == x.ic_mean_recent]
        ics_252 = [
            abs(x.ic_mean_recent_252) for x in items
            if x.ic_mean_recent_252 == x.ic_mean_recent_252
        ]
        rows.append({
            "source_group": grp,
            "n_total": len(items),
            "n_critical": sum(1 for x in items if x.status == "critical"),
            "n_warning": sum(1 for x in items if x.status == "warning"),
            "n_normal": sum(1 for x in items if x.status == "normal"),
            "median_abs_ic_full": _clean_num(np.median(ics_full)) if ics_full else None,
            "median_abs_ic_60d": _clean_num(np.median(ics_60)) if ics_60 else None,
            "median_abs_ic_252d": _clean_num(np.median(ics_252)) if ics_252 else None,
        })
    return rows


def run_monitoring(
    dataset: str = "all_a_2018_2026",
    window: int | None = None,
    window_long: int | None = None,
    as_of: str | None = None,
    factor_root: str | Path | None = None,
    cache_root: str | Path | None = None,
    ledger_root: str | Path | None = None,
    cfg: dict[str, Any] | None = None,
    style_neutral_scope: str = "none",
    pool: str = "all_a",
    base_dir: str | Path | None = None,
    ic_source: str = "auto",
    board_cache_dir: str | Path | None = None,
    panel_mode: str = "none",
    neutral_max: int = 10,
    top_alerts_limit: int = 80,
) -> dict[str, Any]:
    """跑一轮因子库健康度巡检，落盘 ``factor_health.json`` 与 ``snapshots.csv``。"""
    from research.factor_library import FactorLibrary

    conf = cfg or Config.monitoring()
    window = int(window or conf["window"])
    window_long = int(window_long or conf.get("window_long", 252))
    factor_root = Path(factor_root) if factor_root else None
    cache_root = Path(cache_root) if cache_root else Path(Config.cache()["root"])
    if panel_mode not in ("alerted", "all", "none"):
        raise ValueError(f"panel_mode 只能是 alerted/all/none，收到 {panel_mode!r}")
    if ic_source not in ("auto", "board", "evals"):
        raise ValueError(f"ic_source 只能是 auto/board/evals，收到 {ic_source!r}")

    lib = FactorLibrary(root=factor_root, dataset=dataset)
    registry = lib.list_all()
    if registry.empty:
        raise RuntimeError(f"因子库为空: dataset={dataset} root={factor_root}")

    # 基准面板路径：优先显式 base_dir，次选库 base/；仅默认生产库才回退 reports/alla_rolling/_base
    cands: list[Path | None] = [
        Path(base_dir) if base_dir else None,
        Path(lib.root) / "base",
    ]
    if factor_root is None and base_dir is None:
        cands.append(Path("reports/alla_rolling/_base"))
    base: Path | None = None
    for cand in cands:
        if cand is not None and (cand / "close_adj.parquet").exists():
            base = cand
            break

    close = load_close_panel(cache_root, pool=pool, base_dir=base)
    as_of_ts = pd.Timestamp(as_of) if as_of else close.index[-1]
    returns = load_returns_panel(close, as_of=as_of_ts)
    calendar = load_trading_calendar(cache_root)
    cal_last = calendar[-1] if len(calendar) else None
    lag_days = data_lag_days(as_of_ts)
    max_lag = int(conf.get("max_stale_days", 7))

    board_cache = (
        Path(board_cache_dir) if board_cache_dir else Path("reports/factor_board/cache")
    )
    style_cov: dict[str, pd.DataFrame] = {}
    if style_neutral_scope != "none":
        style_cov = load_style_covariates(cache_root, close, pool=pool, base_dir=base)

    snapshots: list[MonitorMetrics] = []
    ic_by_name: dict[str, pd.Series] = {}
    row_by_name: dict[str, pd.Series] = {}
    missing_ic: list[str] = []

    for _, row in registry.iterrows():
        name = row["name"]
        ic = load_ic_series(name, lib, row, board_cache, ic_source)
        if ic.empty:
            missing_ic.append(name)
            continue
        ic = ic[ic.index <= as_of_ts]
        panel = lib.get_panel(name) if panel_mode == "all" else None
        cov = style_cov if (style_cov and style_neutral_scope == "all") else None
        m = compute_factor_metrics(
            name, row, panel, ic, returns, as_of_ts,
            window=window, window_long=window_long, style_covariates=cov,
        )
        snapshots.append(attach_alerts(m, conf))
        ic_by_name[name] = ic
        row_by_name[name] = row

    n_panel_filled = 0
    n_neutral = 0
    if panel_mode == "alerted":
        neutral_names = {
            m.name
            for m in sorted(
                (x for x in snapshots if x.status == "critical"),
                key=lambda x: -abs(x.ic_mean_full) if x.ic_mean_full == x.ic_mean_full else 0.0,
            )[: max(neutral_max, 0)]
        }
        for m in snapshots:
            if not m.alerts:
                continue
            panel = lib.get_panel(m.name)
            if panel is None:
                continue
            cov_m = style_cov if (
                style_cov and style_neutral_scope == "alerted" and m.name in neutral_names
            ) else None
            full = compute_factor_metrics(
                m.name, row_by_name[m.name], panel, ic_by_name[m.name], returns,
                as_of_ts, window=window, window_long=window_long, style_covariates=cov_m,
            )
            for f in _PANEL_FIELDS:
                setattr(m, f, getattr(full, f))
            if cov_m:
                for f in _NEUTRAL_FIELDS:
                    setattr(m, f, getattr(full, f))
                n_neutral += 1
            attach_alerts(m, conf)
            n_panel_filled += 1

    out_dir = Path(ledger_root or conf["ledger_root"])
    out_dir.mkdir(parents=True, exist_ok=True)
    run_date = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    snap_df = pd.DataFrame([m.as_row() for m in snapshots])
    if not snap_df.empty:
        snap_df.insert(0, "run_date", run_date)
        snap_df.insert(1, "as_of", as_of_ts.strftime("%Y-%m-%d"))
    snapshots_path = out_dir / "snapshots.csv"
    snap_df.to_csv(snapshots_path, index=False, encoding="utf-8-sig")

    # 按级别（critical 优先）+ |全期 IC| 降序取前 top_alerts_limit 条供前端展示
    alerted = sorted(
        (m for m in snapshots if m.alerts),
        key=lambda m: (
            0 if m.status == "critical" else 1,
            -(abs(m.ic_mean_full) if m.ic_mean_full == m.ic_mean_full else 0.0),
        ),
    )
    top_alerts = [
        {
            "name": m.name,
            "source_group": m.source_group,
            "status": m.status,
            "ic_full": _clean_num(m.ic_mean_full),
            "ic_60d": _clean_num(m.ic_mean_recent),
            "ic_252d": _clean_num(m.ic_mean_recent_252),
            "ic_retention": _clean_num(m.ic_retention, 3),
            "t_nw_60d": _clean_num(m.ic_t_nw_recent, 2),
            "rules": [a["rule"] for a in m.alerts],
            "message": "；".join(a["message"] for a in m.alerts),
        }
        for m in alerted[:top_alerts_limit]
    ]

    summary: dict[str, Any] = {
        "run_date": run_date,
        "as_of": str(as_of_ts.date()),
        "dataset": dataset,
        "window": window,
        "window_long": window_long,
        "data_lag_days": lag_days,
        "data_stale": bool(lag_days > max_lag),
        "calendar_last": str(cal_last.date()) if cal_last is not None else "",
        "n_factors": len(snapshots),
        "n_models": sum(1 for m in snapshots if m.category == "model"),
        "n_critical": sum(1 for m in snapshots if m.status == "critical"),
        "n_warning": sum(1 for m in snapshots if m.status == "warning"),
        "n_normal": sum(1 for m in snapshots if m.status == "normal"),
        "n_skipped_no_ic": len(missing_ic),
        "panel_mode": panel_mode,
        "ic_source": ic_source,
        "n_panel_filled": n_panel_filled,
        "n_neutral_diagnosed": n_neutral,
        "by_source": _build_source_summary(snapshots),
        "top_alerts": top_alerts,
        "snapshots_path": str(snapshots_path),
        "json_path": str(out_dir / "factor_health.json"),
    }
    write_json_atomic(summary, out_dir / "factor_health.json")
    log.info(
        "因子健康度巡检完成: n=%d critical=%d warning=%d normal=%d (as_of=%s)",
        summary["n_factors"], summary["n_critical"],
        summary["n_warning"], summary["n_normal"], summary["as_of"],
    )
    return summary
