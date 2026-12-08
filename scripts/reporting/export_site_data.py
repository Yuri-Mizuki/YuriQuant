"""统一前端控制台的数据导出器（只吐 JSON，不含任何 HTML/CSS/JS）。

读取现有 ``reports/`` 产物与配置真源，生成 ``reports/site/data/`` 供 ``web/``
（React + Vite + ECharts 静态单页应用）消费：

- ``overview.json``         策略目录卡片 + 调度任务摘要 + 生成元信息
- ``strategies.json``       yqcore 三档净值/回撤/分年指标 + ETF 信号 + inc_pure 状态
- ``live.json``             纸面账户持仓/订单/重估水位（K8 / ETF / inc_pure）
- ``picks.json``            每日出榜与行业热度（defv / solo）
- ``factors_summary.json``  因子看板全量汇总表（读取 ``reports/factor_board/cache/_summary.csv``）
- ``monitoring.json``       生产实盘 IC / 因子库健康度
- ``attribution.json``      风格归因 + 超额归因（α/β、Brinson）
- ``timing.json``           估值定仓位面板
- ``factors/<slug>.json``   按需（``--with-factor-details``）导出降采样单因子曲线 JSON

用法::

    python -m scripts.reporting.export_site_data
    python -m scripts.reporting.export_site_data --with-factor-details
"""
from __future__ import annotations

import argparse
import json
import math
import re
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

from config import load_baselines
from data.atomic_io import write_json_atomic
from strategy.catalog import CATALOG, cards

ROOT = Path(__file__).resolve().parents[2]
REPORTS = ROOT / "reports"
DEFAULT_OUT = REPORTS / "site" / "data"


def _clean(obj: Any) -> Any:
    """递归把 NaN / Inf / numpy 标量转为合法 JSON 值。"""
    if isinstance(obj, dict):
        return {str(k): _clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_clean(v) for v in obj]
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        v = float(obj)
        return None if (math.isnan(v) or math.isinf(v)) else round(v, 6)
    if pd.isna(obj) if not isinstance(obj, (str, bytes, bool, int)) else False:
        return None
    return obj


def _read_json(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _read_csv_records(path: Path, limit: int | None = None) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    df = pd.read_csv(path)
    if limit is not None:
        df = df.head(limit)
    return _clean(df.to_dict(orient="records"))


def _latest_file(directory: Path, pattern: str) -> Path | None:
    if not directory.exists():
        return None
    files = sorted(directory.glob(pattern))
    return files[-1] if files else None


def _compute_etf_and_event_backtests() -> dict[str, Any]:
    """从策略真源现算 ETF 月频与 inc_pure 回测指标及曲线（消除前端硬编码口径）。"""
    out: dict[str, Any] = {"etf": None, "inc_pure": None}

    # 1) ETF monthly（T+1 open，口径与 strategy_home.run_profile 逐行同源）
    try:
        from backtest.engine import build_execution_split
        from backtest.metrics import drawdown_series
        from data.cache import DataCache
        from data.datasource import create_datasource
        from research.etf_rotation_engine import (
            WARMUP_BEGIN,
            build_panels,
            load_bundle,
            run_variant,
        )
        from research.etf_contest_spec import PROFILES
        from research.etf_rotation_panels import build_extra_panels, defense_level, level_from_returns

        cache = DataCache(create_datasource())
        bundle = load_bundle(cache, WARMUP_BEGIN, None)
        uni, close, amount, _bench = bundle
        raw = cache.read_daily("etf")
        rc = raw["close"].unstack("code").reindex(index=close.index, columns=close.columns)
        ro = raw["open"].unstack("code").reindex(index=close.index, columns=close.columns)
        open_adj = (ro * (close / rc)).astype(np.float32)
        panels = build_extra_panels(close, build_panels(close, amount, uni.load_list_day()), rc)
        spec = dict(PROFILES["monthly"])
        ex = pd.DataFrame({"DEF": level_from_returns(defense_level(close))}) if spec.get("defense") else None
        cl = close.join(ex) if ex is not None else close
        od = open_adj.join(ex) if ex is not None else open_adj
        r0 = run_variant(bundle, panels, spec, 20200101, None, extra_close=ex)
        spl = build_execution_split(od, cl, set(pd.DatetimeIndex(r0["rebalance_dates"])))
        r1 = run_variant(bundle, panels, spec, 20200101, None, extra_close=ex,
                         execution_split=spl, execution_shift=True)
        eq = r1["equity"].dropna()
        nav_s = eq / eq.iloc[0]
        dd_s = drawdown_series(nav_s)
        dr = eq.pct_change().dropna()
        yr_s = dr.groupby(dr.index.year).apply(lambda x: float((1 + x).prod() - 1))
        vol = float(eq.pct_change().dropna().std() * np.sqrt(252))
        ann = float(r1["annual_return"])
        out["etf"] = {
            "metrics": {
                "ann": ann,
                "sharpe": ann / vol if vol > 0 else None,
                "max_dd": float(abs(r1["max_drawdown"])),
                "vol": vol,
                "window": f"{eq.index[0].strftime('%Y-%m-%d')}..{eq.index[-1].strftime('%Y-%m-%d')}",
                "note": "单相位 k=1 现算 · T+1 open · 月频 Top3 + 逆波动 + 12% 波动目标 + 债金趋势过滤",
            },
            "nav": {
                "dates": eq.index.strftime("%Y-%m-%d").tolist(),
                "values": nav_s.tolist(),
                "dd": dd_s.tolist(),
            },
            "yearly": {str(int(y)): float(v) for y, v in yr_s.items()},
        }
    except Exception as exc:  # noqa: BLE001
        out["etf_error"] = str(exc)

    # 2) inc_pure（董监高增持，现算自 strategy.event_driven.run）
    try:
        from strategy import event_driven as evd

        r = evd.run()
        k = r["kpi"]
        out["inc_pure"] = {
            "metrics": {
                "ann_ret": float(k["ann_ret"]),
                "ann_excess_gross": float(k["ann_ex"]),
                "ann_excess_net": float(k["ann_ex_net"]),
                "t_stat": float(k["t"]),
                "sharpe": float(k["sharpe"]),
                "max_dd": float(abs(k["maxdd"])),
                "hold_days": int(r["hold"]),
                "yr_pos": k.get("yr_pos"),
                "window": f"{r['start']}..{r['end']}",
                "note": f"现算自 strategy.event_driven · T+1 开盘买入 · 持 {r['hold']} 交易日 · 胜年 {k.get('yr_pos')}",
            },
            "nav": {
                "dates": list(r["dates"]),
                "values": [float(v) for v in r["nav"]],
                "dd": [float(v) for v in r["dd"]],
            },
            "yearly": {str(y): float(v) for y, v in zip(r["years"], r["yr_strat"])},
        }
    except Exception as exc:  # noqa: BLE001
        out["inc_pure_error"] = str(exc)

    return _clean(out)


def _bench_eqw_nav() -> dict[str, Any]:
    """全A等权基准净值（bench_eqw 日收益复利，首日归一）。

    口径与 ``research.alla_common`` 的 ``bench_eqw`` 一致：全市场个股日收益截面均值
    （NaN 自动跳过），因此对 yqcore / ETF / 事件三类策略都可用，不依赖归因产物。
    """
    path = REPORTS / "alla_rolling" / "_base" / "bench_eqw.parquet"
    if not path.exists():
        return {"dates": [], "values": []}
    ret = pd.read_parquet(path)["ret"]
    ret.index = pd.to_datetime(ret.index)
    ret = ret.sort_index().fillna(0.0)
    nav = (1.0 + ret).cumprod()
    return {
        "dates": [d.strftime("%Y-%m-%d") for d in nav.index],
        "values": _clean(nav.tolist()),
    }


def build_strategies_payload(
    out_dir: Path = DEFAULT_OUT,
    recompute_live: bool = False,
) -> dict[str, Any]:
    """组装策略历史回测指标、净值/回撤曲线与 ETF/事件驱动配置。"""
    report = _read_json(REPORTS / "yqcore" / "report_native.json") or _read_json(
        REPORTS / "yqcore" / "report.json"
    ) or {}
    tiers_raw = report.get("tiers", {})

    nav_path = REPORTS / "yqcore" / "nav_native.csv"
    if not nav_path.exists():
        nav_path = REPORTS / "yqcore" / "nav.csv"
    dd_path = REPORTS / "yqcore" / "drawdown_native.csv"
    if not dd_path.exists():
        dd_path = REPORTS / "yqcore" / "drawdown.csv"

    nav_series: dict[str, Any] = {"dates": [], "series": {}}
    if nav_path.exists():
        df = pd.read_csv(nav_path)
        nav_series["dates"] = df["date"].astype(str).tolist()
        for col in df.columns:
            if col != "date":
                nav_series["series"][col] = _clean(df[col].tolist())

    dd_series: dict[str, Any] = {"dates": [], "series": {}}
    if dd_path.exists():
        df = pd.read_csv(dd_path)
        dd_series["dates"] = df["date"].astype(str).tolist()
        for col in df.columns:
            if col != "date":
                dd_series["series"][col] = _clean(df[col].tolist())

    # 从 baselines.yaml 补充 ETF / inc_pure 登记指标
    baselines = {}
    try:
        bl = load_baselines()
        for entry in bl.get("baselines", []):
            if isinstance(entry, dict) and entry.get("id"):
                baselines[entry["id"]] = entry
    except Exception:
        pass

    etf_meta = _read_json(REPORTS / "etf_champ" / "meta.json") or {}
    etf_signals = _read_csv_records(REPORTS / "etf_champ" / "signals.csv")
    etf_candidates = _read_csv_records(REPORTS / "etf_champ" / "candidates.csv")
    inc_state = _read_json(REPORTS / "inc_pure_live" / "state.json") or {}

    bt_cache = out_dir / "etf_event_backtest.json"
    live_bt = None if recompute_live else _read_json(bt_cache)
    if live_bt is None:
        live_bt = _compute_etf_and_event_backtests()
        write_json_atomic(live_bt, bt_cache)

    etf_bt = live_bt.get("etf") or {}
    inc_bt = live_bt.get("inc_pure") or {}

    return _clean({
        "meta": {
            "family": report.get("family", "yqcore"),
            "profile": report.get("profile", "production"),
            "view": report.get("view", "native"),
            "execution": report.get("execution", "open"),
            "overlay": report.get("overlay"),
            "end_align": report.get("end_align"),
        },
        "tiers": tiers_raw,
        "nav": nav_series,
        "drawdown": dd_series,
        "bench": _bench_eqw_nav(),
        "etf": {
            "meta": etf_meta,
            "signals": etf_signals,
            "candidates": etf_candidates,
            "metrics": etf_bt.get("metrics", {}),
            "nav": etf_bt.get("nav"),
            "yearly": etf_bt.get("yearly", {}),
        },
        "inc_pure": {
            "state": inc_state,
            "metrics": inc_bt.get("metrics", {}),
            "nav": inc_bt.get("nav"),
            "yearly": inc_bt.get("yearly", {}),
        },
        "baselines_index": {
            k: {
                "id": v.get("id"),
                "status": v.get("status"),
                "metrics": v.get("metrics"),
            }
            for k, v in baselines.items()
        },
    })


def build_overview_payload(
    strategies_payload: dict[str, Any],
    factors_count: int | None = None,
) -> dict[str, Any]:
    """策略总览卡片 + 计划任务摘要。"""
    tiers = strategies_payload.get("tiers", {})
    card_list: list[dict[str, Any]] = []
    for entry in cards():
        item: dict[str, Any] = {
            "key": entry.key,
            "label": entry.label,
            "kind": entry.kind,
            "runner": entry.runner,
            "report_dir": entry.report_dir,
            "order": entry.order,
        }
        if entry.key in tiers:
            t = tiers[entry.key]
            item["metrics"] = {
                "ann": t.get("ann"),
                "sharpe": t.get("sharpe"),
                "max_dd": t.get("max_dd"),
                "turnover": t.get("turnover"),
                "nhold_mean": t.get("nhold_mean"),
                "window": t.get("window"),
                "overlay": t.get("overlay"),
            }
        elif entry.key == "etf_monthly":
            em = strategies_payload["etf"].get("metrics", {})
            item["metrics"] = {
                "ann": em.get("ann"),
                "sharpe": em.get("sharpe"),
                "max_dd": em.get("max_dd"),
                "window": em.get("window"),
                "note": em.get("note"),
            }
        elif entry.key == "inc_pure":
            im = strategies_payload["inc_pure"].get("metrics", {})
            item["metrics"] = {
                # ann 统一为「策略年化收益」，净超额单独走 excess_ann，避免与 alpha/etf 卡片的 ann 语义打架
                "ann": im.get("ann_ret"),
                "excess_ann": im.get("ann_excess_net"),
                "sharpe": im.get("sharpe"),
                "max_dd": im.get("max_dd"),
                "t_stat": im.get("t_stat"),
                "window": im.get("window"),
                "note": im.get("note"),
            }
        card_list.append(item)

    # 读取 schedule.yaml 摘要
    sched_tasks: list[dict[str, Any]] = []
    sched_path = ROOT / "config" / "schedule.yaml"
    if sched_path.exists():
        raw = yaml.safe_load(sched_path.read_text(encoding="utf-8")) or {}
        for t in raw.get("tasks", []):
            sched_tasks.append({
                "key": t.get("key"),
                "name": t.get("name"),
                "status": t.get("status"),
                "system": t.get("system"),
                "time": t.get("time"),
                "schedule": t.get("schedule"),
                "description": t.get("description"),
            })

    # 因子库规模摘要
    fb_meta = _read_json(REPORTS / "factor_board" / "cache" / "_meta.json") or {}

    return _clean({
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "cards": card_list,
        "catalog_count": len(CATALOG),
        "factor_board_meta": {
            "n_cached": factors_count if factors_count is not None else fb_meta.get("n_cached", 0),
            "data_end": fb_meta.get("data_end"),
            "created_at": fb_meta.get("created_at"),
        },
        "schedule": sched_tasks,
    })


def _snapshot_history(paper_dir: Path, tier: str | None = None, limit: int = 60) -> list[dict[str, Any]]:
    """扫描持久化纸面账本快照（``paper_<tier>_<ds>.json``），供前端历史期切换。

    若目录内已有新版 ``PaperLedger`` 快照，自动过滤掉改造前旧全历史重放
    （``run_tier_backtest``）遗留的快照，避免口径混杂。
    """
    if not paper_dir.exists():
        return []
    pattern = f"paper_{tier}_*.json" if tier else "paper_*.json"
    paper = sorted(paper_dir.glob(pattern))
    raw_items: list[tuple[str, dict[str, Any]]] = [
        (pf.stem.rsplit("_", 1)[-1], _read_json(pf) or {}) for pf in paper
    ]
    has_ledger = any("PaperLedger" in str(m.get("source", "")) for _, m in raw_items)
    found = [
        (ds, m) for ds, m in raw_items
        if (not has_ledger) or ("PaperLedger" in str(m.get("source", "")))
    ]
    found.sort(key=lambda x: x[0])
    snaps: list[dict[str, Any]] = []
    for ds, meta in found[-limit:]:
        snaps.append({
            "date": ds,
            "meta": meta,
            "holdings": _read_csv_records(paper_dir / f"holdings_{ds}.csv"),
            "orders": _read_csv_records(paper_dir / f"orders_{ds}.csv"),
        })
    return snaps


def _event_trade_history(orders_dir: Path, limit: int = 120) -> list[dict[str, Any]]:
    """汇总事件账户逐日 buy_/sell_ 流水，按交易日倒序。"""
    if not orders_dir.exists():
        return []
    dates = sorted({p.stem.split("_", 1)[1] for p in orders_dir.glob("*.csv") if "_" in p.name})[-limit:]
    out: list[dict[str, Any]] = []
    for ds in reversed(dates):
        rows: list[dict[str, Any]] = []
        for side in ("buy", "sell"):
            p = orders_dir / f"{side}_{ds}.csv"
            if not p.exists():
                continue
            for r in _read_csv_records(p):
                r["side"] = side
                rows.append(r)
        if rows:
            out.append({"date": ds, "rows": rows})
    return out


def _ledger_trade_history(trades_csv: Path, limit: int = 120) -> list[dict[str, Any]]:
    """汇总纸面账本 ``trades_<tier>.csv`` 逐日买卖流水，按成交日倒序。"""
    rows = _read_csv_records(trades_csv)
    if not rows:
        return []
    by_date: dict[str, list[dict[str, Any]]] = {}
    for r in rows:
        d = str(r.get("date") or "")
        if not d:
            continue
        cost_v = r.get("cost")
        cost_str = f"费 {float(cost_v):.2f}" if isinstance(cost_v, (int, float)) else ""
        reason = str(r.get("reason") or "")
        note = " · ".join(x for x in (reason, cost_str) if x)
        by_date.setdefault(d, []).append({
            "side": str(r.get("side") or "").lower(),
            "code": str(r.get("code") or ""),
            "name": str(r.get("name") or ""),
            "shares": r.get("shares"),
            "px_ref": r.get("price"),
            "amount": r.get("amount"),
            "buy_date": r.get("signal_date"),
            "note": note or None,
        })
    dates = sorted(by_date.keys())[-limit:]
    return [{"date": d, "rows": by_date[d]} for d in reversed(dates)]


def _build_yqcore_paper_account(
    tier: str,
    label: str,
    paper_dir: Path,
) -> dict[str, Any] | None:
    """读取单个 yqcore 档位的 PaperLedger 持久化账本产物。"""
    pmeta_file = _latest_file(paper_dir, f"paper_{tier}_*.json")
    if pmeta_file is None:
        return None
    pm = _read_json(pmeta_file) or {}
    ds = str(pm.get("asof", "")).replace("-", "")
    eq_rows = [
        r for r in _read_csv_records(paper_dir / f"equity_{tier}.csv")
        if str(r.get("date", "")) >= str(pm.get("since", ""))
    ]
    paper_trades = _ledger_trade_history(paper_dir / f"trades_{tier}.csv")
    return {
        "key": tier,
        "label": label,
        "kind": "alpha",
        "meta": {
            "signal_date": pm.get("signal_date"),
            "exec_date": pm.get("exec_date"),
            "mark_date": pm.get("mark_date"),
            "capital": pm.get("capital"),
            "equity": pm.get("equity"),
            "cash": pm.get("cash"),
            "n_holdings": pm.get("n_holdings"),
            "cash_ratio": pm.get("cash_ratio"),
            "portfolio_ret": pm.get("portfolio_ret"),
            "overlay": pm.get("overlay"),
            "overlay_weight": pm.get("overlay_weight"),
            "has_pending_orders": pm.get("has_pending_orders"),
            "pending_signal_date": pm.get("pending_signal_date"),
            "signal_panel_date": pm.get("signal_panel_date"),
            "price_last_date": pm.get("price_last_date"),
            "signal_lag_days": pm.get("signal_lag_days"),
            "signal_missing_n": pm.get("signal_missing_n"),
            "signal_missing_dates": pm.get("signal_missing_dates"),
            "since": pm.get("since"),
            "ann": pm.get("ann"),
            "vol": pm.get("vol"),
            "sharpe": pm.get("sharpe"),
            "max_dd": pm.get("max_dd"),
            "source": pm.get("source"),
        },
        "holdings": _read_csv_records(paper_dir / f"holdings_{ds}.csv"),
        "orders": _read_csv_records(paper_dir / f"orders_{ds}.csv"),
        "pending_orders": (
            _read_csv_records(paper_dir / f"pending_orders_{ds}.csv")
            if pm.get("has_pending_orders") else []
        ),
        "trades": paper_trades,
        "equity": {
            "dates": [r["date"] for r in eq_rows],
            "values": [r["nav"] for r in eq_rows],
            "dd": [r["dd"] for r in eq_rows],
        },
        "history": _snapshot_history(paper_dir, tier=tier),
    }


def build_live_payload() -> dict[str, Any]:
    """纸面模拟持仓账户（yqcore 三档 + ETF 共用 PaperLedger 导出；inc_pure 为事件到期队列）。"""
    accounts: list[dict[str, Any]] = []

    # 1. 定期再平衡策略（yqcore 三档 + ETF monthly 全部共用 PaperLedger 产物与导出器）
    paper_root = REPORTS / "yqcore" / "live" / "paper"
    for tier, label, pdir in (
        ("yqcore-focus-k8", "股票多因子 · K8 纸面账户", paper_root),
        ("yqcore-focus-k15", "股票多因子 · K15 纸面账户", paper_root / "yqcore-focus-k15"),
        ("yqcore-breadth", "股票多因子 · 广度档纸面账户", paper_root / "yqcore-breadth"),
        ("etf_monthly", "ETF 多资产轮动 · 纸面账户", REPORTS / "etf_champ" / "live"),
    ):
        acc = _build_yqcore_paper_account(tier, label, pdir)
        if acc is not None:
            accounts.append(acc)

    # 2. inc_pure（事件驱动按批次到期卖出）
    inc_state = _read_json(REPORTS / "inc_pure_live" / "state.json")
    if inc_state is not None:
        accounts.append({
            "key": "inc_pure",
            "label": "事件驱动 · 董监高增持（H=20）",
            "kind": "event",
            "meta": {
                "asof": inc_state.get("asof"),
                "capital": inc_state.get("capital"),
                "cash": inc_state.get("cash"),
                "n_positions": len(inc_state.get("positions", [])),
            },
            "holdings": inc_state.get("positions", []),
            "trades": _event_trade_history(REPORTS / "inc_pure_live" / "orders"),
        })

    return _clean({"accounts": accounts})


def build_picks_payload() -> dict[str, Any]:
    """扫描每日出榜目录（defv / solo），输出最近多期出榜与行业分布。"""
    tracks: list[dict[str, Any]] = []
    for key, label, dirname in (
        ("defv", "定版广度出榜（dingban）", "alla_daily_defv"),
        ("solo_f50", "集中档出榜（solo f50）", "alla_daily_solo_f50"),
    ):
        d = REPORTS / dirname
        if not d.exists():
            continue
        pick_files = sorted(d.glob("picks_*.csv"))
        if not pick_files:
            continue
        dates = []
        by_date: dict[str, Any] = {}
        # 保留最近 10 期，避免 JSON 过大
        for pf in pick_files[-10:]:
            m = re.search(r"picks_(\d{8})\.csv$", pf.name)
            if not m:
                continue
            ds = m.group(1)
            dates.append(ds)
            picks_rows = _read_csv_records(pf, limit=120)
            ind_file = d / f"industry_rank_{ds}.csv"
            ind_rows = []
            if ind_file.exists():
                idf = pd.read_csv(ind_file)
                if "level" in idf.columns:
                    idf = idf[idf["level"] == "L1"]
                ind_rows = _clean(idf.head(31).to_dict(orient="records"))
            by_date[ds] = {
                "picks": picks_rows,
                "industry_rank": ind_rows,
            }
        dates.reverse()  # 最新期在前
        tracks.append({
            "key": key,
            "label": label,
            "dates": dates,
            "by_date": by_date,
        })
    return _clean({"tracks": tracks})


def build_factors_summary_payload() -> dict[str, Any]:
    """把 factor_board/cache/_summary.csv 精简为前端表格 JSON。"""
    cache_dir = REPORTS / "factor_board" / "cache"
    summary_csv = cache_dir / "_summary.csv"
    meta = _read_json(cache_dir / "_meta.json") or {}
    if not summary_csv.exists():
        return {"meta": meta, "families": [], "factors": []}

    df = pd.read_csv(summary_csv)
    keep_base = [
        "name", "family", "degenerate", "source", "label",
        "formula", "coverage", "n_days", "start", "end",
    ]
    # 选取前端切换窗（1y/3y/5y/all）最核心列，控制 JSON 体积在 ~1MB 内
    keep_metrics = []
    for w in ("1y", "3y", "5y", "all"):
        for pref in ("q1_net", "q5_net"):
            for col in ("ann", "excess_ann", "sharpe", "mdd", "turnover"):
                c = f"{pref}_{w}_{col}"
                if c in df.columns:
                    keep_metrics.append(c)
        for col in ("ic_mean", "ic_ir", "ic_t", "ic_win"):
            for h_sfx in ("", "_h5", "_h20"):
                c = f"{col}{h_sfx}_{w}" if h_sfx else f"{w}_{col}"
                if c in df.columns:
                    keep_metrics.append(c)
        for c in (f"ic_{w}_mean", f"ic_{w}_ir", f"ic_{w}_t", f"ic_{w}_win",
                  f"ic_h1_{w}_mean", f"ic_h5_{w}_mean", f"ic_h20_{w}_mean",
                  f"ic_h1_{w}_ir", f"ic_h5_{w}_ir", f"ic_h20_{w}_ir"):
            if c in df.columns and c not in keep_metrics:
                keep_metrics.append(c)

    # 兜底：保留所有 ic_* 列中 1y/3y/5y/all 的均值和 IR
    for c in df.columns:
        if c not in keep_base and c not in keep_metrics:
            if any(c.startswith(p) for p in ("ic_", "h1_", "h5_", "h20_")) and any(
                k in c for k in ("mean", "ir", "t", "win")
            ):
                keep_metrics.append(c)

    cols = [c for c in keep_base if c in df.columns] + keep_metrics
    sub = df[cols].copy()
    families = sorted(sub["family"].dropna().astype(str).unique().tolist()) if "family" in sub.columns else []
    return _clean({
        "meta": {
            "data_end": meta.get("data_end"),
            "created_at": meta.get("created_at"),
            "n_cached": int(len(sub)),
        },
        "families": families,
        "columns": cols,
        "factors": sub.to_dict(orient="records"),
    })


_SW_L1_NAMES: dict[str, str] = {
    "801010.SI": "农林牧渔", "801020.SI": "采掘", "801030.SI": "基础化工",
    "801040.SI": "钢铁", "801050.SI": "有色金属", "801080.SI": "电子",
    "801110.SI": "家用电器", "801120.SI": "食品饮料", "801130.SI": "纺织服饰",
    "801140.SI": "轻工制造", "801150.SI": "医药生物", "801160.SI": "公用事业",
    "801170.SI": "交通运输", "801180.SI": "房地产", "801200.SI": "商贸零售",
    "801210.SI": "社会服务", "801230.SI": "综合", "801710.SI": "建筑材料",
    "801720.SI": "建筑装饰", "801730.SI": "电力设备", "801740.SI": "国防军工",
    "801750.SI": "计算机", "801760.SI": "传媒", "801770.SI": "通信",
    "801780.SI": "银行", "801790.SI": "非银金融", "801880.SI": "汽车",
    "801890.SI": "机械设备", "801950.SI": "煤炭", "801960.SI": "石油石化",
    "801970.SI": "环保", "801980.SI": "美容护理",
}


def build_single_factor_detail(slug: str, cache_dir: Path | None = None) -> dict[str, Any] | None:
    """按需构造单个因子的交互详情 JSON（净值曲线周频降采样 + 月度 IC + 行业 IC）。"""
    cdir = cache_dir or (REPORTS / "factor_board" / "cache")
    jpath = cdir / f"{slug}.json"
    ppath = cdir / f"{slug}.parquet"
    meta = _read_json(jpath)
    if meta is None:
        return None

    curves: dict[str, Any] = {"dates": [], "q1_net": [], "q5_net": [], "q1_gross": [], "q5_gross": []}
    monthly_ic: dict[str, Any] = {"months": [], "ic": [], "ic_h5": [], "ic_h20": []}
    if ppath.exists():
        df = pd.read_parquet(ppath)
        if not isinstance(df.index, pd.DatetimeIndex):
            df.index = pd.to_datetime(df.index)
        # 净值曲线降采样到周频（约 380 点，交互流畅且单文件极小）
        wk = df.resample("W-FRI").last().dropna(how="all")
        curves["dates"] = wk.index.strftime("%Y-%m-%d").tolist()
        for src_col, dst_col in (
            ("nav_q1_net", "q1_net"),
            ("nav_q5_net", "q5_net"),
            ("nav_q1_gross", "q1_gross"),
            ("nav_q5_gross", "q5_gross"),
        ):
            if src_col in wk.columns:
                curves[dst_col] = _clean(wk[src_col].tolist())

        # 月度平均 IC 柱状图
        mo = df[[c for c in ("ic", "ic_h5", "ic_h20") if c in df.columns]].resample("ME").mean()
        monthly_ic["months"] = mo.index.strftime("%Y-%m").tolist()
        for col in ("ic", "ic_h5", "ic_h20"):
            if col in mo.columns:
                monthly_ic[col] = _clean(mo[col].tolist())

    raw_ind = meta.get("industry_ic", {}) or {}
    ind_named = {_SW_L1_NAMES.get(k, k): v for k, v in raw_ind.items()}

    return _clean({
        "name": meta.get("name", slug),
        "start": meta.get("start"),
        "end": meta.get("end"),
        "n_days": meta.get("n_days"),
        "degenerate": meta.get("degenerate", False),
        "ic": meta.get("ic", {}),
        "ic_by_h": meta.get("ic_by_h", {}),
        "metrics": meta.get("metrics", {}),
        "turnover": meta.get("turnover", {}),
        "industry_ic": ind_named,
        "curves": curves,
        "monthly_ic": monthly_ic,
    })


def _style_dir() -> Path:
    """风格归因产物目录：现行目录优先，缺失时回退归档目录。"""
    cur = REPORTS / "style_attribution"
    return cur if (cur / "attribution.csv").exists() else REPORTS / "archive" / "style_attribution"


def build_attribution_payload() -> dict[str, Any]:
    """风格归因（Barra 时序回归 + 持仓暴露）与超额归因（α/β + Brinson），输出 ``attribution.json``。"""
    sdir = _style_dir()
    style: dict[str, Any] = {}
    att_csv, beta_csv = sdir / "attribution.csv", sdir / "betas.csv"
    if att_csv.exists():
        att = pd.read_csv(att_csv)
        betas = pd.read_csv(beta_csv) if beta_csv.exists() else pd.DataFrame()
        for tier, g in att.groupby("tier"):
            models = [{
                "model": str(r.model).split("_", 1)[-1],
                "alpha_ann": r.alpha_ann, "t_alpha": r.t_alpha,
                "beta_mkt": r.beta_mkt, "r2": r.r2,
            } for r in g.itertuples()]
            core = []
            if not betas.empty:
                b = betas[(betas.tier == tier) & betas.model.str.startswith("M2")]
                core = [{"factor": r.factor, "beta": r.beta, "t": r.t,
                         "carry_ann": r.carry_ann} for r in b.itertuples()]
            style[str(tier)] = {"models": models, "core_betas": core}

    exposure: dict[str, Any] = {}
    exp_csv = REPORTS / "style_exposure" / "exposure_snapshot.csv"
    if exp_csv.exists():
        ex = pd.read_csv(exp_csv)
        for tier, g in ex.groupby("tier"):
            exposure[str(tier)] = {
                "date": str(g["date"].iloc[0]),
                "n_hold": int(g["n_hold"].iloc[0]),
                "items": [{"var": r.var, "exposure": r.exposure, "z": r.z, "p": r.p}
                          for r in g.itertuples()],
            }

    excess = _read_json(REPORTS / "excess_attribution" / "attribution.json") or {}
    for t in (excess.get("tiers") or {}).values():
        # 上证基准序列在 _base 中覆盖稀疏（n 远小于交易日数），样本不足的回归不展示
        t["alpha_beta"] = [r for r in t.get("alpha_beta", []) if (r.get("n") or 0) >= 250]
        for row in t.get("brinson_industry", []):
            row["industry"] = _SW_L1_NAMES.get(row["industry"], row["industry"])

    return _clean({
        "style": style,
        "exposure": exposure,
        "excess": excess,
    })


def build_timing_payload() -> dict[str, Any]:
    """估值定仓位面板（``scripts.timing.valuation_position_rule`` 产出的 ``panel.json``）。"""
    data = _read_json(REPORTS / "valuation_position_rule" / "panel.json")
    return _clean({"available": data is not None, **(data or {})})


def build_monitoring_payload() -> dict[str, Any]:
    """汇总生产实盘 IC/风格暴露 + 因子库 IC 漂移巡检，输出 ``monitoring.json``。"""
    mon_dir = REPORTS / "monitoring"
    prod_csv = mon_dir / "production_ic_daily.csv"
    fh_json = mon_dir / "factor_health.json"

    prod_ic: dict[str, Any] = {"available": False, "status": "warning", "alerts": []}
    if prod_csv.exists():
        try:
            from monitoring.production_ic import build_production_ic_payload

            df = pd.read_csv(prod_csv)
            prod_ic = build_production_ic_payload(df)
        except Exception as exc:  # noqa: BLE001
            prod_ic = {
                "available": False,
                "status": "warning",
                "alerts": [{"rule": "load_error", "level": "warning", "message": str(exc)[:160]}],
            }

    factor_health = _read_json(fh_json) or {"available": False}
    if "n_factors" in factor_health:
        factor_health["available"] = True

    return _clean({
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M"),
        "production_ic": prod_ic,
        "factor_health": factor_health,
    })


def export_all(
    out_dir: Path = DEFAULT_OUT,
    with_factor_details: bool = False,
    recompute_live: bool = False,
) -> dict[str, Any]:
    """导出整套控制台数据 JSON。"""
    t0 = time.time()
    out_dir.mkdir(parents=True, exist_ok=True)

    strategies = build_strategies_payload(out_dir=out_dir, recompute_live=recompute_live)
    live = build_live_payload()
    picks = build_picks_payload()
    factors_summary = build_factors_summary_payload()
    monitoring = build_monitoring_payload()
    overview = build_overview_payload(strategies, factors_count=len(factors_summary.get("factors", [])))

    write_json_atomic(overview, out_dir / "overview.json")
    write_json_atomic(strategies, out_dir / "strategies.json")
    write_json_atomic(live, out_dir / "live.json")
    write_json_atomic(picks, out_dir / "picks.json")
    write_json_atomic(factors_summary, out_dir / "factors_summary.json")
    write_json_atomic(monitoring, out_dir / "monitoring.json")
    write_json_atomic(build_attribution_payload(), out_dir / "attribution.json")
    write_json_atomic(build_timing_payload(), out_dir / "timing.json")

    n_details = 0
    if with_factor_details:
        fdir = out_dir / "factors"
        fdir.mkdir(parents=True, exist_ok=True)
        cdir = REPORTS / "factor_board" / "cache"
        for jf in sorted(cdir.glob("*.json")):
            if jf.name.startswith("_"):
                continue
            detail = build_single_factor_detail(jf.stem, cdir)
            if detail is not None:
                write_json_atomic(detail, fdir / f"{jf.stem}.json")
                n_details += 1

    return {
        "out_dir": str(out_dir),
        "n_cards": len(overview["cards"]),
        "n_live_accounts": len(live["accounts"]),
        "n_factors": len(factors_summary.get("factors", [])),
        "n_factor_details": n_details,
        "elapsed_s": round(time.time() - t0, 2),
    }


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="导出 YuriQuant 前端控制台纯 JSON 数据")
    ap.add_argument("--out", default=str(DEFAULT_OUT), help="输出目录（默认 reports/site/data）")
    ap.add_argument("--with-factor-details", action="store_true",
                    help="同时预生成所有单因子降采样详情 JSON（离线纯静态部署用）")
    ap.add_argument("--recompute-live", action="store_true",
                    help="强制重算 ETF 与 inc_pure 实时回测曲线并刷新缓存")
    args = ap.parse_args(argv)
    info = export_all(
        Path(args.out),
        with_factor_details=args.with_factor_details,
        recompute_live=args.recompute_live,
    )
    print(json.dumps(info, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
