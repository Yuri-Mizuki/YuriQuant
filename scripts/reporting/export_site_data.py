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
        from research.etf_contest_spec import PROFILES
        from research.etf_rotation_engine import (
            WARMUP_BEGIN,
            build_panels,
            load_bundle,
            run_variant,
        )
        from research.etf_rotation_panels import (
            build_extra_panels,
            defense_level,
            level_from_returns,
        )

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
                "note": "单相位 k=1 现算 · T+1 open · 月频 Top3 + 逆波动 + 12% 波动目标 + 债金趋势过滤(511260+518880)",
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
                "note": f"现算自 strategy.event_driven（逐日扣费净值 13.5bp 单边）· T+1 开盘买入 · 持 {r['hold']} 交易日 · 胜年 {k.get('yr_pos')}",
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


def _bench_aligned(dates: list[str]) -> list[float | None]:
    """全A等权基准净值，对齐到给定日期并以**首日归一为 1.0**（与账户 NAV 同起点）。

    账户 NAV 是开仓以来累计（首日=1.0），基准必须同样从首日重新起算，
    否则两条线不在同一坐标系，看起来的「超额」全是起点差。
    某日缺基准时前向填充，避免曲线出现断点。
    """
    nav = _bench_eqw_nav()
    if not nav["dates"] or not dates:
        return []
    s = pd.Series(nav["values"], index=pd.to_datetime(nav["dates"])).sort_index()
    idx = pd.to_datetime(dates)
    s = s.reindex(s.index.union(idx)).ffill()
    base = s.reindex([idx[0]]).iloc[0]
    if not np.isfinite(base) or base == 0:
        return []
    return [
        None if not np.isfinite(v) else round(float(v / base), 6)
        for v in s.reindex(idx).values
    ]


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


def _trim_pre_invest_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """去掉建仓前的全现金日（``invested_ratio == 0``），净值曲线从建仓当天起画。

    账本从账户起始日就开始记日净值，但要等到**第一个调仓锚点**才有仓位，
    中间这段净值恒为 1.0（breadth rev6 重建后曾出现 12-01~12-07 共 6 个空仓日）。
    画进曲线只会把累计收益摊平、年化被日历天数稀释，读起来像"策略不赚钱"。
    只裁**开头**连续的空仓段；中途空仓（如 overlay 全减仓）保留。

    保留**一个**空仓日作为基线锚点（``rows[i-1]``）：``nav`` 是绝对净值（1.0=本金），
    建仓当天往往已经带着盈亏（breadth 12-08 开盘建仓、收盘 +3.48%）。若把基线一起
    裁掉，曲线首点就是 1.0348，任何"首点归一"的读法都会把这 3.48pp 抹掉，
    4.76% 的账户收益会显示成 1.23%。留一个 1.0 的锚点，图上、顶部指标、区间统计
    才对得上同一个数。
    """
    for i, r in enumerate(rows):
        try:
            inv = float(r.get("invested_ratio"))
        except (TypeError, ValueError):
            return rows           # 老产物无该列：不动，避免误删有效历史
        if inv > 0:
            return rows[max(i - 1, 0):]   # 留一个 1.0 的空仓基线，别把建仓日盈亏吃掉
    return rows


def _build_paper_account(
    tier: str,
    label: str,
    paper_dir: Path,
    *,
    kind: str = "alpha",
) -> dict[str, Any] | None:
    """读取单个定期再平衡策略的 PaperLedger 持久化账本产物（股票三档 + ETF monthly 共用）。"""
    pmeta_file = _latest_file(paper_dir, f"paper_{tier}_*.json")
    if pmeta_file is None:
        return None
    pm = _read_json(pmeta_file) or {}
    ds = str(pm.get("asof", "")).replace("-", "")
    eq_rows = _trim_pre_invest_rows([
        r for r in _read_csv_records(paper_dir / f"equity_{tier}.csv")
        if str(r.get("date", "")) >= str(pm.get("since", ""))
    ])
    paper_trades = _ledger_trade_history(paper_dir / f"trades_{tier}.csv")
    return {
        "key": tier,
        "label": label,
        "kind": kind,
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
            # 账户起始日（=账本 since），不是曲线首点：曲线被裁剪到建仓日后，
            # 仍要能用「权益/本金-1」解释累计收益。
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
            "bench": _bench_aligned([r["date"] for r in eq_rows]),
            "bench_label": "全A等权",
        },
        "history": _snapshot_history(paper_dir, tier=tier),
    }


def build_live_payload() -> dict[str, Any]:
    """纸面模拟持仓账户（yqcore 三档 + ETF 共用 PaperLedger 导出；inc_pure 为事件到期队列）。"""
    accounts: list[dict[str, Any]] = []

    # 1. 定期再平衡策略（yqcore 三档 + ETF monthly 全部共用 PaperLedger 产物与导出器）
    paper_root = REPORTS / "yqcore" / "live" / "paper"
    for tier, label, pdir, kind in (
        ("yqcore-focus-k8", "股票多因子 · K8 纸面账户", paper_root, "alpha"),
        ("yqcore-focus-k15", "股票多因子 · K15 纸面账户", paper_root / "yqcore-focus-k15", "alpha"),
        ("yqcore-breadth", "股票多因子 · 广度档纸面账户", paper_root / "yqcore-breadth", "alpha"),
        ("etf_monthly", "ETF 多资产轮动 · 纸面账户", REPORTS / "etf_champ" / "live", "etf"),
    ):
        acc = _build_paper_account(tier, label, pdir, kind=kind)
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


def _load_stock_meta_tables() -> tuple[dict[str, str], dict[str, str], pd.DataFrame | None, pd.DataFrame | None]:
    """加载代码→名称、申万一级代码→中文名、PIT 行业面板、同日可买掩码（按策略派生出榜共用）。"""
    from config import Config
    from research.alla_common import BASE_DIR

    cache_root = Path(str(Config.cache()["root"]))
    names: dict[str, str] = {}
    ci = cache_root / "code_info.parquet"
    if ci.exists():
        try:
            cdf = pd.read_parquet(ci, columns=["symbol"])
            for code, sym in zip(cdf.index.astype(str), cdf["symbol"]):
                if pd.notna(sym) and str(sym).strip():
                    names[code] = str(sym).strip()
        except Exception:  # noqa: BLE001
            pass

    ind_code_to_name: dict[str, str] = {}
    il1_path = cache_root / "industry_classification_level1.parquet"
    if il1_path.exists():
        try:
            idf = pd.read_parquet(il1_path, columns=["industry_code", "industry_name"]).dropna()
            for ic, inm in zip(idf["industry_code"].astype(str), idf["industry_name"].astype(str)):
                if ic and inm:
                    ind_code_to_name[ic] = inm
        except Exception:  # noqa: BLE001
            pass

    ind_panel: pd.DataFrame | None = None
    ind_fp = BASE_DIR / "industry.parquet"
    if ind_fp.exists():
        ind_panel = pd.read_parquet(ind_fp)
        ind_panel.index = pd.DatetimeIndex(ind_panel.index).normalize()

    buyable_panel: pd.DataFrame | None = None
    for mname in ("buyable_mask_same_day.parquet", "tradable_mask_same_day.parquet", "buyable_mask.parquet"):
        mfp = BASE_DIR / mname
        if mfp.exists():
            buyable_panel = pd.read_parquet(mfp)
            buyable_panel.index = pd.DatetimeIndex(buyable_panel.index).normalize()
            break

    return names, ind_code_to_name, ind_panel, buyable_panel


def _held_codes_by_strategy(live_payload: dict[str, Any] | None) -> dict[str, set[str]]:
    """从 live 账本载荷提取每个策略当前持仓代码集合。"""
    out: dict[str, set[str]] = {}
    if not live_payload:
        return out
    for acc in live_payload.get("accounts", []):
        key = str(acc.get("key") or "")
        if not key:
            continue
        out[key] = {
            str(h.get("code") or "")
            for h in (acc.get("holdings") or [])
            if str(h.get("code") or "")
        }
    return out


def _rule_summary_for_tier(spec: Any) -> str:
    """将 strategy.registry.TierSpec 转为简洁规则摘要。"""
    p = spec.params or {}
    parts: list[str] = []
    if "k" in p:
        k = int(p["k"])
        ex = int(round(k * float(p.get("exit_mult", 1.0))))
        parts.append(f"Top {k} · 缓冲 {ex}")
    elif "frac_entry" in p:
        parts.append(f"Top {int(round(float(p['frac_entry']) * 100))}% · 缓冲 {int(round(float(p.get('frac_exit', 0.4)) * 100))}%")
    if p.get("max_per_sector"):
        parts.append(f"每行业≤{int(p['max_per_sector'])}")
    boards = tuple(p.get("exclude_boards") or ())
    if boards:
        bmap = {"star": "科创", "bj": "北交", "chinext": "创业板", "cyb": "创业板"}
        btxt = "/".join(bmap.get(str(b).lower(), str(b)) for b in boards)
        parts.append(f"剔{btxt}")
    freq_map = {"M": "月频", "2W": "双周频", "W": "周频"}
    parts.append(freq_map.get(spec.rebalance_freq, spec.rebalance_freq))
    return " · ".join(parts)


def _build_alpha_strategy_picks(
    tier_key: str,
    *,
    panel_cache: dict[str, pd.DataFrame],
    names: dict[str, str],
    ind_code_to_name: dict[str, str],
    ind_panel: pd.DataFrame | None,
    buyable_panel: pd.DataFrame | None,
    held_codes: set[str],
    n_dates: int = 10,
) -> dict[str, Any] | None:
    """按 strategy/registry 规则直接从 signal_daily 面板派生单个全A档位的打分出榜。"""
    from research.focus_portfolio import DEFAULT_PRED_DIR
    from research.signal_daily import PANELS as SIG_PANELS
    from research.signal_daily import pred_dir_of
    from strategy.cross_section import filter_excluded_boards
    from strategy.registry import get_tier

    spec = get_tier(tier_key)
    skey = spec.signal_key
    if skey not in SIG_PANELS:
        return None
    if skey not in panel_cache:
        fp = pred_dir_of(DEFAULT_PRED_DIR) / SIG_PANELS[skey]
        if not fp.exists():
            return None
        df = pd.read_parquet(fp)
        df.index = pd.DatetimeIndex(df.index).normalize()
        panel_cache[skey] = df
    panel = panel_cache[skey]
    if panel.empty:
        return None

    # 仅保留非全空日期的最近 n_dates 日
    non_empty_idx = panel.index[panel.notna().any(axis=1)]
    tail_dates = list(non_empty_idx[-n_dates:])
    if not tail_dates:
        return None

    params = spec.params or {}
    exclude_boards = tuple(params.get("exclude_boards") or ())
    max_per_sector = int(params["max_per_sector"]) if params.get("max_per_sector") else None
    is_topk = "k" in params
    k_entry = int(params["k"]) if is_topk else 0
    k_exit = int(round(k_entry * float(params.get("exit_mult", 1.0)))) if is_topk else 0
    frac_entry = float(params.get("frac_entry", 0.08))
    frac_exit = float(params.get("frac_exit", 0.40))
    row_limit = 60 if is_topk else 120
    latest_ts = tail_dates[-1]

    dates_str: list[str] = []
    by_date: dict[str, Any] = {}
    for ts in reversed(tail_dates):
        ds = ts.strftime("%Y%m%d")
        s = panel.loc[ts].dropna().astype(float)
        if exclude_boards:
            s = filter_excluded_boards(s, exclude_boards)
        if s.empty:
            continue
        s = s.sort_values(ascending=False)
        n_total = len(s)
        pct_ranks = s.rank(pct=True)

        # 当日可交易掩码 & PIT 行业
        buy_row = None
        if buyable_panel is not None:
            valid_b = buyable_panel.index[buyable_panel.index <= ts]
            if len(valid_b):
                buy_row = buyable_panel.loc[valid_b[-1]]
        ind_row = None
        if ind_panel is not None:
            valid_i = ind_panel.index[ind_panel.index <= ts]
            if len(valid_i):
                ind_row = ind_panel.loc[valid_i[-1]]

        # 统计可交易、目标池、缓冲区、行业上限拦截（仅最新期标注当前实盘持仓）
        is_latest = (ts == latest_ts)
        n_tradable = 0
        n_entry = 0
        n_buffer = 0
        n_capped = 0
        sec_counts: dict[str, int] = {}
        ind_agg: dict[str, list[tuple[str, str]]] = {}
        rows: list[dict[str, Any]] = []

        entry_cut = k_entry if is_topk else max(1, int(round(n_total * frac_entry)))
        buffer_cut = k_exit if is_topk else max(entry_cut, int(round(n_total * frac_exit)))
        ind_pool_cut = max(buffer_cut, 30) if is_topk else entry_cut

        for rank_idx, (code, score_val) in enumerate(s.items(), start=1):
            code_s = str(code)
            tradable = True
            if buy_row is not None and code_s in buy_row.index:
                v = buy_row.loc[code_s]
                tradable = bool(v) if pd.notna(v) else False
            if tradable:
                n_tradable += 1

            raw_ic = str(ind_row.loc[code_s]).strip() if (ind_row is not None and code_s in ind_row.index and pd.notna(ind_row.loc[code_s])) else ""
            ind_name = ind_code_to_name.get(raw_ic, raw_ic or "未知")
            nm = names.get(code_s, "")

            if rank_idx <= entry_cut:
                zone = "entry"
                n_entry += 1
            elif rank_idx <= buffer_cut:
                zone = "buffer"
                n_buffer += 1
            else:
                zone = "candidate"

            sector_capped = False
            if max_per_sector is not None and tradable and rank_idx <= buffer_cut:
                cnt = sec_counts.get(ind_name, 0)
                if cnt >= max_per_sector:
                    sector_capped = True
                    n_capped += 1
                else:
                    sec_counts[ind_name] = cnt + 1

            if rank_idx <= ind_pool_cut:
                ind_agg.setdefault(ind_name, []).append((code_s, nm))

            held = bool(is_latest and code_s in held_codes)
            if not tradable:
                status = "不可买"
            elif held:
                status = "持仓中"
            elif sector_capped:
                status = "行业上限"
            elif zone == "entry":
                status = "目标池"
            elif zone == "buffer":
                status = "缓冲区"
            else:
                status = "候补"

            if rank_idx <= row_limit or held:
                rows.append({
                    "rank": rank_idx,
                    "code": code_s,
                    "name": nm,
                    "industry_l1": ind_name,
                    "score": float(score_val),
                    "pct_rank": float(pct_ranks.loc[code]),
                    "tradable": tradable,
                    "held": held,
                    "zone": zone,
                    "sector_capped": sector_capped,
                    "status": status,
                })

        # 行业分布（按目标/缓冲池内股票数降序）
        denom = max(1, sum(len(v) for v in ind_agg.values()))
        ind_rank = sorted(
            [
                {
                    "industry": k,
                    "n_picks": len(v),
                    "share": round(len(v) / denom, 4),
                    "top_stock": f"{v[0][0]} {v[0][1]}".strip(),
                }
                for k, v in ind_agg.items()
            ],
            key=lambda r: (-r["n_picks"], r["industry"]),
        )[:15]

        dates_str.append(ds)
        by_date[ds] = {
            "summary": {
                "n_total": n_total,
                "n_tradable": n_tradable,
                "n_entry": n_entry,
                "n_buffer": n_buffer,
                "n_held": len(held_codes) if is_latest else 0,
                "n_capped": n_capped,
                "n_industries": len(ind_agg),
            },
            "rows": rows,
            "industry_rank": ind_rank,
        }

    return {
        "key": tier_key,
        "label": spec.label,
        "kind": "alpha",
        "signal_key": skey,
        "rule_summary": _rule_summary_for_tier(spec),
        "dates": dates_str,
        "by_date": by_date,
    }


def _build_etf_strategy_picks(held_codes: set[str]) -> dict[str, Any] | None:
    """从 reports/etf_champ/candidates.csv + meta.json 派生 ETF 轮动策略打分出榜。"""
    cands = _read_csv_records(REPORTS / "etf_champ" / "candidates.csv")
    meta = _read_json(REPORTS / "etf_champ" / "meta.json") or {}
    if not cands:
        return None
    ds = str(meta.get("signal_date") or meta.get("asof_rebalance") or "").replace("-", "")
    if not ds:
        ds = datetime.now().strftime("%Y%m%d")

    rows: list[dict[str, Any]] = []
    cat_agg: dict[str, list[tuple[str, str]]] = {}
    n_selected = 0
    n_filtered = 0
    for idx, r in enumerate(cands, start=1):
        code = str(r.get("code") or "")
        nm = str(r.get("name") or "")
        cat = str(r.get("category") or "其他")
        raw_st = str(r.get("status") or "")
        held = code in held_codes
        if "选中" in raw_st:
            n_selected += 1
        elif "剔除" in raw_st:
            n_filtered += 1
        cat_agg.setdefault(cat, []).append((code, nm))
        status = f"持仓中 · {raw_st}" if (held and raw_st) else ("持仓中" if held else (raw_st or "候选"))
        rows.append({
            "rank": r.get("rank", idx),
            "code": code,
            "name": nm,
            "category": cat,
            "mom12_1": r.get("mom12_1"),
            "crowd_pct": r.get("crowd_pct"),
            "prem20": r.get("prem20"),
            "held": held,
            "raw_status": raw_st,
            "status": status,
        })

    denom = max(1, len(rows))
    ind_rank = sorted(
        [
            {
                "industry": k,
                "n_picks": len(v),
                "share": round(len(v) / denom, 4),
                "top_stock": f"{v[0][0]} {v[0][1]}".strip(),
            }
            for k, v in cat_agg.items()
        ],
        key=lambda r: (-r["n_picks"], r["industry"]),
    )
    strat_cfg = meta.get("strategy") or {}
    top_k = strat_cfg.get("top_k", 3)
    rule_summary = f"{meta.get('pool_size', 50)}只ETF池 · 12-1M动量 · 拥挤过滤 · Top {top_k} 逆波配权 · 月频"

    return {
        "key": "etf_monthly",
        "label": "ETF 多资产月频轮动",
        "kind": "etf",
        "signal_key": str(strat_cfg.get("signal") or "mom_crowd_f20"),
        "rule_summary": rule_summary,
        "dates": [ds],
        "by_date": {
            ds: {
                "summary": {
                    "n_total": len(rows),
                    "n_selected": n_selected,
                    "n_filtered": n_filtered,
                    "n_held": len(held_codes),
                    "n_industries": len(cat_agg),
                },
                "rows": rows,
                "industry_rank": ind_rank,
            }
        },
    }


def _build_inc_pure_strategy_picks(held_codes: set[str]) -> dict[str, Any] | None:
    """从 reports/inc_pure_live/state.json + orders/buy_*.csv 派生增持事件候选列表。"""
    live_dir = REPORTS / "inc_pure_live"
    state = _read_json(live_dir / "state.json") or {}
    asof = str(state.get("asof") or "").replace("-", "")
    if not asof:
        asof = datetime.now().strftime("%Y%m%d")

    seen: set[tuple[str, str]] = set()
    rows: list[dict[str, Any]] = []

    # 1. 当前持仓批次（优先展示）
    for pos in state.get("positions") or []:
        code = str(pos.get("code") or "")
        bdate = str(pos.get("buy_date") or "")
        if not code:
            continue
        seen.add((bdate.replace("-", ""), code))
        rows.append({
            "date": bdate,
            "code": code,
            "name": str(pos.get("name") or ""),
            "strength": pos.get("strength"),
            "px_ref": pos.get("price"),
            "sell_date": pos.get("sell_date"),
            "held": True,
            "status": "持仓中",
        })

    # 2. 近 60 个交易日触发的历史买入信号
    orders_dir = live_dir / "orders"
    if orders_dir.exists():
        for bf in sorted(orders_dir.glob("buy_*.csv"))[-60:]:
            ds = bf.stem.replace("buy_", "")
            d_fmt = f"{ds[:4]}-{ds[4:6]}-{ds[6:8]}" if len(ds) == 8 else ds
            for r in _read_csv_records(bf):
                code = str(r.get("code") or "")
                if not code or (ds, code) in seen:
                    continue
                seen.add((ds, code))
                rows.append({
                    "date": d_fmt,
                    "code": code,
                    "name": str(r.get("name") or ""),
                    "strength": r.get("strength"),
                    "px_ref": r.get("px_ref"),
                    "sell_date": r.get("sell_date"),
                    "held": code in held_codes,
                    "status": "持仓中" if code in held_codes else "已触发",
                })

    rows.sort(key=lambda r: (str(r.get("date") or ""), float(r.get("strength") or 0.0)), reverse=True)
    for i, r in enumerate(rows, start=1):
        r["rank"] = i

    hold_days = int(state.get("hold") or 20)
    return {
        "key": "inc_pure",
        "label": f"董监高增持事件（H={hold_days}）",
        "kind": "event",
        "signal_key": "cninfo_holder",
        "rule_summary": f"巨潮董监高增持公告 · 增持强度排序 · 固定持有 {hold_days} 交易日",
        "dates": [asof],
        "by_date": {
            asof: {
                "summary": {
                    "n_total": len(rows),
                    "n_held": len(held_codes),
                    "hold_days": hold_days,
                },
                "rows": rows[:80],
                "industry_rank": [],
            }
        },
    }


def build_picks_payload(live_payload: dict[str, Any] | None = None) -> dict[str, Any]:
    """按策略单一真源派生每个生产策略的打分出榜（不再依赖独立 alla_daily_* 中间 CSV）。"""
    held_map = _held_codes_by_strategy(live_payload)
    names, ind_code_to_name, ind_panel, buyable_panel = _load_stock_meta_tables()
    panel_cache: dict[str, pd.DataFrame] = {}

    by_strategy: dict[str, Any] = {}
    for entry in cards():
        key = entry.key
        held = held_map.get(key, set())
        if entry.kind == "alpha":
            item = _build_alpha_strategy_picks(
                key,
                panel_cache=panel_cache,
                names=names,
                ind_code_to_name=ind_code_to_name,
                ind_panel=ind_panel,
                buyable_panel=buyable_panel,
                held_codes=held,
            )
        elif key == "etf_monthly":
            item = _build_etf_strategy_picks(held)
        elif key == "inc_pure":
            item = _build_inc_pure_strategy_picks(held)
        else:
            item = None
        if item is not None:
            by_strategy[key] = item

    return _clean({"by_strategy": by_strategy})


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
    # 选取前端切换窗（1y/3y/5y/all）最核心列（精确匹配 _summary.csv 真实列名，避免误吞 *_gt）
    keep_metrics = []
    for w in ("1y", "3y", "5y", "all"):
        for pref in ("q1_net", "q5_net"):
            for col in ("ann", "excess_ann", "sharpe", "mdd", "turnover"):
                c = f"{pref}_{w}_{col}"
                if c in df.columns:
                    keep_metrics.append(c)
        for col in ("mean", "ir", "win", "t"):
            for c in (f"ic_{w}_ic_{col}", f"ic_{w}_{col}"):
                if c in df.columns and c not in keep_metrics:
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
    picks = build_picks_payload(live_payload=live)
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
