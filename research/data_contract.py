"""数据湖与因子库契约体检（Data Contract Gate）。

在日更（``daily_close``，quick 模式 ~3s）与月度重建（``rebuild_panel_library``，
full 模式 ~10s）收尾自动断言 5 条不变量，拦截历史反复出现的静默退化：

1. ``financial_st1_coverage``：财报三表近 8 年年报 ``st=1`` 合并累计覆盖 ≥ 85%；
2. ``ic_registry_parity``：``ic_h{1,5,10,20}`` 与 ``ic_h{1,5,10,20}_fundind``
   列数与 ``registry.csv`` 精确一致，且基本面 71/71、另类 28/28 零缺失；
3. ``fundind_overlay_hygiene``：``panels_neu_fundind`` 覆盖全部基本面/股东族，
   且零 ``pool_exclusions()`` 黑名单泄漏；
4. ``freshness_alignment``：``_base/close_adj``、``panels_neu``、``ic_h*`` 末日对齐；
5. ``selection_pool_hygiene``：抽检在用 ``selection/`` 是否含永久排除因子。
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Literal

import pandas as pd

from config import Config
from data.atomic_io import parquet_last_date
from research.alla_common import BASE_DIR, ds_root, fundind_dirs
from research.factor_pool import (
    ALT_FAMILY_SETS,
    FUNDAMENTAL_FAMILY_SETS,
    is_offline_only,
    pool_exclusions,
    resolve_panel_path,
)

Status = Literal["ok", "warn", "fail"]
ROOT = Path(__file__).resolve().parents[1]
HORIZONS = (1, 5, 10, 20)


@dataclass(frozen=True)
class ContractCheck:
    name: str
    status: Status
    detail: str
    metrics: dict | None = None

    def to_dict(self) -> dict:
        return asdict(self)


def check_financial_st1_coverage(
    cache_root: Path | None = None,
    years: tuple[int, ...] = tuple(range(2018, 2026)),
    min_ratio: float = 0.85,
) -> ContractCheck:
    """检查利润表/现金流量表/资产负债表年报 st=1 合并累计覆盖率 ≥ min_ratio。"""
    root = Path(cache_root) if cache_root is not None else Path(str(Config.cache()["root"]))
    worst = 1.0
    worst_info = ""
    per_table: dict[str, float] = {}
    missing_tables: list[str] = []

    for tbl in ("income", "cash_flow", "balance_sheet"):
        fp = root / f"{tbl}.parquet"
        if not fp.exists():
            missing_tables.append(tbl)
            continue
        df = pd.read_parquet(fp, columns=["code", "report_period", "statement_type"])
        rp = df["report_period"].astype(str).str.replace("-", "", regex=False).str[:8]
        ann = df[rp.str.endswith("1231")].copy()
        ann["yr"] = pd.to_numeric(rp.loc[ann.index].str[:4], errors="coerce")
        st = ann["statement_type"].astype(str).str.strip().str.replace(".0", "", regex=False)
        tbl_min = 1.0
        for y in years:
            sub = ann[ann["yr"] == y]
            n_all = int(sub["code"].nunique())
            if n_all == 0:
                continue
            n_st1 = int(sub.loc[st.loc[sub.index] == "1", "code"].nunique())
            ratio = n_st1 / n_all
            if ratio < tbl_min:
                tbl_min = ratio
            if ratio < worst:
                worst = ratio
                worst_info = f"{tbl} {y}: {n_st1}/{n_all} ({ratio:.1%})"
        per_table[tbl] = round(tbl_min, 4)

    if missing_tables:
        return ContractCheck("financial_st1_coverage", "fail",
                             f"缺失财报表: {missing_tables}", {"per_table": per_table})
    if worst < min_ratio:
        return ContractCheck(
            "financial_st1_coverage", "fail",
            f"st=1 合并累计覆盖不足 {min_ratio:.0%}（最差 {worst_info}）",
            {"worst": round(worst, 4), "per_table": per_table},
        )
    return ContractCheck(
        "financial_st1_coverage", "ok",
        f"三表 {years[0]}..{years[-1]} st=1 最低覆盖 {worst:.1%}",
        {"worst": round(worst, 4), "per_table": per_table},
    )


def _parquet_columns(path: Path) -> set[str]:
    import pyarrow.parquet as pq
    cols = set(pq.read_schema(path).names)
    cols.discard("date")
    cols.discard("__index_level_0__")
    return cols


def check_ic_registry_parity(
    ds: Path | None = None,
    require_fundind: bool = True,
) -> ContractCheck:
    """检查 registry.csv 与 ic_h* / ic_h*_fundind 的因子列完全一致（零静默覆写丢列）。"""
    ds_dir = Path(ds) if ds is not None else ds_root()
    reg_path = ds_dir / "registry.csv"
    if not reg_path.exists():
        return ContractCheck("ic_registry_parity", "fail", f"缺失 {reg_path}")
    reg_names = set(pd.read_csv(reg_path, usecols=["name"])["name"].dropna().astype(str))
    n_reg = len(reg_names)

    problems: list[str] = []
    counts: dict[str, int] = {"registry": n_reg}
    suffixes = ("", "_fundind") if require_fundind else ("",)
    for sfx in suffixes:
        for h in HORIZONS:
            fp = ds_dir / f"ic_h{h}{sfx}.parquet"
            key = f"ic_h{h}{sfx}"
            if not fp.exists():
                problems.append(f"{fp.name} 缺失")
                continue
            cols = _parquet_columns(fp)
            counts[key] = len(cols)
            miss_reg = reg_names - cols
            miss_fund = FUNDAMENTAL_FAMILY_SETS - cols
            miss_alt = ALT_FAMILY_SETS - cols
            if miss_reg:
                problems.append(f"{fp.name} 缺 {len(miss_reg)}/{n_reg} 列（如 {sorted(miss_reg)[:3]}）")
            if miss_fund:
                problems.append(f"{fp.name} 缺基本面 {len(miss_fund)} 列")
            if miss_alt:
                problems.append(f"{fp.name} 缺另类 {len(miss_alt)} 列")

    if problems:
        return ContractCheck("ic_registry_parity", "fail", "; ".join(problems[:4]), counts)
    return ContractCheck(
        "ic_registry_parity", "ok",
        f"registry={n_reg} 与 {len(suffixes) * len(HORIZONS)} 张 ic_h* 表 100% 对齐"
        f"（FUND={len(FUNDAMENTAL_FAMILY_SETS)}, ALT={len(ALT_FAMILY_SETS)}）",
        counts,
    )


def check_fundind_overlay_hygiene(ds: Path | None = None) -> ContractCheck:
    """检查 panels_neu_fundind 覆盖层完整且不含 pool_exclusions() 黑名单。"""
    ds_dir = Path(ds) if ds is not None else ds_root()
    try:
        base_dir, name_dir = fundind_dirs(ds_dir)
    except SystemExit as exc:
        return ContractCheck("fundind_overlay_hygiene", "fail", str(exc))

    excl = pool_exclusions()
    leaked = sorted(excl & set(name_dir))
    if leaked:
        return ContractCheck(
            "fundind_overlay_hygiene", "fail",
            f"panels_neu_fundind 覆盖层含永久排除因子: {leaked}",
            {"overlay": len(name_dir), "leaked": leaked},
        )
    return ContractCheck(
        "fundind_overlay_hygiene", "ok",
        f"基准 {base_dir.name} + 覆盖层 {len(name_dir)} 因子完整，排除名单零泄漏",
        {"overlay": len(name_dir)},
    )


def check_freshness_alignment(
    ds: Path | None = None,
    base_dir: Path | None = None,
    max_lag_days: int = 10,
    warn_only: bool = False,
) -> ContractCheck:
    """检查 _base/close_adj、panels_neu、ic_h20、ic_h20_fundind 覆盖末日一致性。"""
    ds_dir = Path(ds) if ds is not None else ds_root()
    bdir = Path(base_dir) if base_dir is not None else BASE_DIR
    targets = {
        "base": bdir / "close_adj.parquet",
        "neu_probe": ds_dir / "panels_neu" / "bp.parquet",
        "ic_raw": ds_dir / "ic_h20.parquet",
        "ic_fundind": ds_dir / "ic_h20_fundind.parquet",
    }
    dates: dict[str, str] = {}
    missing: list[str] = []
    for k, fp in targets.items():
        if not fp.exists():
            missing.append(k)
            continue
        dates[k] = parquet_last_date(fp)

    if missing:
        return ContractCheck("freshness_alignment", "fail", f"缺失关键文件: {missing}", dates)
    ts_base = pd.Timestamp(dates["base"])
    lags = {k: int((ts_base - pd.Timestamp(v)).days) for k, v in dates.items() if k != "base"}
    worst_k, worst_lag = max(lags.items(), key=lambda kv: kv[1])
    if worst_lag > max_lag_days:
        st: Status = "warn" if warn_only else "fail"
        return ContractCheck(
            "freshness_alignment", st,
            f"{worst_k}({dates[worst_k]}) 落后 _base({dates['base']}) {worst_lag} 自然日",
            dates,
        )
    return ContractCheck(
        "freshness_alignment", "ok",
        f"末日对齐：base={dates['base']}, neu={dates['neu_probe']}, "
        f"ic={dates['ic_raw']}, ic_fundind={dates['ic_fundind']}",
        dates,
    )


def check_selection_pool_hygiene(
    reports_dir: Path | None = None,
    strict_legacy: bool = False,
) -> ContractCheck:
    """检查活跃 selection 目录是否含 config/factor_pool.yaml 永久排除因子。"""
    rdir = Path(reports_dir) if reports_dir is not None else ROOT / "reports"
    excl = pool_exclusions()
    legacy_arms = {
        "alla_rolling_ab_f50",
        "alla_rolling_ortho",
        "alla_rolling_ortho920fundind",
        "alla_rolling_p1_base",
    }
    legacy_hits: dict[str, list[str]] = {}
    active_hits: dict[str, list[str]] = {}

    for arm in sorted(rdir.glob("alla_rolling_*")):
        sel_dir = arm / "selection"
        if not sel_dir.is_dir():
            continue
        bad: set[str] = set()
        for jf in sel_dir.glob("y*__h*.json"):
            if jf.name.endswith(".fp.json"):
                continue
            try:
                feats = json.loads(jf.read_text(encoding="utf-8"))
            except Exception:  # noqa: BLE001
                continue
            bad |= (set(feats) & excl)
        if bad:
            if arm.name in legacy_arms:
                legacy_hits[arm.name] = sorted(bad)
            else:
                active_hits[arm.name] = sorted(bad)

    if active_hits:
        return ContractCheck(
            "selection_pool_hygiene", "fail",
            f"新臂 selection 含永久排除因子: {active_hits}",
            {"active": active_hits, "legacy": legacy_hits},
        )
    if legacy_hits:
        st: Status = "fail" if strict_legacy else "warn"
        return ContractCheck(
            "selection_pool_hygiene", st,
            f"历史旧臂残留排除因子（待换新臂后清零）: {legacy_hits}",
            {"active": active_hits, "legacy": legacy_hits},
        )
    return ContractCheck("selection_pool_hygiene", "ok", "全部 selection 零排除因子泄漏")


def check_selection_freshness(
    ds: Path | None = None,
    selection_dir: Path | None = None,
    base_dir: Path | None = None,
    *,
    strict: bool = False,
) -> ContractCheck:
    """检查现役生产 selection（最新年份 4 视野全部入选特征）的面板末日与可日更性。

    避免 ``freshness_alignment`` 只抽查单个 ``bp.parquet`` 时把 30%+ 停更/无在线路径
    特征静默放行。缺失面板恒判 FAIL；落后于 ``panels_neu`` 基准末日或属离线专用前缀
    默认判 WARN（``strict=True`` 时升级为 FAIL）。
    """
    ds_dir = Path(ds) if ds is not None else ds_root()
    sdir = (
        Path(selection_dir) if selection_dir is not None
        else ROOT / "reports" / "alla_rolling_p2_online" / "selection"
    )
    if not sdir.is_dir():
        return ContractCheck("selection_freshness", "warn", f"未找到生产 selection 目录: {sdir}")

    # 取最新年份的 y{Y}__h*.json（排除 .fp.json）
    by_year: dict[int, list[Path]] = {}
    for jf in sdir.glob("y*__h*.json"):
        if jf.name.endswith(".fp.json"):
            continue
        stem = jf.stem
        try:
            yr = int(stem[1:stem.index("__h")])
        except (ValueError, IndexError):
            continue
        by_year.setdefault(yr, []).append(jf)
    if not by_year:
        return ContractCheck("selection_freshness", "warn", f"selection 目录无 y*__h*.json: {sdir}")

    latest_yr = max(by_year)
    feats: set[str] = set()
    for jf in by_year[latest_yr]:
        try:
            feats.update(json.loads(jf.read_text(encoding="utf-8")))
        except Exception:  # noqa: BLE001
            continue
    if not feats:
        return ContractCheck("selection_freshness", "warn", f"y{latest_yr} selection 为空")

    # 基准新鲜末日：取 panels_neu/bp.parquet（若无则退回 _base/close_adj.parquet）
    bdir = Path(base_dir) if base_dir is not None else BASE_DIR
    ref_fp = ds_dir / "panels_neu" / "bp.parquet"
    if not ref_fp.exists():
        ref_fp = bdir / "close_adj.parquet"
    ref_end = parquet_last_date(ref_fp) if ref_fp.exists() else ""

    missing: list[str] = []
    stale: dict[str, str] = {}
    offline_only: list[str] = []
    for name in sorted(feats):
        if is_offline_only(name):
            offline_only.append(name)
        fp = resolve_panel_path(ds_dir, name, preproc="fundind")
        if fp is None or not fp.exists():
            missing.append(name)
            continue
        end = parquet_last_date(fp)
        if ref_end and end < ref_end:
            stale[name] = end

    metrics = {
        "year": latest_yr,
        "n_features": len(feats),
        "ref_end": ref_end,
        "n_missing": len(missing),
        "n_stale": len(stale),
        "n_offline_only": len(offline_only),
        "stale_sample": sorted(stale.items(), key=lambda kv: kv[1])[:8],
    }
    if missing:
        return ContractCheck(
            "selection_freshness", "fail",
            f"y{latest_yr} 有 {len(missing)}/{len(feats)} 个入选特征面板缺失: {missing[:5]}",
            metrics,
        )
    if stale or offline_only:
        st: Status = "fail" if strict else "warn"
        by_end: dict[str, int] = {}
        for d in stale.values():
            by_end[d] = by_end.get(d, 0) + 1
        dist = ", ".join(f"{d}×{cnt}" for d, cnt in sorted(by_end.items()))
        return ContractCheck(
            "selection_freshness", st,
            f"y{latest_yr} 共 {len(stale)}/{len(feats)} 入选特征落后于基准({ref_end})"
            f"（{dist or '仅无在线路径'}；无日更路径 {len(offline_only)} 个）",
            metrics,
        )
    return ContractCheck(
        "selection_freshness", "ok",
        f"y{latest_yr} 全部 {len(feats)} 个入选特征均覆盖至 {ref_end} 且可日更",
        metrics,
    )


_EVENT_CACHE_TABLES: tuple[str, ...] = (
    "margin_detail",
    "long_hu_bang",
    "block_trading",
    "equity_pledge_freeze",
    "profit_notice",
    "profit_express",
    "equity_restricted",
)


def check_event_cache_code_integrity(cache_root: Path | None = None) -> ContractCheck:
    """检查 7 张 SDK 事件缓存表尾段无 code=NaN 脏写入（毫秒级尾 row-group 抽检）。"""
    import pyarrow.parquet as pq

    root = Path(cache_root) if cache_root is not None else Path(str(Config.cache()["root"]))
    corrupt: dict[str, int] = {}
    checked = 0
    for name in _EVENT_CACHE_TABLES:
        fp = root / f"{name}.parquet"
        if not fp.exists():
            continue
        checked += 1
        pf = pq.ParquetFile(fp)
        if pf.num_row_groups == 0 or "code" not in pf.schema.names:
            continue
        rg = pf.read_row_group(pf.num_row_groups - 1, columns=["code"])
        s = rg.column("code").to_pandas().tail(1000)
        na = int(s.isna().sum())
        if na > 0:
            corrupt[name] = na
    metrics = {"checked": checked, "corrupt": corrupt}
    if corrupt:
        detail = ", ".join(f"{k}(tail_na={v})" for k, v in sorted(corrupt.items()))
        return ContractCheck(
            "event_cache_code_integrity", "fail",
            f"SDK 事件缓存尾段出现 code=NaN 脏行: {detail}",
            metrics,
        )
    return ContractCheck(
        "event_cache_code_integrity", "ok",
        f"{checked} 张 SDK 事件表尾段 code 完整无缺失",
        metrics,
    )


def run_data_contract(
    *,
    mode: Literal["quick", "full"] = "full",
    strict_selection: bool = False,
    ds: Path | None = None,
    cache_root: Path | None = None,
) -> list[ContractCheck]:
    """执行全套数据契约体检。quick 模式适合日更（跳过慢项/仅告警滞后），full 适合月度重建收尾。"""
    checks = [
        check_financial_st1_coverage(cache_root=cache_root),
        check_event_cache_code_integrity(cache_root=cache_root),
        check_ic_registry_parity(ds=ds, require_fundind=(mode == "full")),
        check_fundind_overlay_hygiene(ds=ds),
        check_freshness_alignment(ds=ds, warn_only=(mode == "quick")),
        check_selection_freshness(ds=ds, strict=strict_selection),
    ]
    if mode == "full":
        checks.append(check_selection_pool_hygiene(strict_legacy=strict_selection))
    return checks


__all__ = [
    "ContractCheck",
    "check_financial_st1_coverage",
    "check_event_cache_code_integrity",
    "check_ic_registry_parity",
    "check_fundind_overlay_hygiene",
    "check_freshness_alignment",
    "check_selection_freshness",
    "check_selection_pool_hygiene",
    "run_data_contract",
]
