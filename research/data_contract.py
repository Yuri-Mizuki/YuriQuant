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
    pool_exclusions,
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
        check_ic_registry_parity(ds=ds, require_fundind=(mode == "full")),
        check_fundind_overlay_hygiene(ds=ds),
        check_freshness_alignment(ds=ds, warn_only=(mode == "quick")),
    ]
    if mode == "full":
        checks.append(check_selection_pool_hygiene(strict_legacy=strict_selection))
    return checks


__all__ = [
    "ContractCheck",
    "check_financial_st1_coverage",
    "check_ic_registry_parity",
    "check_fundind_overlay_hygiene",
    "check_freshness_alignment",
    "check_selection_pool_hygiene",
    "run_data_contract",
]
