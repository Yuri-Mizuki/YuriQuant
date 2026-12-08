"""全A因子族声明式注册表（生产推理与构建器的唯一边界）。

收口 ``alla_daily_rank`` 原先散落的 12 处 ``from scripts.builders.build_alla_*``
反向依赖与 11 组手工镜像的因子键集合：

- 所有因子族的输出键、所需长表、计算适配函数统一在此登记；
- 生产链（``alla_daily_rank``）只调 :func:`compute_tail_features`，不再直接
  import 各个 CLI builder 脚本；
- 新增因子族只需在此补一条 :class:`FamilySpec`。
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import pandas as pd

log = logging.getLogger("builders.registry")

from research.factor_pool import (
    ALPHA_PREFIXES,
    CONSTRUCTED_KEYS,
    DISC_HOLDER_DYN_KEYS,
    EVENT_KEYS,
    FD_DAILY_KEYS,
    FD_MINUTE_KEYS,
    FUNDAMENTAL_KEYS,
    HOLDER_NUM_KEYS,
    HOLDER_TOP_KEYS,
    IM_MICRO_KEYS,
    IM_STAT_KEYS,
    MARGIN_KEYS,
    MONEYFLOW_KEYS,
    P5_KEYS,
    PLEDGE_KEYS,
    STATUS_KEYS,
    STYLE_KEYS,
    SUE_PLEDGE_KEYS,
)

#: 财务三表须与离线 data.fundamental.load_panels(consolidated_only=True) 同口径过滤合并累计主序列，
#: 防止在线推理混入母公司(st=6)、单季(st=2/7)或次年重述(st=4)行导致 Train/Serve 漂移。
_CONSOLIDATED_FINANCIAL_KEYS: frozenset[str] = frozenset({"income", "balance", "cashflow"})

LONG_TABLE_FILES: dict[str, str] = {
    "income": "income.parquet",
    "balance": "balance_sheet.parquet",
    "cashflow": "cash_flow.parquet",
    "equity": "equity_structure.parquet",
    "dividend": "dividend.parquet",
    "pledge": "equity_pledge_freeze.parquet",
    "notice": "profit_notice.parquet",
    "express": "profit_express.parquet",
    "restricted": "equity_restricted.parquet",
    "margin": "margin_detail.parquet",
    "long_hu_bang": "long_hu_bang.parquet",
    "block_trading": "block_trading.parquet",
    "stock_status": "history_stock_status.parquet",
    "share_holder": "share_holder.parquet",
}


def load_long_tables(need: list[str], *, consolidated_only: bool = True) -> dict[str, pd.DataFrame]:
    """按需加载财务/股东/质押/另类长表（多个构建路径共用一次 IO，财报默认与离线同口径过滤合并累计）。"""
    from config import Config
    from data.fundamental import select_consolidated_cumulative

    cache_root = Path(str(Config.cache()["root"]))
    out: dict[str, pd.DataFrame] = {}
    for key in need:
        p = cache_root / LONG_TABLE_FILES[key]
        df = pd.read_parquet(p) if p.exists() else pd.DataFrame()
        if consolidated_only and key in _CONSOLIDATED_FINANCIAL_KEYS and not df.empty:
            df = select_consolidated_cumulative(df)
        out[key] = df
    return out


# ---------------------------------------------------------------------------
# 各族原始面板计算适配器（纯分发，预处理由调用方统一注入）
# ---------------------------------------------------------------------------
def _compute_alpha(names: list[str], tail: dict, tables: dict) -> dict[str, pd.DataFrame]:
    from factor.alpha_base import AlphaData, collect_factor_fns, registry_lookup

    fns = collect_factor_fns()
    missing = [n for n in names if n not in fns]
    if missing:
        raise KeyError(f"选择文件包含未知量价因子: {missing}")
    data = AlphaData(tail["px"], industry=tail["industry"])
    out: dict[str, pd.DataFrame] = {}
    for i, n in enumerate(names, 1):
        setname, reg_name = fns[n]
        out[n] = registry_lookup(setname, reg_name)(data)
        if i % 10 == 0:
            log.info("量价因子 %d/%d（最近 %s）", i, len(names), n)
    return out


def _compute_fundamental(names: list[str], tail: dict, tables: dict) -> dict[str, pd.DataFrame]:
    from data.fundamental import build_fundamental_panels

    close_raw = tail["close_raw"]
    return build_fundamental_panels(
        close_raw, close_raw.index, close_raw.columns,
        tables["income"], tables["balance"], tables["cashflow"],
        tables["equity"], tables["dividend"],
    )


def _compute_style(names: list[str], tail: dict, tables: dict) -> dict[str, pd.DataFrame]:
    from scripts.builders.build_alla_style_factors import build_panels

    return build_panels(
        tail["close_adj"], tail["close_raw"],
        tables["income"], tables["balance"], tables["cashflow"], tables["dividend"],
    )


def _compute_pledge(names: list[str], tail: dict, tables: dict) -> dict[str, pd.DataFrame]:
    from scripts.builders.build_alla_pledge_factors import build_pledge_factors

    return build_pledge_factors(
        tail["close_adj"], tail["close_raw"], tables["balance"],
        pledge=tables.get("pledge"), notice=tables.get("notice"),
        express=tables.get("express"),
    )


def _compute_constructed(names: list[str], tail: dict, tables: dict) -> dict[str, pd.DataFrame]:
    from scripts.builders.build_alla_constructed_factors import build_panels

    return build_panels(
        tail["close_adj"], tail["close_raw"],
        tables["income"], tables["balance"], tables["cashflow"], tables["dividend"],
    )


def _compute_p5(names: list[str], tail: dict, tables: dict) -> dict[str, pd.DataFrame]:
    from scripts.builders.build_alla_p5_factors import build_panels

    income = tables["income"][[
        "code", "ann_date", "report_period", "OPERA_REV", "LESS_OPERA_COST",
        "NET_PRO_INCL_MIN_INT_INC", "NET_PRO_AFTER_DED_NR_GL",
    ]].reset_index(drop=True)
    balance = tables["balance"][[
        "code", "ann_date", "report_period", "TOTAL_ASSETS", "TOTAL_LIAB",
        "TOTAL_CUR_ASSETS", "TOTAL_CUR_LIAB", "ACC_RECEIVABLE", "INV",
        "ACCT_PAYABLE", "CAP_RESV", "TOT_SHARE",
    ]].reset_index(drop=True)
    return build_panels(
        tail["close_adj"], tail["close_raw"],
        income, balance, tables["cashflow"], tables["dividend"],
    )


def _compute_holder(names: list[str], tail: dict, tables: dict) -> dict[str, pd.DataFrame]:
    from config import Config
    from scripts.builders.build_alla_holder_factors import pit_holder_num, pit_share_holder

    index, columns = tail["close_adj"].index, tail["close_adj"].columns
    cache_root = Path(str(Config.cache()["root"]))
    out: dict[str, pd.DataFrame] = {}
    if any(n in HOLDER_NUM_KEYS for n in names):
        p = cache_root / "holder_num.parquet"
        hn = pd.read_parquet(p) if p.exists() else pd.DataFrame()
        out.update(pit_holder_num(hn, index, columns))
    if any(n in HOLDER_TOP_KEYS for n in names):
        p = cache_root / "share_holder.parquet"
        sh = pd.read_parquet(p) if p.exists() else pd.DataFrame()
        out.update(pit_share_holder(sh, index, columns))
    return out


def _compute_event(names: list[str], tail: dict, tables: dict) -> dict[str, pd.DataFrame]:
    from scripts.builders.build_alla_event_factors import build_panels

    return build_panels(
        tail["close_adj"].index, tail["close_adj"].columns,
        tables={k: tables.get(k) for k in ("notice", "express", "restricted")},
    )


def _compute_sue_pledge(names: list[str], tail: dict, tables: dict) -> dict[str, pd.DataFrame]:
    from scripts.builders.build_alla_sue_pledge_factors import build_panels

    return build_panels(
        tail["close_adj"].index, tail["close_adj"].columns,
        close_raw=tail["close_raw"],
        tables={k: tables.get(k) for k in ("notice", "express", "pledge")},
    )


def _compute_margin(names: list[str], tail: dict, tables: dict) -> dict[str, pd.DataFrame]:
    from scripts.builders.build_alla_margin_factors import build_panels

    return build_panels(
        tail["close_adj"].index, tail["close_adj"].columns,
        margin=tables.get("margin"),
    )


def _compute_moneyflow(names: list[str], tail: dict, tables: dict) -> dict[str, pd.DataFrame]:
    from scripts.builders.build_alla_moneyflow_factors import build_panels

    return build_panels(
        tail["close_adj"].index, tail["close_adj"].columns,
        tables={k: tables.get(k) for k in ("long_hu_bang", "block_trading")},
    )


def _compute_disc_dyn(names: list[str], tail: dict, tables: dict) -> dict[str, pd.DataFrame]:
    from scripts.builders.build_alla_disc_holder_dyn import build_panels

    return build_panels(
        tail["close_adj"].index, tail["close_adj"].columns,
        close_raw=tail["close_raw"],
        tables={"block": tables.get("block_trading"), "holder": tables.get("share_holder")},
    )


def _compute_status(names: list[str], tail: dict, tables: dict) -> dict[str, pd.DataFrame]:
    from scripts.builders.build_alla_status_factors import build_panels

    return build_panels(
        tail["close_adj"].index, tail["close_adj"].columns,
        status=tables.get("stock_status"), close_raw=tail["close_raw"],
    )


def _compute_fd_daily(names: list[str], tail: dict, tables: dict) -> dict[str, pd.DataFrame]:
    from factor.factor_dict_factors import compute_daily_fd_panels

    return compute_daily_fd_panels(
        names, tail["px"], tail["close_raw"], tables.get("balance"),
        tail.get("industry"), tail_days=tail.get("tail_new_days"),
    )


def _compute_fd_minute(names: list[str], tail: dict, tables: dict) -> dict[str, pd.DataFrame]:
    from factor.factor_dict_factors import compute_minute_fd_panels

    return compute_minute_fd_panels(
        names, tail["px"], tail["close_raw"], tables.get("balance"),
        tail.get("industry"), tail_days=tail.get("tail_new_days"),
    )


def _compute_im_stat(names: list[str], tail: dict, tables: dict) -> dict[str, pd.DataFrame]:
    from factor.intraday_features import compute_im_stat_panels

    return compute_im_stat_panels(
        names, tail["close_adj"].index, tail["close_adj"].columns,
        status=tables.get("stock_status"), tail_days=tail.get("tail_new_days"),
    )


def _compute_im_micro(names: list[str], tail: dict, tables: dict) -> dict[str, pd.DataFrame]:
    from scripts.builders.build_alla_intraday_factors import build_panels_from_store

    return build_panels_from_store(
        tail["close_adj"].index, tail["close_adj"].columns,
        tail["px"]["open"], tail["close_adj"],
        tail_days=tail.get("tail_new_days"),
    )


@dataclass(frozen=True)
class FamilySpec:
    """单个全A因子族的声明式规格。"""

    key: str
    label: str
    keys: frozenset[str]
    required_tables: tuple[str, ...]
    compute: Callable[[list[str], dict, dict], dict[str, pd.DataFrame]]


#: 显式白名单族（顺序即日志与分派顺序；未命中的非 alpha 因子归入 fundamental）
EXPLICIT_FAMILIES: tuple[FamilySpec, ...] = (
    FamilySpec("style", "风格", STYLE_KEYS, ("income", "balance", "cashflow", "dividend"), _compute_style),
    FamilySpec("pledge", "质押", PLEDGE_KEYS, ("balance", "pledge", "notice", "express"), _compute_pledge),
    FamilySpec("constructed", "构造", CONSTRUCTED_KEYS, ("income", "balance", "cashflow", "dividend"), _compute_constructed),
    FamilySpec("p5", "P5", P5_KEYS, ("income", "balance", "cashflow", "dividend"), _compute_p5),
    FamilySpec("holder", "股东", HOLDER_NUM_KEYS | HOLDER_TOP_KEYS, (), _compute_holder),
    FamilySpec("event", "事件", EVENT_KEYS, ("notice", "express", "restricted"), _compute_event),
    FamilySpec("sue_pledge", "SUE质押", SUE_PLEDGE_KEYS, ("notice", "express", "pledge"), _compute_sue_pledge),
    FamilySpec("margin", "两融", MARGIN_KEYS, ("margin",), _compute_margin),
    FamilySpec("moneyflow", "资金流", MONEYFLOW_KEYS, ("long_hu_bang", "block_trading"), _compute_moneyflow),
    FamilySpec("disc_dyn", "折价动态", DISC_HOLDER_DYN_KEYS, ("block_trading", "share_holder"), _compute_disc_dyn),
    FamilySpec("status", "状态", STATUS_KEYS, ("stock_status",), _compute_status),
    FamilySpec("fd_daily", "日线FD", FD_DAILY_KEYS, ("balance",), _compute_fd_daily),
    FamilySpec("fd_minute", "分钟FD", FD_MINUTE_KEYS, ("balance",), _compute_fd_minute),
    FamilySpec("im_stat", "分钟统计", IM_STAT_KEYS, ("stock_status",), _compute_im_stat),
    FamilySpec("im_micro", "分钟微结构", IM_MICRO_KEYS, (), _compute_im_micro),
)

ALPHA_FAMILY = FamilySpec("alpha", "量价", frozenset(), (), _compute_alpha)
FUNDAMENTAL_FAMILY = FamilySpec(
    "fundamental", "基本面", frozenset(),
    ("income", "balance", "cashflow", "equity", "dividend"),
    _compute_fundamental,
)

#: 纯离线因子族登记表（仅由 ``rebuild_panel_library`` 月度/批处理重建，无在线日频尾部计算路径）。
#: 键 = 族标识，值 = (构建脚本模块, 仅离线原因)。用于在 ``predict_daily`` 与审计中显式
#: 划清「在线 17 族 vs 离线 5 族」边界，防止静默脱节。
OFFLINE_ONLY_FAMILIES: dict[str, tuple[str, str]] = {
    "altfactors": ("scripts.builders.build_alla_altfactors", "外部另类数据（巨潮/财联社/宏观）离线批处理"),
    "holder_dyn": ("scripts.builders.build_alla_holder_dyn_factors", "股东/内部人动态持股离线长表聚合"),
    "analyst": ("scripts.builders.build_alla_analyst_factors", "卖方研报与评级离线汇总"),
    "lhb_seat": ("scripts.builders.build_alla_lhb_seat_factors", "龙虎榜席位拆解离线批处理"),
    "inst_hold": ("scripts.builders.build_alla_inst_hold_factors", "东财六类机构季度持仓与回购离线批处理"),
}


def dispatch_feature_names(names: list[str]) -> dict[str, list[str]]:
    """把特征清单按声明式注册表分派到 17 个构建族（未知/纯离线名显式报错，不再兜底塞进基本面）。"""
    groups: dict[str, list[str]] = {
        "alpha": [n for n in names if n.startswith(ALPHA_PREFIXES)],
    }
    claimed = set(groups["alpha"])
    for spec in EXPLICIT_FAMILIES:
        matched = [n for n in names if n in spec.keys]
        groups[spec.key] = matched
        claimed.update(matched)
    groups["fundamental"] = [n for n in names if n not in claimed and n in FUNDAMENTAL_KEYS]
    claimed.update(groups["fundamental"])
    unknown = [n for n in names if n not in claimed]
    if unknown:
        raise KeyError(
            f"以下 {len(unknown)} 个因子无在线计算路径（属纯离线族或未登记）：{unknown[:10]}"
        )
    return groups


def compute_tail_features(
    names: list[str],
    tail: dict,
    *,
    preprocess: Callable[[pd.DataFrame, str], pd.DataFrame],
    long_tables: dict[str, pd.DataFrame] | None = None,
) -> dict[str, pd.DataFrame]:
    """按注册表统一加载所需长表、分派计算并预处理特征面板。"""
    groups = dispatch_feature_names(names)
    all_specs = (ALPHA_FAMILY, FUNDAMENTAL_FAMILY, *EXPLICIT_FAMILIES)
    summary = " / ".join(f"{s.label} {len(groups[s.key])}" for s in all_specs)
    log.info("特征分派: %s（共 %d）", summary, len(names))

    long_keys: set[str] = set()
    for spec in (FUNDAMENTAL_FAMILY, *EXPLICIT_FAMILIES):
        if groups[spec.key]:
            long_keys.update(spec.required_tables)
    tables = dict(long_tables) if long_tables else {}
    todo = sorted(k for k in long_keys if k not in tables)
    if todo:
        tables.update(load_long_tables(todo))

    feats: dict[str, pd.DataFrame] = {}
    for spec in all_specs:
        picked = groups[spec.key]
        if not picked:
            continue
        panels = spec.compute(picked, tail, tables)
        missing = [n for n in picked if n not in panels]
        if missing:
            raise KeyError(f"选择文件包含{spec.label}构建器不产出的因子: {missing}")
        feats.update({n: preprocess(panels[n], n) for n in picked})
        log.info("%s族: %d 个", spec.label, len(picked))

    got = set(feats)
    if got != set(names):
        raise RuntimeError(f"特征缺失: {sorted(set(names) - got)}")
    return feats
