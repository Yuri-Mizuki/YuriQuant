"""因子池元数据、排除政策与中性化规则 —— 全项目唯一真源。

收口原本分散在 4 处的定义：
1. 家族清单：``HOLDER_SETS`` / ``FUNDAMENTAL_SETS`` / ``ALT_*_SETS``（原分居
   ``alla_common`` 与 ``rolling_grid_alla``）；
2. 永久排除清单：:func:`pool_exclusions` 读 ``config/factor_pool.yaml``（原仅在
   ``rolling_grid_alla``，导致实盘 ``alla_daily_rank`` 另写一套硬编码而漂移）；
3. 中性化内核：:func:`neutralize_factor_panel` 统一离线 builder 与实盘现场变换，
   消灭 Train/Serve 口径漂移；
4. 面板路径解析：:func:`resolve_panel_path` 屏蔽 ``panels/`` 原名与 12 位哈希
   slug 双轨以及 ``panels_neu_fundind`` 覆盖层差异。
"""
from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd

log = logging.getLogger(__name__)
ROOT = Path(__file__).resolve().parents[1]

# ---------------------------------------------------------------------------
# 1) 家族清单（唯一真源）
# ---------------------------------------------------------------------------
HOLDER_SETS: frozenset[str] = frozenset({
    "holder_num_chg", "holder_num_yoy", "inst_holding",
    "top10_hhi", "top10_holding", "top1_holding", "top5_holding",
})

FUNDAMENTAL_SETS: frozenset[str] = frozenset({
    # ln_mktcap 属纯 Barra Size 风险暴露，不归入基本面族（否则 ortho_fundind 覆盖层会
    # 跳过市值中性化使其以 corr=+0.898 漏回模型并抢占基本面保留席位；float_ratio 与市值
    # 基本正交 corr=+0.070，作为筹码结构特征保留）。
    "float_ratio",
    "ep_ttm", "bp", "sp_ttm", "pcf_ttm", "pcf", "fcf_yield", "netcf_yield", "peg",
    "div_yield", "div_yield_ttm", "div_payout_ratio",
    "roe_ttm", "roa_ttm", "gross_margin", "net_margin", "accruals", "roic_ttm",
    "fin_exp_ratio_ttm", "asset_turnover_ttm", "inv_turnover_ttm", "recv_turnover_ttm",
    "leverage", "rev_growth_yoy", "np_growth_yoy", "np_growth_sq_yoy", "np_growth_sq_qoq",
    "rev_growth_sq_yoy", "rev_growth_sq_qoq", "oppro_growth_sq_yoy", "oppro_growth_sq_qoq",
    "np_ded_growth_ttm_yoy", "cfo_growth_ttm_yoy",
    "goodwill_ratio", "pledge_ratio", "pledge_holder_ratio", "frozen_ratio",
    "profit_notice_chg", "profit_express_np_yoy", "profit_express_rev_yoy",
    "np_ded_ratio", "main_profit_ratio", "ebit_margin",
    "altman_zscore", "debt_to_ebitda", "interest_coverage",
    "np_rev_gap", "rev_recv_gap", "cfo_to_np",
    "margin_delta_ttm", "np_accel_sq", "roe_vol_pit",
    "risky_asset_ratio", "div_growth_yoy", "div_consecutive_years",
    "sue_q", "asset_growth_yoy", "capex_intensity", "spsr", "bonus_freq_3y",
    "ccc", "report_delay", "piotroski_f", "inv_rev_gap",
})

FUNDAMENTAL_FAMILY_SETS: frozenset[str] = HOLDER_SETS | FUNDAMENTAL_SETS

ALT_EVENT_SETS: frozenset[str] = frozenset({
    "notice_sue", "notice_profit_ttm", "notice_forecast_hit",
    "express_profit_yoy", "express_rev_yoy", "express_reporting",
    "unlock_ratio_20d", "sue_notice_cs", "sue_notice_20d",
    "sue_express_cs", "sue_express_20d",
})
ALT_FLOW_SETS: frozenset[str] = frozenset({
    "lhb_net_buy", "lhb_count_20d", "lhb_net_20d",
    "block_amt_20d", "block_vol_20d", "block_disc_1d", "block_disc_20d",
    "block_prem_20d", "margin_bal_chg_5d", "margin_bal_chg_20d",
    "financing_chg_1d", "securities_chg_1d",
})
ALT_STATUS_SETS: frozenset[str] = frozenset({
    "suspend_ratio_60d", "suspend_count_60d", "is_st", "st_days", "limit_pos",
})
ALT_SUBFAMILIES: tuple[frozenset[str], ...] = (
    ALT_EVENT_SETS, ALT_FLOW_SETS, ALT_STATUS_SETS,
)
ALT_FAMILY_SETS: frozenset[str] = ALT_EVENT_SETS | ALT_FLOW_SETS | ALT_STATUS_SETS


# ---------------------------------------------------------------------------
# 2) 截面选股池永久排除清单（config/factor_pool.yaml）
# ---------------------------------------------------------------------------
_POOL_EXCLUDE_CACHE: set[str] | None = None


def clear_pool_exclusions_cache() -> None:
    """清池排除清单缓存（供单测夹具使用）。"""
    global _POOL_EXCLUDE_CACHE
    _POOL_EXCLUDE_CACHE = None


def pool_exclusions(*, reload: bool = False) -> set[str]:
    """读取 ``config/factor_pool.yaml`` 的永久排除名单（进程内缓存）。"""
    global _POOL_EXCLUDE_CACHE
    if _POOL_EXCLUDE_CACHE is not None and not reload:
        return _POOL_EXCLUDE_CACHE
    import yaml

    p = ROOT / "config" / "factor_pool.yaml"
    out: set[str] = set()
    if not p.exists():
        log.warning("config/factor_pool.yaml 缺失：截面池排除清单为空（已知无效因子会重新进池）")
        _POOL_EXCLUDE_CACHE = out
        return out
    cfg = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
    for item in cfg.get("exclude") or []:
        name = item.get("name") if isinstance(item, dict) else item
        if name:
            out.add(str(name))
    _POOL_EXCLUDE_CACHE = out
    return out


# ---------------------------------------------------------------------------
# 3) 中性化规则与唯一变换内核（离线 builder + 实盘出榜共用）
# ---------------------------------------------------------------------------
def neutralize_mode(name: str | None, preproc: str = "ortho_fundind") -> str:
    """给定因子名与预处理口径，返回该因子的中性化模式。

    Returns:
        ``"zscore"`` | ``"industry_only"`` | ``"industry_mcap"``
    """
    if preproc == "zscore":
        return "zscore"
    if preproc == "ortho":
        return "industry_mcap"
    if preproc == "ortho_fundind":
        if name is not None and name in FUNDAMENTAL_FAMILY_SETS:
            return "industry_only"
        return "industry_mcap"
    if preproc == "mixed":
        if name is not None and (name in FUNDAMENTAL_FAMILY_SETS or name == "float_mktcap"):
            return "industry_mcap"
        return "zscore"
    raise ValueError(f"未知 preproc: {preproc!r}")


def neutralize_factor_panel(
    panel: pd.DataFrame,
    *,
    name: str | None = None,
    market_cap: pd.DataFrame | None = None,
    industry: pd.DataFrame | None = None,
    preproc: str = "ortho_fundind",
    industry_only: bool | None = None,
) -> pd.DataFrame:
    """单因子面板统一预处理内核：float32 → inf→NaN → 去极值/中性化/zscore → ±10。

    离线 ``scripts.builders.common.neutralize_one`` 与实盘
    ``scripts.pipelines.alla_daily_rank`` 共用此实现，消除 Train/Serve 漂移。
    """
    from factor.preprocessing import preprocess_factor, standardize_zscore

    p = panel.astype(np.float32).replace([np.inf, -np.inf], np.nan)
    if industry_only is not None:
        mode = "industry_only" if industry_only else "industry_mcap"
    else:
        mode = neutralize_mode(name, preproc)

    if mode == "zscore":
        return standardize_zscore(p).clip(-10.0, 10.0).astype(np.float32)

    if market_cap is not None:
        idx = p.index.intersection(market_cap.index)
        p = p.reindex(index=idx)
        mc = market_cap.reindex(index=idx, columns=p.columns)
        ind = industry.reindex(index=idx, columns=p.columns) if industry is not None else None
    else:
        idx = p.index if industry is None else p.index.intersection(industry.index)
        p = p.reindex(index=idx)
        mc = None
        ind = industry.reindex(index=idx, columns=p.columns) if industry is not None else None

    if mode == "industry_only":
        x = preprocess_factor(p, industry_panel=ind)
    else:
        x = preprocess_factor(p, market_cap_panel=mc, industry_panel=ind)
    return x.replace([np.inf, -np.inf], np.nan).astype(np.float32).clip(-10.0, 10.0)


# ---------------------------------------------------------------------------
# 4) 统一面板路径解析（屏蔽 panels/ 哈希 slug 与 fundind 覆盖层差异）
# ---------------------------------------------------------------------------
def resolve_panel_path(ds: Path, name: str, preproc: str = "raw") -> Path | None:
    """定位单张因子面板文件。

    - ``"raw"``：先找 ``panels/<name>.parquet``，再回落 ``panels/<slug>.parquet``
      （兼容 builder 原名通道与 FactorLibrary 12 位哈希通道）；
    - ``"ortho"``：``panels_neu/<name>.parquet``；
    - ``"fundind"`` / ``"ortho_fundind"``：先找 ``panels_neu_fundind/<name>.parquet``，
      未命中则回落 ``panels_neu/<name>.parquet``。
    """
    if preproc in ("raw", "zscore"):
        from research.factor_lib.schema import name_slug
        for cand in (ds / "panels" / f"{name}.parquet",
                     ds / "panels" / f"{name_slug(name)}.parquet"):
            if cand.exists():
                return cand
        return None
    if preproc == "ortho":
        p = ds / "panels_neu" / f"{name}.parquet"
        return p if p.exists() else None
    if preproc in ("fundind", "ortho_fundind"):
        ov = ds / "panels_neu_fundind" / f"{name}.parquet"
        if ov.exists():
            return ov
        base = ds / "panels_neu" / f"{name}.parquet"
        return base if base.exists() else None
    raise ValueError(f"未知 preproc: {preproc!r}")


__all__ = [
    "HOLDER_SETS", "FUNDAMENTAL_SETS", "FUNDAMENTAL_FAMILY_SETS",
    "ALT_EVENT_SETS", "ALT_FLOW_SETS", "ALT_STATUS_SETS",
    "ALT_SUBFAMILIES", "ALT_FAMILY_SETS",
    "pool_exclusions", "clear_pool_exclusions_cache",
    "neutralize_mode", "neutralize_factor_panel", "resolve_panel_path",
]
