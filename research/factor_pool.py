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
# 1) 在线 13 族原子键集与衍生家族清单（全项目唯一真源）
# ---------------------------------------------------------------------------
#: 具备日频在线尾部计算路径的 13 个因子族清单（scripts/builders/registry.py 直接复用）。
#: 凡不在此白名单（量价前缀 ∪ 12 个显式在线族）内的因子一律视为纯离线因子。
ALPHA_PREFIXES: tuple[str, ...] = ("alpha101_", "alpha158_", "alpha191_", "alpha360_")

FUNDAMENTAL_KEYS: frozenset[str] = frozenset({
    "ln_mktcap", "float_mktcap", "float_ratio",
    "ep_ttm", "bp", "sp_ttm", "pcf_ttm", "pcf", "fcf_yield", "netcf_yield", "peg",
    "roe_ttm", "roa_ttm", "gross_margin", "net_margin", "accruals", "leverage",
    "asset_turnover_ttm", "inv_turnover_ttm", "recv_turnover_ttm", "fin_exp_ratio_ttm",
    "rev_growth_yoy", "np_growth_yoy", "np_growth_sq_yoy", "np_growth_sq_qoq",
    "rev_growth_sq_yoy", "rev_growth_sq_qoq", "oppro_growth_sq_yoy", "oppro_growth_sq_qoq",
    "np_ded_growth_ttm_yoy", "cfo_growth_ttm_yoy", "roic_ttm",
    "div_yield", "div_yield_ttm", "div_payout_ratio",
})
HOLDER_NUM_KEYS: frozenset[str] = frozenset({"holder_num_chg", "holder_num_yoy"})
HOLDER_TOP_KEYS: frozenset[str] = frozenset({
    "top1_holding", "top5_holding", "top10_holding", "top10_hhi", "inst_holding",
})
PLEDGE_KEYS: frozenset[str] = frozenset({
    "goodwill_ratio", "pledge_ratio", "pledge_holder_ratio",
    "frozen_ratio", "profit_notice_chg", "profit_express_np_yoy",
    "profit_express_rev_yoy",
})
CONSTRUCTED_KEYS: frozenset[str] = frozenset({
    "np_ded_ratio", "main_profit_ratio", "ebit_margin",
    "altman_zscore", "debt_to_ebitda", "interest_coverage",
    "np_rev_gap", "rev_recv_gap", "cfo_to_np",
    "margin_delta_ttm", "np_accel_sq", "roe_vol_pit",
    "risky_asset_ratio", "div_growth_yoy", "div_consecutive_years",
})
P5_KEYS: frozenset[str] = frozenset({
    "sue_q", "asset_growth_yoy", "capex_intensity", "spsr",
    "bonus_freq_3y", "ccc", "report_delay", "piotroski_f", "inv_rev_gap",
})
STYLE_KEYS: frozenset[str] = frozenset({
    "rd_exp_ratio_ttm", "current_ratio", "cfo_to_rev_ttm",
    "rd_to_assets_ttm", "selling_exp_ratio_ttm", "admin_exp_ratio_ttm",
    "debt_to_assets", "noncur_liab_ratio", "quick_ratio", "cash_ratio",
    "ebitda_margin_ttm", "op_income_margin_ttm", "goodwill_to_equity",
    "tangible_asset_ratio", "intangible_ratio",
    "cfo_to_assets_ttm", "cfo_to_debt_ttm",
})
EVENT_KEYS: frozenset[str] = frozenset({
    "notice_sue", "notice_profit_ttm", "notice_forecast_hit",
    "express_profit_yoy", "express_rev_yoy", "express_reporting",
    "unlock_ratio_20d",
})
SUE_PLEDGE_KEYS: frozenset[str] = frozenset({
    "sue_notice_cs", "sue_notice_20d", "sue_express_cs", "sue_express_20d",
    "pledge_chg_20d", "pledge_frn_density", "pledge_holder_density",
})
MARGIN_KEYS: frozenset[str] = frozenset({
    "margin_bal_chg_5d", "margin_bal_chg_20d",
    "financing_chg_1d", "securities_chg_1d",
})
MONEYFLOW_KEYS: frozenset[str] = frozenset({
    "lhb_net_buy", "lhb_count_20d", "lhb_net_20d",
    "block_amt_20d", "block_vol_20d",
})
DISC_HOLDER_DYN_KEYS: frozenset[str] = frozenset({
    "block_disc_1d", "block_disc_20d", "block_prem_20d",
    "top10_hold_chg", "holder_stability",
})
STATUS_KEYS: frozenset[str] = frozenset({
    "suspend_ratio_60d", "suspend_count_60d", "is_st", "st_days", "limit_pos",
})
FD_DAILY_KEYS: frozenset[str] = frozenset({
    "fd_tcc", "fd_tcc_g", "fd_grp_abn", "fd_rnbr", "fd_csad21", "fd_mmd21",
    "fd_tr_resid", "fd_utr", "fd_ind_mom", "fd_price_delay", "fd_abn_ret_max",
    "fd_net_cent", "fd_emo_spill", "fd_illiq_ds", "fd_umr_tr", "fd_umr_trv",
    "fd_fear_std", "fd_attn_spill",
})
FD_MINUTE_KEYS: frozenset[str] = frozenset({
    "fd_ent30", "fd_hf_cs", "fd_smart_vwap", "fd_net_support",
    "fd_pk_ridge", "fd_pk_cnt", "fd_main_vol_up", "fd_ds_std", "fd_ds_vol",
    "fd_sigup_pvr", "fd_sigup_pvr_s", "fd_dazzle_vol", "fd_dazzle_ret", "fd_undercurrent",
    "fd_jump", "fd_mod_amp", "fd_traj_illiq", "fd_corr_lagret_tr", "fd_corr_lagret_amt",
    "fd_foc_vol", "fd_foc_amt", "fd_ifle", "fd_elastic", "fd_lcp",
    "fd_rev_imp_pos", "fd_amt_lead", "fd_ex_rtn_max5", "fd_wind_tide",
})
IM_MICRO_KEYS: frozenset[str] = frozenset({
    "im_rv_20d", "im_vol_of_vol_20d", "im_rsj_20d", "im_rskew_20d", "im_rkurt_20d",
    "im_ret_intra_20d", "im_ret_intra_5d", "im_ret_overnight_20d",
    "im_ret_open30_20d", "im_ret_close30_20d", "im_am_pm_diff_20d",
    "im_vwap_dev_20d", "im_pv_corr_20d", "im_pv_corr_std_20d", "im_ret_vol_corr_20d",
    "im_up_vol_ratio_20d", "im_vol_open30_ratio_20d", "im_vol_close30_ratio_20d",
    "im_vol_entropy_20d", "im_amihud_20d", "im_smart_money_20d", "im_smart_money_5d",
})
from factor.intraday_features import FEATURE_DOCS as _IM_STAT_DOCS  # noqa: E402

IM_STAT_KEYS: frozenset[str] = frozenset(f"im_{k}" for k in _IM_STAT_DOCS)

# daily_close.py 已停拉 block_trading / equity_restricted，其下游 6 因子不再纳入
# 在线日更白名单（避免换年重选挑中已停更数据）；保留在原子族键集与 registry 中
# 以兼容历史年份（2022–2025）已入选模型的离线回放/补算。
STALE_OFFLINE_KEYS: frozenset[str] = frozenset({
    "unlock_ratio_20d",
    "block_amt_20d", "block_vol_20d",
    "block_disc_1d", "block_disc_20d", "block_prem_20d",
})

ONLINE_EXPLICIT_KEYS: frozenset[str] = (
    FUNDAMENTAL_KEYS
    | HOLDER_NUM_KEYS | HOLDER_TOP_KEYS
    | PLEDGE_KEYS | CONSTRUCTED_KEYS | P5_KEYS | STYLE_KEYS
    | EVENT_KEYS | SUE_PLEDGE_KEYS | MARGIN_KEYS
    | MONEYFLOW_KEYS | DISC_HOLDER_DYN_KEYS | STATUS_KEYS
    | FD_DAILY_KEYS | FD_MINUTE_KEYS | IM_MICRO_KEYS | IM_STAT_KEYS
) - STALE_OFFLINE_KEYS

# 衍生家族清单（由上方原子键集组合推导，不再手抄第二份）
HOLDER_SETS: frozenset[str] = HOLDER_NUM_KEYS | HOLDER_TOP_KEYS
# ln_mktcap / float_mktcap 属纯 Barra Size 暴露，不归入基本面族（否则 ortho_fundind
# 覆盖层跳过市值中性化使其以 corr=+0.898 漏回模型并抢占基本面保留席位）。
FUNDAMENTAL_SETS: frozenset[str] = (
    (FUNDAMENTAL_KEYS - {"ln_mktcap", "float_mktcap"})
    | PLEDGE_KEYS | CONSTRUCTED_KEYS | P5_KEYS
)
FUNDAMENTAL_FAMILY_SETS: frozenset[str] = HOLDER_SETS | FUNDAMENTAL_SETS

ALT_EVENT_SETS: frozenset[str] = EVENT_KEYS | frozenset(
    k for k in SUE_PLEDGE_KEYS if k.startswith("sue_")
)
ALT_FLOW_SETS: frozenset[str] = MONEYFLOW_KEYS | MARGIN_KEYS | frozenset(
    k for k in DISC_HOLDER_DYN_KEYS if k.startswith("block_")
)
ALT_STATUS_SETS: frozenset[str] = STATUS_KEYS
ALT_SUBFAMILIES: tuple[frozenset[str], ...] = (
    ALT_EVENT_SETS, ALT_FLOW_SETS, ALT_STATUS_SETS,
)
ALT_FAMILY_SETS: frozenset[str] = ALT_EVENT_SETS | ALT_FLOW_SETS | ALT_STATUS_SETS


def is_online_computable(name: str) -> bool:
    """判断因子名是否具备日频在线计算路径（精确白名单，与 registry.py 同源）。"""
    s = str(name)
    return s.startswith(ALPHA_PREFIXES) or s in ONLINE_EXPLICIT_KEYS


def is_offline_only(name: str) -> bool:
    """判断因子名是否无在线日更路径（精确白名单取反，避免黑名单漏拦新离线族）。"""
    return not is_online_computable(name)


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
    "ALPHA_PREFIXES", "FUNDAMENTAL_KEYS", "HOLDER_NUM_KEYS", "HOLDER_TOP_KEYS",
    "PLEDGE_KEYS", "CONSTRUCTED_KEYS", "P5_KEYS", "STYLE_KEYS",
    "EVENT_KEYS", "SUE_PLEDGE_KEYS", "MARGIN_KEYS", "MONEYFLOW_KEYS",
    "DISC_HOLDER_DYN_KEYS", "STATUS_KEYS", "FD_DAILY_KEYS",
    "FD_MINUTE_KEYS", "IM_MICRO_KEYS", "IM_STAT_KEYS", "ONLINE_EXPLICIT_KEYS",
    "is_online_computable", "is_offline_only",
    "pool_exclusions", "clear_pool_exclusions_cache",
    "neutralize_mode", "neutralize_factor_panel", "resolve_panel_path",
]
