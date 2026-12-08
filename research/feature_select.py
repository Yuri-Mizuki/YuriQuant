"""全A滚动实验特征筛选纯函数库（严格 PIT，零全局状态）。

自 ``scripts/pipelines/rolling_grid_alla.py`` 下沉（2026-12-03）：
所有筛选超参经不可变 :class:`SelectConfig` 传入，无模块级可变全局状态，
供滚动实验、单测及未来实盘筛选直接复用。
"""
from __future__ import annotations

import logging
import re
from dataclasses import dataclass

import numpy as np
import pandas as pd

from research.alla_common import FeatureStore
from research.factor_pool import (
    ALT_FAMILY_SETS,
    ALT_SUBFAMILIES,
    FUNDAMENTAL_FAMILY_SETS,
    is_offline_only,
    pool_exclusions,
)

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class SelectConfig:
    """单次特征选择的不可变参数集合（字段直接对应历史常量默认值）。"""
    max_features: int = 50
    min_ic_days: int = 60
    dpp_sigma: float = 0.2
    dedup_top_candidates: int = 150
    reserved_fundamental_slots: int = 8
    reserved_alt_slots: int = 6
    quality_window: int = 500
    rre_min_autocorr: float = 0.0
    rre_stride: int = 4
    alpha360_cap: int = -1
    quality_metric: str = "ic"
    include_fundamental: bool = True
    include_alt: bool = True
    #: 生产可更新准入：True 时按精确在线白名单（13 族）剔除纯离线因子
    online_only: bool = False
    #: 保留席位（基本面/另类）内部相关去重上限；0.0=历史仅浮点相等去重，>0（如 0.85）按截面相关去重
    reserved_max_corr: float = 0.0

    @property
    def include_rre(self) -> bool:
        return self.rre_min_autocorr > 0.0


def score_quality(ic_q: pd.DataFrame, metric: str = "ic") -> pd.Series:
    """质量窗内因子打分（严格 PIT，只用质量窗内已知 IC）。

    - ``"ic"``：历史口径，``|mean(IC)|`` 降序；
    - ``"icir"``：``|mean(IC)| / std(IC)`` 降序，并施加前后半窗同号约束
      （两半窗各自有效 IC 天数 ≥15 且均值反号时剔除；稀疏事件因子不误杀）。
    """
    if metric == "ic":
        return ic_q.mean().abs().sort_values(ascending=False)
    if metric != "icir":
        raise ValueError(f"未知 quality_metric: {metric!r}（可选 'ic' / 'icir'）")
    mu = ic_q.mean()
    sd = ic_q.std().replace(0.0, np.nan)
    score = (mu / sd).abs()
    mid = len(ic_q) // 2
    if mid >= 15:
        h1, h2 = ic_q.iloc[:mid], ic_q.iloc[mid:]
        both_dense = (h1.notna().sum() >= 15) & (h2.notna().sum() >= 15)
        sign_flip = both_dense & ((h1.mean() * h2.mean()) <= 0.0)
        score = score.where(~sign_flip)
    return score.dropna().sort_values(ascending=False)


def select_top_candidates(
    quality: pd.Series,
    top_n: int,
    alpha360_cap: int = -1,
) -> list[str]:
    """从质量排序里取进入 DPP 的前 ``top_n`` 候选，可选限制 ``alpha360_*`` 席位。"""
    if alpha360_cap < 0:
        return list(quality.index)[:top_n]
    non_a360 = [n for n in quality.index if not n.startswith("alpha360_")]
    if alpha360_cap == 0:
        return non_a360[:top_n]

    buckets: dict[str, list[str]] = {}
    for n in quality.index:
        if not n.startswith("alpha360_"):
            continue
        m = re.match(r"^alpha360_([A-Za-z]+)", n)
        ch = m.group(1).upper() if m else "OTHER"
        buckets.setdefault(ch, []).append(n)
    ch_order = sorted(buckets, key=lambda ch: float(quality[buckets[ch][0]]), reverse=True)
    picked_a360: list[str] = []
    pos = {ch: 0 for ch in ch_order}
    while len(picked_a360) < alpha360_cap:
        progressed = False
        for ch in ch_order:
            if len(picked_a360) >= alpha360_cap:
                break
            idx_c = pos[ch]
            if idx_c < len(buckets[ch]):
                picked_a360.append(buckets[ch][idx_c])
                pos[ch] += 1
                progressed = True
        if not progressed:
            break

    keep_non = non_a360[:max(0, top_n - len(picked_a360))]
    chosen = set(picked_a360) | set(keep_non)
    return [n for n in quality.index if n in chosen]


def _dedup_ordered_by_corr(
    ordered: list[str],
    target: int,
    sample_panels: dict[str, pd.DataFrame],
    max_corr: float,
    *,
    already: list[str] | None = None,
    cmat_abs: pd.DataFrame | None = None,
) -> list[str]:
    """按优先级顺序从候选中择优，剔除与已入选席位截面 |corr| >= max_corr 的重复因子。"""
    from research.dpp_selection import corr_matrix

    if target <= 0 or not ordered:
        return []
    base = list(already) if already else []
    if cmat_abs is None:
        pool_names = list(dict.fromkeys(base + ordered))
        avail = [n for n in pool_names if n in sample_panels]
        if len(avail) <= 1:
            return ordered[:target]
        cmat = corr_matrix({n: sample_panels[n] for n in avail}, method="cross").abs()
    else:
        cmat = cmat_abs

    picked: list[str] = []
    for n in ordered:
        if len(picked) >= target:
            break
        if n in base or n in picked:
            continue
        if n in cmat.index:
            check_against = [m for m in (base + picked) if m in cmat.columns]
            if check_against:
                max_c = float(cmat.loc[n, check_against].fillna(0.0).max())
                if max_c >= max_corr:
                    log.debug("  保留席位去重跳过 %s（max|corr|=%.3f >= %.2f）",
                              n, max_c, max_corr)
                    continue
        picked.append(n)
    return picked


def reserve_alt(
    quality: pd.Series,
    reserved_slots: int = 6,
    *,
    sample_panels: dict[str, pd.DataFrame] | None = None,
    max_corr: float = 0.0,
    cmat_abs: pd.DataFrame | None = None,
) -> list[str]:
    """另类数据族保留席位：子族轮转 + 按质量择优 + 同值/可选截面相关去重。"""
    per = max(1, reserved_slots // max(1, len(ALT_SUBFAMILIES)))

    def _dup(qv: float, chosen: list[str]) -> bool:
        return any(abs(qv - float(quality[m])) < 1e-9
                   for m in chosen if m in quality.index)

    if (sample_panels is not None or cmat_abs is not None) and max_corr > 0.0:
        if cmat_abs is None and sample_panels is not None:
            from research.dpp_selection import corr_matrix
            alt_avail = [n for n in quality.index if n in ALT_FAMILY_SETS and n in sample_panels]
            if len(alt_avail) > 1:
                cmat_abs = corr_matrix({n: sample_panels[n] for n in alt_avail}, method="cross").abs()
        out: list[str] = []
        for sub in ALT_SUBFAMILIES:
            sub_cands = [
                n for n in quality.index
                if n in sub and np.isfinite(float(quality[n]))
            ]
            picked = _dedup_ordered_by_corr(
                sub_cands, per, sample_panels or {}, max_corr, already=out, cmat_abs=cmat_abs,
            )
            out.extend(picked)
        if len(out) < reserved_slots:
            rem_cands = [
                n for n in quality.index
                if n in ALT_FAMILY_SETS and n not in out and np.isfinite(float(quality[n]))
            ]
            out.extend(_dedup_ordered_by_corr(
                rem_cands, reserved_slots - len(out), sample_panels or {}, max_corr,
                already=out, cmat_abs=cmat_abs,
            ))
        return out

    out = []
    for sub in ALT_SUBFAMILIES:
        for n in quality.index:
            if len([m for m in out if m in sub]) >= per:
                break
            if n not in sub or n in out:
                continue
            qv = float(quality[n])
            if not np.isfinite(qv) or _dup(qv, out):
                continue
            out.append(n)
    if len(out) < reserved_slots:
        for n in quality.index:
            if len(out) >= reserved_slots:
                break
            if n not in ALT_FAMILY_SETS or n in out:
                continue
            qv = float(quality[n])
            if not np.isfinite(qv) or _dup(qv, out):
                continue
            out.append(n)
    return out


def select_features_for_year(
    year: int,
    horizon: int,
    ic_cache: pd.DataFrame,
    registry: pd.DataFrame,
    store: FeatureStore,
    all_days: pd.DatetimeIndex,
    *,
    cfg: SelectConfig | None = None,
    cut: pd.Timestamp | None = None,
    exclude: set[str] | None = None,
) -> list[str]:
    """某年 OOS 用的特征：质量窗打分 + 证据天数 + 永久池排除 + 保留席位 + DPP 去冗余。"""
    from research.dpp_selection import corr_matrix, dpp_select

    c = cfg or SelectConfig()
    _ = registry  # 保留参数签名兼容（覆盖率门槛已替换为质量窗有效 IC 天数）

    cut = cut if cut is not None else pd.Timestamp(f"{year - 1}-12-31")
    q_days = all_days[all_days <= cut][-c.quality_window:]
    ic_q = ic_cache.loc[ic_cache.index.intersection(q_days)]
    quality = score_quality(ic_q, metric=c.quality_metric)
    n_ic_days = ic_q.notna().sum()
    quality = quality[n_ic_days.reindex(quality.index).fillna(0) >= c.min_ic_days]

    pool_excl = pool_exclusions()
    if pool_excl:
        hit = [n for n in pool_excl if n in quality.index]
        if hit:
            log.debug("  截面池排除 %d 个：%s", len(hit), hit)
            quality = quality.drop(index=hit)

    if c.online_only:
        off_hits = [n for n in quality.index if is_offline_only(n)]
        if off_hits:
            log.info("  online_only 剔除 %d 个无日更路径因子（样例 %s）",
                     len(off_hits), off_hits[:6])
            quality = quality.drop(index=off_hits)

    if exclude:
        hit = [n for n in exclude if n in quality.index]
        if hit:
            log.info("  exclude 剔除 %d/%d：%s（当期榜位次 %s）",
                     len(hit), len(exclude), hit,
                     {n: int(quality.index.get_loc(n)) + 1 for n in hit})
            quality = quality.drop(index=hit)

    if not c.include_fundamental:
        quality = quality.drop(
            index=[n for n in quality.index if n in FUNDAMENTAL_FAMILY_SETS])
    if not c.include_alt:
        quality = quality.drop(
            index=[n for n in quality.index if n in ALT_FAMILY_SETS])

    cands = select_top_candidates(quality, c.dedup_top_candidates, alpha360_cap=c.alpha360_cap)
    sample_days = q_days[::c.rre_stride]
    res_panels: dict[str, pd.DataFrame] | None = None
    res_cmat_abs: pd.DataFrame | None = None
    if c.reserved_max_corr > 0.0:
        res_pool = []
        if c.include_fundamental:
            res_pool.extend(n for n in quality.index if n in FUNDAMENTAL_FAMILY_SETS)
        if c.include_alt:
            res_pool.extend(n for n in quality.index if n in ALT_FAMILY_SETS)
        res_pool = list(dict.fromkeys(res_pool))
        if res_pool:
            _sc = store.get(res_pool[0]).columns[::2]
            res_panels = {
                n: store.get(n).reindex(index=sample_days, columns=_sc)
                for n in res_pool
            }
            if len(res_panels) > 1:
                res_cmat_abs = corr_matrix(res_panels, method="cross").abs()

    reserved: list[str] = []
    extra: list[str] = []
    if c.include_fundamental:
        ab_ok = [n for n in quality.index if n in FUNDAMENTAL_FAMILY_SETS]
        if res_panels is not None and c.reserved_max_corr > 0.0:
            reserved = _dedup_ordered_by_corr(
                ab_ok, min(len(ab_ok), c.reserved_fundamental_slots),
                res_panels, c.reserved_max_corr, cmat_abs=res_cmat_abs,
            )
        else:
            reserved = ab_ok[:min(len(ab_ok), c.reserved_fundamental_slots)]
        extra = [n for n in quality.index
                 if n in FUNDAMENTAL_FAMILY_SETS and n not in cands and n not in reserved]
    if c.include_alt:
        reserved = reserved + reserve_alt(
            quality, reserved_slots=c.reserved_alt_slots,
            sample_panels=res_panels, max_corr=c.reserved_max_corr,
            cmat_abs=res_cmat_abs,
        )
        extra = extra + [n for n in quality.index
                         if n in ALT_FAMILY_SETS and n not in cands and n not in reserved]
    cands = cands + extra

    all_excl = (set(exclude) if exclude else set()) | pool_excl
    if all_excl:
        cands = [n for n in cands if n not in all_excl]
    k_remain = max(0, c.max_features - len(reserved))
    if k_remain == 0:
        return reserved
    if reserved:
        cands = [n for n in cands if n not in reserved]
    if not cands:
        return reserved[:c.max_features]

    sample_names = cands + [n for n in reserved if n not in cands]
    sample_codes = store.get(sample_names[0]).columns[::2]
    sample = {n: store.get(n).reindex(index=sample_days, columns=sample_codes)
              for n in sample_names}

    if c.include_rre:
        from stats.ic import factor_autocorr
        ac = pd.Series({n: factor_autocorr(sample[n]) for n in sample_names})
        keep = set(ac[ac >= c.rre_min_autocorr].index)
        n_cand0, n_res0 = len(cands), len(reserved)
        n_alt_drop = sum(1 for n in reserved if n in ALT_FAMILY_SETS and n not in keep)
        cands = [n for n in cands if n in keep]
        reserved = [n for n in reserved if n in keep]
        log.info("  RRE(autocorr>=%.2f): 候选剔除 %d/%d，席位剔除 %d/%d（另类 %d）",
                 c.rre_min_autocorr, n_cand0 - len(cands), n_cand0,
                 n_res0 - len(reserved), n_res0, n_alt_drop)
        if not cands:
            return reserved[:c.max_features]
        k_remain = max(0, c.max_features - len(reserved))
        if k_remain == 0:
            return reserved

    if len(cands) <= 1:
        return reserved + cands[:k_remain]
    if c.reserved_max_corr > 0.0 and reserved:
        full_corr = corr_matrix(
            {n: sample[n] for n in cands + reserved}, method="cross",
        )
        abs_corr = full_corr.abs()
        res_cols = [r for r in reserved if r in abs_corr.columns]
        drop_dup = [
            n for n in cands
            if res_cols and n in abs_corr.index
            and float(abs_corr.loc[n, res_cols].fillna(0.0).max()) >= c.reserved_max_corr
        ]
        if drop_dup:
            drop_set = set(drop_dup)
            log.debug("  剔除与保留席位高相关候选 %d 个（>=%.2f）：%s",
                      len(drop_dup), c.reserved_max_corr, drop_dup[:5])
            cands = [n for n in cands if n not in drop_set]
            if len(cands) <= 1:
                return reserved + cands[:k_remain]
        corr = full_corr.loc[cands, cands]
    else:
        corr = corr_matrix({n: sample[n] for n in cands}, method="cross")
    res = dpp_select(corr, k=min(len(cands), k_remain),
                     quality=quality.reindex(cands).fillna(0.0), sigma=c.dpp_sigma)
    return reserved + res["selected"]


__all__ = [
    "SelectConfig",
    "score_quality",
    "select_top_candidates",
    "reserve_alt",
    "select_features_for_year",
]
