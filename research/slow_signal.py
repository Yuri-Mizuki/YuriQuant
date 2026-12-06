"""基本面月频 ICIR 慢信号构造器（纯研究底座层，不依赖 ``evaluation/``）。

2026-12-06 自 ``evaluation.fundamental_blend`` 下沉：此前 ``research.focus_portfolio``
反向 import ``evaluation.fundamental_blend.build_slow_panel``，构成全仓库层唯一一处
``research ↔ evaluation`` 双向循环依赖。下沉后 ``evaluation.fundamental_blend`` 同名
重导出本模块，库层收敛为严格单向 DAG。
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from backtest import calendar as CAL
from research import alla_common as AC

__all__ = ["month_lasts", "load_family_slices", "build_slow_panel"]


def month_lasts(days: pd.DatetimeIndex) -> pd.DatetimeIndex:
    s = pd.Series(days, index=days)
    return pd.DatetimeIndex(s.groupby(s.index.to_period("M")).last())


def load_family_slices(
    names: set,
    dates: pd.DatetimeIndex,
    root: Path,
    subdir: str = "panels_neu",
) -> dict:
    """逐个加载因子面板（默认 panels_neu）并只保留 needed 日期（控制内存峰值）。

    ``subdir="panels_neu_fundind"`` 走 :func:`alla_common.layer_panel_file` 的
    分层解析（基准 ``panels_neu`` + 逐因子覆盖层），自 2026-11-18 起覆盖层只存
    与基准层内容不同的因子。
    """
    out = {}
    for n in sorted(names):
        p = AC.layer_panel_file(n, subdir, root)
        if not p.exists():
            continue
        df = pd.read_parquet(p)
        out[n] = df.reindex(index=dates).astype(np.float32)
        del df
    return out


def build_slow_panel(
    base: dict,
    oos_days: pd.DatetimeIndex,
    ic_months: int,
    embargo_months: int,
    min_cov: float,
    min_months: int,
    extra_family: set | None = None,
    exclude_family: set | None = None,
    panels_subdir: str = "panels_neu",
    log=print,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """返回 (ICIR 慢信号面板, max-ICIR 慢信号面板, 末月权重表)。

    max-ICIR（华泰 6 法对比最优）：w ∝ Σ_s⁻¹μ，μ/Σ = trailing 月度 IC 的均值/
    协方差；24 样本估 n≈50 的协方差严重病态 → 收缩 Σ_s = 0.5Σ + 0.5diag(Σ) +
    1e-6 I，非负解经 active-set 迭代 2 轮。
    """
    close = base["close"]
    all_days = close.index
    t0_days = CAL.month_firsts(oos_days)
    ic_days_all = month_lasts(all_days)
    ic_days_all = ic_days_all[ic_days_all >= t0_days[0] - pd.Timedelta(days=500)]
    fwd20 = close.pct_change(20, fill_method=None).shift(-20)

    needed = pd.DatetimeIndex(sorted(set(t0_days) | set(ic_days_all)))
    family = (set(AC.FUNDAMENTAL_FAMILY_SETS) | set(extra_family or ())) - set(exclude_family or ())
    panels = load_family_slices(family, needed, AC.ds_root(), panels_subdir)
    names = sorted(panels)
    log(f"[slow] 家族因子 {len(family)} 个、面板就绪 "
        f"{len(names)} 个（缺失 {sorted(family - set(names))}）")

    # 月末 IC（spearman = 秩的 pearson），覆盖率不足的月份置 NaN
    fwd_r = fwd20.reindex(ic_days_all).rank(axis=1, pct=True)
    ic_tab = {}
    for n in names:
        z = panels[n].loc[ic_days_all]
        cov = z.notna().mean(axis=1)
        ic = z.rank(axis=1, pct=True).corrwith(fwd_r, axis=1)
        ic_tab[n] = ic.where(cov >= min_cov)
    ic_tab = pd.DataFrame(ic_tab)  # index=月末日, columns=因子

    # 逐信号月：trailing ICIR / max-ICIR 权重（embargo）→ 截面加权 nanmean 合成
    comp_rows, comp_max_rows, weight_rows = {}, {}, []

    def _nanmean(w: pd.Series, t0) -> pd.Series:
        Zt = pd.concat({n: panels[n].loc[t0] for n in w.index}, axis=1)
        present = Zt.notna().mul(w, axis=1)
        return (Zt.mul(w, axis=1)).sum(axis=1) / present.sum(axis=1)

    for t0, m in zip(t0_days, pd.PeriodIndex(t0_days, freq="M")):
        window = ic_tab[(ic_tab.index.to_period("M") <= m - embargo_months)].tail(ic_months)
        mu, sd = window.mean(), window.std()
        icir = (mu / sd.replace(0.0, np.nan)).clip(0.0, 3.0).dropna()
        if len(window) >= min_months and icir.sum() > 0:
            w = icir / icir.sum()
        else:  # 历史不足：等权（覆盖率达标且当月有值的因子）
            ok = window.notna().sum() >= max(6, len(window) // 2)
            w = pd.Series(1.0, index=ok[ok].index)
            w = w / w.sum()
        comp_rows[t0] = _nanmean(w, t0)

        w_max = w
        cols = window.columns[window.notna().sum() >= max(6, int(len(window) * 0.6))]
        if len(window) >= min_months and len(cols) >= 5:
            W = window[cols].fillna(window[cols].mean())
            mu_v = W.mean().to_numpy()
            Sig = np.cov(W.to_numpy(), rowvar=False)
            Sig_s = 0.5 * Sig + 0.5 * np.diag(np.diag(Sig)) \
                + 1e-6 * np.eye(len(cols))
            try:
                wv = np.clip(np.linalg.solve(Sig_s, mu_v), 0.0, None)
                for _ in range(2):  # active-set 迭代逼近非负最优
                    act = wv > 0
                    if act.sum() < 2:
                        break
                    sub = Sig_s[np.ix_(act, act)]
                    sol = np.clip(np.linalg.solve(sub, mu_v[act]), 0.0, None)
                    if sol.sum() <= 0:
                        break
                    wv[:] = 0.0
                    wv[act] = sol / sol.sum()
                w_max = (wv / wv.sum()) if wv.sum() > 0 else w
                w_max = pd.Series(w_max, index=cols)
            except np.linalg.LinAlgError:
                pass
        comp_max_rows[t0] = _nanmean(w_max, t0)
        weight_rows.append({"signal_month": str(m), "n_factors": len(w),
                            **{k: round(float(v), 4) for k, v in
                               w.sort_values(ascending=False).head(8).items()}})

    slow = pd.DataFrame(comp_rows).T.reindex(columns=close.columns) \
        .reindex(oos_days).ffill()
    slow_max = pd.DataFrame(comp_max_rows).T.reindex(columns=close.columns) \
        .reindex(oos_days).ffill()
    weights = pd.DataFrame(weight_rows)
    log(f"[slow] 慢信号面板 {slow.shape}，{len(t0_days)} 个信号月；"
        f"末月 Top ICIR 权重: {weights.iloc[-1, 2:].dropna().astype(float).round(3).to_dict()}")
    return slow, slow_max, weights
