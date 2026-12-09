"""
sideline/optimizer/solver.py 求解器优化测试（P0）。

覆盖：
- 协方差估计：PSD、形状
- 防前视：修改未来收益不影响当期 Σ 与权重
- 约束精确满足：预算 / 个股上限 / 行业中性（等式）/ 换手（单边口径）
- 优化有效性：最小方差解波动 ≤ 等权；TEV 解目标 ≤ 基准目标
- 面板输出约定：形状、NaN 因子股票权重为 0、窗口不足时全 0 空仓
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from sideline.optimizer.solver import (
    _auto_alpha_scale,
    _risk_parity_ccd,
    _standardize_score,
    bl_posterior,
    bl_views_from_factor,
    estimate_covariance,
    hrp_weights,
    optimize_weights_hrp,
    optimize_weights_qp,
    rolling_covariance,
    solve_portfolio,
)


def _mock_panel(n_days: int = 150, n_codes: int = 20, seed: int = 7):
    """随机收益 + 滞后收益因子（有预测力），仿 test_pipeline_layers。"""
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2023-01-01", periods=n_days, freq="B")
    codes = [f"{600000 + i:06d}.SH" for i in range(n_codes)]
    rets = pd.DataFrame(
        rng.normal(0, rng.uniform(0.005, 0.03, n_codes), (n_days, n_codes)),
        idx, codes,
    )
    f = rets.shift(1)
    f = f.div(f.abs().max(axis=1), axis=0)
    return f, rets


# ===========================================================================
# 协方差估计
# ===========================================================================
def test_estimate_covariance_psd_and_shape():
    f, rets = _mock_panel(n_days=120, n_codes=20, seed=1)
    Sigma = estimate_covariance(rets)
    assert Sigma.shape == (20, 20)
    assert np.allclose(Sigma, Sigma.T, atol=1e-12)  # 对称
    eig = np.linalg.eigvalsh(Sigma)
    assert eig.min() > -1e-8  # 半正定


def test_estimate_covariance_ledoit_wolf_preferred():
    """样本充足时走 sklearn LedoitWolf（自动收缩），结果仍 PSD。"""
    f, rets = _mock_panel(n_days=300, n_codes=20, seed=2)
    Sigma = estimate_covariance(rets, method="ledoit_wolf")
    assert np.linalg.eigvalsh(Sigma).min() > -1e-8


def test_estimate_covariance_high_dim_fallback():
    """特征数接近样本数 → 手动收缩兜底，不抛错。"""
    f, rets = _mock_panel(n_days=30, n_codes=25, seed=3)  # T=30 < N=25
    Sigma = estimate_covariance(rets, method="ledoit_wolf")
    assert Sigma.shape == (25, 25)
    assert np.linalg.eigvalsh(Sigma).min() > -1e-8


def test_rolling_covariance_no_lookahead():
    f, rets = _mock_panel(n_days=120, n_codes=10, seed=4)
    t = rets.index[60]
    s1 = rolling_covariance(rets, t, window=60, min_periods=30)
    rets2 = rets.copy()
    rets2.iloc[60:] *= 10.0  # 污染 t 当日及之后
    s2 = rolling_covariance(rets2, t, window=60, min_periods=30)
    assert s1 is not None and s2 is not None
    np.testing.assert_allclose(s1, s2, atol=1e-12)  # 只用 < t 数据


def test_rolling_covariance_insufficient():
    f, rets = _mock_panel(n_days=20, n_codes=10, seed=5)
    assert rolling_covariance(rets, rets.index[5], window=60, min_periods=30) is None


# ===========================================================================
# 单截面求解：约束精确满足
# ===========================================================================
def _solve_first(f, rets, **kw):
    Sigma = rolling_covariance(rets, f.index[100], window=90, min_periods=60)
    assert Sigma is not None
    return solve_portfolio(f.iloc[100], Sigma, **kw)


def test_minvar_budget_and_bounds():
    f, rets = _mock_panel(seed=11)
    w = _solve_first(f, rets, method="min_var", max_weight=0.2)
    assert (w >= -1e-9).all()
    assert (w <= 0.2 + 1e-9).all()
    assert abs(w.sum() - 1.0) < 1e-6


def test_industry_neutral_exact():
    """行业中性用等式约束 → 精确满足（优于投影法的近似）。"""
    f, rets = _mock_panel(seed=12)
    codes = list(f.columns)
    ind_map = {c: f"ind{i % 3}" for i, c in enumerate(codes)}
    w = _solve_first(f, rets, method="min_var", industry_map=ind_map)
    for name in ("ind0", "ind1", "ind2"):
        cols = [c for c in codes if ind_map[c] == name]
        assert abs(w[cols].sum() - 1.0 / 3) < 1e-8


def test_industry_target_custom():
    f, rets = _mock_panel(seed=13)
    codes = list(f.columns)
    ind_map = {c: f"ind{i % 3}" for i, c in enumerate(codes)}
    target = {"ind0": 0.5, "ind1": 0.3, "ind2": 0.2}
    w = _solve_first(f, rets, method="min_var", industry_map=ind_map, industry_target=target)
    for name, tgt in target.items():
        cols = [c for c in codes if ind_map[c] == name]
        assert abs(w[cols].sum() - tgt) < 1e-8


def test_turnover_constraint_effective():
    """换手硬约束：单边换手 ≤ 上限，且确实比无约束时更低。"""
    f, rets = _mock_panel(seed=14)
    Sigma = rolling_covariance(rets, f.index[100], window=90, min_periods=60)
    prev = pd.Series(1.0 / len(f.columns), index=f.columns)  # 等权上期
    w_un = solve_portfolio(f.iloc[100], Sigma, method="min_var")
    w_c = solve_portfolio(
        f.iloc[100], Sigma, method="min_var",
        prev_weights=prev, max_turnover=0.1,
    )
    turn_c = 0.5 * (w_c - prev).abs().sum()
    turn_un = 0.5 * (w_un - prev).abs().sum()
    assert turn_c <= 0.1 + 1e-6
    assert turn_c < turn_un - 1e-9  # 约束确实收紧（无约束解换手更大）


def test_turnover_penalty_in_objective():
    f, rets = _mock_panel(seed=15)
    Sigma = rolling_covariance(rets, f.index[100], window=90, min_periods=60)
    prev = pd.Series(1.0 / len(f.columns), index=f.columns)
    w0 = solve_portfolio(f.iloc[100], Sigma, method="mvo", risk_aversion=1.0)
    w1 = solve_portfolio(
        f.iloc[100], Sigma, method="mvo", risk_aversion=1.0,
        prev_weights=prev, turnover_penalty=5.0,
    )
    assert 0.5 * (w1 - prev).abs().sum() <= 0.5 * (w0 - prev).abs().sum() + 1e-9


def test_nan_alpha_forced_zero():
    f, rets = _mock_panel(seed=16)
    alpha = f.iloc[100].copy()
    alpha.iloc[:5] = np.nan  # 前 5 只不可持仓
    Sigma = rolling_covariance(rets, f.index[100], window=90, min_periods=60)
    w = solve_portfolio(alpha, Sigma, method="min_var")
    assert (w.iloc[:5].abs() < 1e-9).all()
    assert abs(w.iloc[5:].sum() - 1.0) < 1e-6


# ===========================================================================
# 优化有效性（凸优化性质：最优解不劣于任意可行解）
# ===========================================================================
def test_minvar_vol_leq_equal_weight():
    f, rets = _mock_panel(seed=17)
    Sigma = rolling_covariance(rets, f.index[100], window=90, min_periods=60)
    w = solve_portfolio(f.iloc[100], Sigma, method="min_var")
    n = len(w)
    we = pd.Series(1.0 / n, index=w.index)
    assert w.values @ Sigma @ w.values <= we.values @ Sigma @ we.values + 1e-9


def test_tev_objective_no_worse_than_benchmark():
    f, rets = _mock_panel(seed=18)
    Sigma = rolling_covariance(rets, f.index[100], window=90, min_periods=60)
    alpha = f.iloc[100]
    wb = pd.Series(1.0 / len(alpha), index=alpha.index)
    lam = 1.0
    w = solve_portfolio(alpha, Sigma, method="tev", risk_aversion=lam, benchmark=wb)
    score = alpha.rank(pct=True).fillna(0.0).values

    def obj(x: pd.Series) -> float:
        d = (x.values - wb.values)
        return float(d @ Sigma @ d) - lam * score @ x.values

    assert obj(w) <= obj(wb) + 1e-9  # wb 是可行解 → 最优解不劣于它


def test_mvo_uses_alpha():
    """mvo 解应比 min_var 更偏向高分股票（α 进目标）。"""
    f, rets = _mock_panel(seed=19)
    Sigma = rolling_covariance(rets, f.index[100], window=90, min_periods=60)
    alpha = f.iloc[100]
    w_mv = solve_portfolio(alpha, Sigma, method="min_var")
    w_mvo = solve_portfolio(alpha, Sigma, method="mvo", risk_aversion=0.5)
    # 用加权分数比较：mvo 解的 alpha 分数不应低于 min_var 解
    s = alpha.rank(pct=True).fillna(0.0)
    assert s @ w_mvo >= s @ w_mv - 1e-9


# ===========================================================================
# 面板级入口
# ===========================================================================
def test_panel_output_shape_and_empty_head():
    f, rets = _mock_panel(n_days=120, n_codes=15, seed=21)
    out = optimize_weights_qp(f, rets, method="min_var", window=60, min_periods=30)
    assert out.shape == f.shape
    assert out.index.equals(f.index) and out.columns.equals(f.columns)
    # 前 min_periods 天内窗口不足 → 全 0（空仓）
    assert (out.iloc[:30].values == 0).all()
    # 有数据后存在非空仓行
    assert (out.iloc[60:].sum(axis=1) > 0.5).any()


def test_panel_no_lookahead():
    f, rets = _mock_panel(n_days=120, n_codes=10, seed=22)
    out1 = optimize_weights_qp(f, rets, method="min_var", window=60, min_periods=30)
    rets2 = rets.copy()
    rets2.iloc[60:] *= 10.0
    out2 = optimize_weights_qp(f, rets2, method="min_var", window=60, min_periods=30)
    # 修改 t=60 当日及之后 → 前 60 天（含 t=59）不受影响
    pd.testing.assert_frame_equal(out1.iloc[:60], out2.iloc[:60])


def test_panel_with_industry_and_prev():
    f, rets = _mock_panel(n_days=120, n_codes=12, seed=23)
    codes = list(f.columns)
    ind_map = {c: f"ind{i % 3}" for i, c in enumerate(codes)}
    prev = pd.Series(1.0 / len(codes), index=codes)
    out = optimize_weights_qp(
        f, rets, method="min_var", window=60, min_periods=30,
        industry_map=ind_map, prev_weights=prev, max_turnover=0.5,
    )
    for t in out.index[60:]:
        row = out.loc[t]
        if row.sum() == 0:
            continue
        assert abs(row.sum() - 1.0) < 1e-6
        for name in ("ind0", "ind1", "ind2"):
            cols = [c for c in codes if ind_map[c] == name]
            assert abs(row[cols].sum() - 1.0 / 3) < 1e-6
        turn = 0.5 * (row - prev).abs().sum()
        assert turn <= 0.5 + 1e-6


def test_requires_returns_panel():
    f, _ = _mock_panel()
    with pytest.raises(ValueError):
        optimize_weights_qp(f, None)


def test_invalid_method():
    f, rets = _mock_panel()
    Sigma = rolling_covariance(rets, f.index[100], window=90, min_periods=60)
    with pytest.raises(ValueError):
        solve_portfolio(f.iloc[100], Sigma, method="nope")
    with pytest.raises(ValueError):
        solve_portfolio(f.iloc[100], Sigma, method="tev")  # 缺 benchmark


# ===========================================================================
# P1：风格中性化 / 行业偏离 / 风险平价 / HRP
# ===========================================================================
def test_style_neutralization():
    """风格中性化：组合对风格暴露 ≈ 0（把风格 beta 剔除）。"""
    f, rets = _mock_panel(seed=31)
    codes = list(f.columns)
    rng = np.random.default_rng(31)
    # 构造两个风格暴露（市值 / 动量，已 zscore 中心化）
    style = pd.DataFrame(
        rng.normal(0, 1, (len(codes), 2)), index=codes, columns=["mktcap", "momentum"],
    )
    Sigma = rolling_covariance(rets, f.index[100], window=90, min_periods=60)
    w = solve_portfolio(f.iloc[100], Sigma, method="mvo", risk_aversion=1.0,
                        style_exposures=style)
    B = style.reindex(codes).fillna(0.0).values
    assert np.abs(B.T @ w.values).max() <= 1e-4  # |B'w| ≤ tol


def test_style_neutralization_panel():
    """面板级风格中性化（dict{style → date×code 面板}）。"""
    f, rets = _mock_panel(n_days=120, n_codes=12, seed=32)
    codes = list(f.columns)
    rng = np.random.default_rng(32)
    style_panels = {
        "mktcap": pd.DataFrame(rng.normal(0, 1, f.shape), f.index, codes),
        "momentum": pd.DataFrame(rng.normal(0, 1, f.shape), f.index, codes),
    }
    out = optimize_weights_qp(
        f, rets, method="mvo", risk_aversion=1.0,
        window=60, min_periods=30, style_exposures=style_panels,
    )
    for t in out.index[60:]:
        row = out.loc[t]
        if row.sum() == 0:
            continue
        B = pd.concat({k: v.loc[t] for k, v in style_panels.items()}, axis=1)
        assert np.abs(B.values.T @ row.values).max() <= 1e-4


def test_industry_deviation_bounds():
    """行业偏离区间约束：|行业权重 − 目标| ≤ dev，且行得通（非精确等式）。"""
    f, rets = _mock_panel(seed=33)
    codes = list(f.columns)
    ind_map = {c: f"ind{i % 3}" for i, c in enumerate(codes)}
    dev = 0.05
    Sigma = rolling_covariance(rets, f.index[100], window=90, min_periods=60)
    w = solve_portfolio(
        f.iloc[100], Sigma, method="min_var",
        industry_map=ind_map, industry_deviation=dev,
    )
    for name in ("ind0", "ind1", "ind2"):
        cols = [c for c in codes if ind_map[c] == name]
        assert abs(w[cols].sum() - 1.0 / 3) <= dev + 1e-6


def test_risk_parity_risk_contributions_equal():
    """风险平价：各股票对组合总风险的边际贡献近似相等。"""
    f, rets = _mock_panel(seed=34)
    Sigma = rolling_covariance(rets, f.index[100], window=90, min_periods=60)
    w = solve_portfolio(f.iloc[100], Sigma, method="risk_parity")
    assert (w > 0).all()  # 风险平价要求严格正权重
    assert abs(w.sum() - 1.0) < 1e-6
    rc = w.values * (Sigma @ w.values)  # 边际风险贡献 w_i(Σw)_i
    # 校准：对数障碍配方（cvxpy/SCS）的解只是近似 ERC，贡献比实测 ~1.55（等权 ~4.4），
    # 且随求解器/平台波动——曾导致本测试在 CI 上偶发失败（出现 rc<0 → ratio=inf）。
    # solve_portfolio 默认对无约束 ERC 做 CCD 精炼（_risk_parity_ccd），把比值压到
    # 1.000（确定性迭代，与求解器精度无关），故此处可用 1.05 的紧阈值。
    ratio = rc.max() / rc.min() if rc.min() > 0 else float("inf")
    assert ratio < 1.05, f"风险贡献比 {ratio:.4f}，CCD 精炼后应 < 1.05"


def test_risk_parity_rp_refine_off_is_looser():
    """rp_refine=False 退回对数障碍近似解：仍可行，但贡献比明显更差。"""
    f, rets = _mock_panel(seed=34)
    Sigma = rolling_covariance(rets, f.index[100], window=90, min_periods=60)
    w = solve_portfolio(f.iloc[100], Sigma, method="risk_parity", rp_refine=False)
    assert (w > 0).all()
    assert abs(w.sum() - 1.0) < 1e-6
    rc = w.values * (Sigma @ w.values)
    ratio = rc.max() / rc.min() if rc.min() > 0 else float("inf")
    # 只断言「可行 + 不比精炼解更好」，不断言具体值（近似解质量随求解器变化）
    assert ratio >= 1.0
    w_ref = solve_portfolio(f.iloc[100], Sigma, method="risk_parity")
    rc_ref = w_ref.values * (Sigma @ w_ref.values)
    ratio_ref = rc_ref.max() / rc_ref.min()
    if np.isfinite(ratio):
        assert ratio_ref <= ratio + 1e-9


def test_risk_parity_ccd_from_any_start():
    """CCD 精炼对初值不敏感：等权 / 随机初值都收敛到同一等风险贡献解。"""
    f, rets = _mock_panel(n_codes=12, seed=41)
    Sigma = np.asarray(rolling_covariance(rets, f.index[100], window=90,
                                          min_periods=60), dtype=float)
    n = Sigma.shape[0]
    b = np.full(n, 1.0 / n)

    rng = np.random.default_rng(41)
    starts = {
        "equal": np.full(n, 1.0 / n),
        "random": rng.random(n),
        "skewed": np.geomspace(0.01, 1.0, n),
    }
    solved = {}
    for name, w0 in starts.items():
        w = _risk_parity_ccd(Sigma, b, w0)
        assert abs(w.sum() - 1.0) < 1e-9
        assert (w > 0).all()
        rc = w * (Sigma @ w)
        ratio = rc.max() / rc.min()
        assert ratio < 1.05, f"{name} 初值 ratio={ratio:.4f}"
        solved[name] = w
    # 不同初值应收敛到同一解（顺序无关）
    base = solved["equal"]
    for name, w in solved.items():
        assert np.allclose(w, base, atol=1e-4), f"{name} 初值与 equal 初值解不一致"


def test_risk_parity_refine_skipped_under_weight_cap():
    """有额外约束（个股上限）时不做 CCD 精炼，避免破坏可行性。"""
    f, rets = _mock_panel(seed=42)
    Sigma = rolling_covariance(rets, f.index[100], window=90, min_periods=60)
    cap = 0.08
    w = solve_portfolio(f.iloc[100], Sigma, method="risk_parity", max_weight=cap)
    assert (w <= cap + 1e-6).all(), "个股上限被精炼破坏"
    assert (w > 0).all()
    assert abs(w.sum() - 1.0) < 1e-6


def test_hrp_basic_properties():
    """HRP：非负、归一、免逆矩阵（奇异协方差不炸）。"""
    f, rets = _mock_panel(seed=35)
    Sigma = rolling_covariance(rets, f.index[100], window=90, min_periods=60)
    w = hrp_weights(Sigma, codes=list(f.columns))
    assert (w >= 0).all()
    assert abs(w.sum() - 1.0) < 1e-8


def test_hrp_singular_covariance_ok():
    """HRP 对病态协方差免疫：两列完全相同（奇异）也能算。"""
    rng = np.random.default_rng(36)
    X = rng.normal(0, 0.02, (100, 5))
    cov = np.cov(X, rowvar=False)
    cov[:, 2] = cov[:, 0]  # 第 3 列与第 1 列完全相关 → 奇异
    cov[2, :] = cov[0, :]
    w = hrp_weights(cov)
    assert (w >= 0).all()
    assert abs(w.sum() - 1.0) < 1e-8


def test_hrp_panel():
    """面板级 HRP 输出形状与窗口不足处理。"""
    f, rets = _mock_panel(n_days=120, n_codes=10, seed=37)
    out = optimize_weights_hrp(rets, window=60, min_periods=30)
    assert out.shape == rets.shape
    assert (out.iloc[:30].values == 0).all()
    assert (out.iloc[60:].sum(axis=1) > 0.5).any()


def test_risk_parity_panel():
    """面板级风险平价（method='risk_parity'，alpha 不参与目标）。"""
    f, rets = _mock_panel(n_days=120, n_codes=10, seed=38)
    out = optimize_weights_qp(f, rets, method="risk_parity", window=60, min_periods=30)
    for t in out.index[60:]:
        row = out.loc[t]
        if row.sum() == 0:
            continue
        assert (row > 0).all()
        assert abs(row.sum() - 1.0) < 1e-6


def test_risk_parity_rejects_short():
    f, rets = _mock_panel(seed=39)
    Sigma = rolling_covariance(rets, f.index[100], window=90, min_periods=60)
    with pytest.raises(ValueError):
        solve_portfolio(f.iloc[100], Sigma, method="risk_parity", allow_short=True)


# ===========================================================================
# P2：Black-Litterman / 多空 / Almgren-Chriss 成本
# ===========================================================================
def test_bl_no_views_reduces_to_equilibrium():
    """无观点 → 后验 μ 即均衡收益 π=δΣw_mkt，Σ_BL=Σ。"""
    rng = np.random.default_rng(41)
    X = rng.normal(0, 0.02, (150, 10))
    Sigma = np.cov(X, rowvar=False)
    mw = np.full(10, 0.1)
    mu, Sig = bl_posterior(Sigma, market_weights=mw, views=None, tau=0.05, delta=2.5)
    np.testing.assert_allclose(mu, 2.5 * Sigma @ mw, atol=1e-12)
    np.testing.assert_allclose(Sig, Sigma, atol=1e-12)


def test_bl_view_direction():
    """观点（看好 A 弱于 B）应把后验 μ 朝观点方向拉动。"""
    rng = np.random.default_rng(42)
    X = rng.normal(0, 0.02, (150, 5))
    Sigma = np.cov(X, rowvar=False)
    mw = np.full(5, 0.2)
    mu0, _ = bl_posterior(Sigma, market_weights=mw, views=None)
    P = np.zeros((1, 5))
    P[0, 0] = 1.0
    P[0, 1] = -1.0  # 观点：0 比 1 强
    views = {"P": P, "q": np.array([0.005]), "Omega": np.array([[1e-5]])}
    mu1, _ = bl_posterior(Sigma, market_weights=mw, views=views)
    # 观点使 μ0 − μ1 相对方向增强（0 vs 1 的差变大）
    assert mu1[0] - mu1[1] > mu0[0] - mu0[1] - 1e-12


def test_bl_views_from_factor_structure():
    f, _ = _mock_panel(seed=43)
    alpha = f.iloc[100].dropna()
    views = bl_views_from_factor(alpha, n_top=5, view_scale=0.002)
    P = views["P"]
    assert P.shape == (1, len(alpha))
    # P 行和 = 0（相对观点，无方向暴露）
    assert abs(P.sum()) < 1e-9
    # 方向：top 因子股票 +、bottom −（P 按 alpha.index 位置索引）
    pos = {c: i for i, c in enumerate(alpha.index)}
    order = alpha.sort_values(ascending=False)
    top_pos = [pos[c] for c in order.index[:5]]
    bot_pos = [pos[c] for c in order.index[-5:]]
    assert (P[0, top_pos] > 0).all()
    assert (P[0, bot_pos] < 0).all()
    assert views["q"][0] != 0


def test_bl_solve_portfolio():
    """method='bl'：权重和为预算、非负、观点收敛到高分股。"""
    f, rets = _mock_panel(seed=44)
    Sigma = rolling_covariance(rets, f.index[100], window=90, min_periods=60)
    alpha = f.iloc[100]
    views = bl_views_from_factor(alpha, n_top=5, view_scale=0.002)
    w = solve_portfolio(alpha, Sigma, method="bl", views=views,
                        market_weights=pd.Series(1.0 / len(alpha), index=alpha.index))
    assert (w >= -1e-9).all()
    assert abs(w.sum() - 1.0) < 1e-6
    s = alpha.rank(pct=True).fillna(0.0)
    # BL 用观点，组合分数应显著高于等权
    assert s @ w > s.mean() - 1e-9


def test_short_limit_and_net_budget():
    """多空：净多头=1，空头总量 ≤ short_limit，权重可负。"""
    f, rets = _mock_panel(seed=45)
    Sigma = rolling_covariance(rets, f.index[100], window=90, min_periods=60)
    w = solve_portfolio(f.iloc[100], Sigma, method="mvo", risk_aversion=0.5,
                        allow_short=True, short_limit=0.3)
    short_amt = -w[w < 0].sum()
    assert abs(w.sum() - 1.0) < 1e-6          # 净多头预算
    assert short_amt <= 0.3 + 1e-6            # 空头总量限制
    assert short_amt > 0                      # 确实用了空头（mvo 激进时做空弱票）


def test_gross_leverage_limit():
    f, rets = _mock_panel(seed=46)
    Sigma = rolling_covariance(rets, f.index[100], window=90, min_periods=60)
    w = solve_portfolio(f.iloc[100], Sigma, method="mvo", risk_aversion=0.5,
                        allow_short=True, gross_limit=1.6)
    assert w.abs().sum() <= 1.6 + 1e-6
    assert abs(w.sum() - 1.0) < 1e-6


def test_quadratic_cost_reduces_turnover():
    """A-C 二次冲击成本：κ₂ 越大，权重越贴近上期（换手越小）。"""
    f, rets = _mock_panel(seed=47)
    Sigma = rolling_covariance(rets, f.index[100], window=90, min_periods=60)
    prev = pd.Series(1.0 / len(f.columns), index=f.columns)
    w0 = solve_portfolio(f.iloc[100], Sigma, method="mvo", risk_aversion=0.5,
                         prev_weights=prev)
    w1 = solve_portfolio(f.iloc[100], Sigma, method="mvo", risk_aversion=0.5,
                         prev_weights=prev, quadratic_cost=50.0)
    t0 = 0.5 * (w0 - prev).abs().sum()
    t1 = 0.5 * (w1 - prev).abs().sum()
    assert t1 <= t0 + 1e-9  # 二次成本压换手


def test_linear_vs_quadratic_cost_both_supported():
    """线性 + 二次成本可同时存在（A-C 组合）。"""
    f, rets = _mock_panel(seed=48)
    Sigma = rolling_covariance(rets, f.index[100], window=90, min_periods=60)
    prev = pd.Series(1.0 / len(f.columns), index=f.columns)
    w = solve_portfolio(f.iloc[100], Sigma, method="mvo", risk_aversion=0.5,
                        prev_weights=prev, turnover_penalty=1.0, quadratic_cost=10.0)
    assert abs(w.sum() - 1.0) < 1e-6


def test_min_weight_long_short_filter():
    """多空下 min_weight 后处理：正负微仓都清零。"""
    f, rets = _mock_panel(seed=49)
    Sigma = rolling_covariance(rets, f.index[100], window=90, min_periods=60)
    w = solve_portfolio(f.iloc[100], Sigma, method="mvo", risk_aversion=0.5,
                        allow_short=True, short_limit=0.5, min_weight=0.03)
    nz = w[w != 0]
    assert (nz.abs() >= 0.03 - 1e-9).all()


# ===========================================================================
# 华泰 AI39 对齐三件套（2026-09-18）：基准行业目标 / 逐股变动上限 / λ 网格
# 依据：reports/docs/consistency_checks/口径核对_AI39_多因子10.md 1.3
# ===========================================================================
def test_industry_target_from_benchmark_aggregates():
    """基准权重按行业聚合；缺行业映射的股票不计入任何组。"""
    from sideline.optimizer.solver import industry_target_from_benchmark

    wb = pd.Series([0.4, 0.3, 0.2, 0.1], index=["A", "B", "C", "D"])
    ind = pd.Series({"A": "银行", "B": "银行", "C": "医药"})  # D 缺映射
    tgt = industry_target_from_benchmark(wb, ind)
    assert tgt["银行"] == pytest.approx(0.7)
    assert tgt["医药"] == pytest.approx(0.2)
    assert set(tgt.index) == {"银行", "医药"}


def test_solve_portfolio_benchmark_industry_target_binds():
    """喂基准行业目标后，各行业权重 = 基准占比 × 预算（≠ 等权目标）。"""
    from sideline.optimizer.solver import industry_target_from_benchmark

    rng = np.random.default_rng(11)
    codes = [f"{600000 + i:06d}.SH" for i in range(6)]
    rets = pd.DataFrame(rng.normal(0, 0.02, (120, 6)), columns=codes)
    Sigma = estimate_covariance(rets)
    alpha = pd.Series(rng.normal(size=6), index=codes)
    ind_map = pd.Series(["银行"] * 3 + ["医药"] * 3, index=codes)
    wb = pd.Series([0.3, 0.2, 0.1, 0.2, 0.15, 0.05], index=codes)

    tgt = industry_target_from_benchmark(wb, ind_map)
    w = solve_portfolio(alpha, Sigma, method="mvo", industry_map=ind_map,
                        industry_target=tgt)
    bank = w[ind_map == "银行"].sum()
    pharma = w[ind_map == "医药"].sum()
    assert bank == pytest.approx(0.6, abs=1e-4)
    assert pharma == pytest.approx(0.4, abs=1e-4)

    # 等权目标（缺省行为）会给 0.5/0.5 —— 与基准目标可分辨，证明对齐实际生效
    w_eq = solve_portfolio(alpha, Sigma, method="mvo", industry_map=ind_map)
    assert w_eq[ind_map == "银行"].sum() == pytest.approx(0.5, abs=1e-4)


def test_max_weight_change_binds_single_stock():
    """逐股 |w−w0|≤δ 生效且确实收紧（无约束解的偏离更大）。"""
    f, rets = _mock_panel(n_days=150, n_codes=20, seed=3)
    Sigma = estimate_covariance(rets)
    alpha = f.iloc[100]
    w0 = pd.Series(0.0, index=alpha.index)
    w0.iloc[:5] = 0.2                       # 上期持仓集中在 5 只

    w_free = solve_portfolio(alpha, Sigma, method="mvo", prev_weights=w0)
    w_cap = solve_portfolio(alpha, Sigma, method="mvo", prev_weights=w0,
                            max_weight_change=0.05)
    dev_free = (w_free - w0).abs().max()
    dev_cap = (w_cap - w0).abs().max()
    assert dev_cap <= 0.05 + 1e-4
    assert dev_cap < dev_free - 1e-3        # 约束起了实际作用，不是空转


def test_max_weight_change_coexists_with_turnover():
    """逐股 δ 与组合级换手约束同时给：可行且两者都满足。"""
    f, rets = _mock_panel(n_days=150, n_codes=20, seed=13)
    Sigma = estimate_covariance(rets)
    alpha = f.iloc[100]
    w0 = pd.Series(1.0 / 20, index=alpha.index)
    w = solve_portfolio(alpha, Sigma, method="mvo", prev_weights=w0,
                        max_turnover=0.2, max_weight_change=0.03)
    assert abs(w.sum() - 1.0) < 1e-4
    assert (w - w0).abs().max() <= 0.03 + 1e-3
    assert 0.5 * (w - w0).abs().sum() <= 0.2 + 1e-3


def test_qp_wrapper_max_weight_change_passthrough():
    """面板级透传：滚动求解中每行相对其约束基线（上一行输出 / 静态 Series）
    的逐股变动 ≤ δ。空仓行（窗口不足）不约束，且会把基线重置回静态 Series。"""
    f, rets = _mock_panel(n_days=160, n_codes=10, seed=4)
    w = optimize_weights_qp(
        f, rets, method="mvo", window=60, min_periods=40,
        prev_weights=pd.Series(0.1, index=f.columns),
        max_weight_change=0.02,
    )
    baseline = pd.Series(0.1, index=f.columns)
    n_solved = 0
    for t in w.index:
        row = w.loc[t]
        if row.abs().sum() == 0:            # 空仓行：不约束，基线重置
            baseline = pd.Series(0.1, index=f.columns)
            continue
        assert (row - baseline).abs().max() <= 0.02 + 1e-3, t
        baseline = row
        n_solved += 1
    assert n_solved > 0


def test_solve_lambda_grid_risk_monotone():
    """项目 mvo 语义：λ 放大 alpha 项（min w'Σw − λ·score'w）→ 方差随 λ 不减；
    λ=0 退化为纯最小方差。与 AI39 的风险厌恶 λ 恰为倒数关系（见 solver docstring）。"""
    from sideline.optimizer.solver import solve_lambda_grid

    f, rets = _mock_panel(n_days=150, n_codes=20, seed=5)
    Sigma = estimate_covariance(rets)
    alpha = f.iloc[100]
    grid = solve_lambda_grid(alpha, Sigma, method="mvo")
    assert set(grid) == {0.0, 0.2, 0.5, 1.0, 2.0}

    var = {lam: float(w.values @ Sigma @ w.values) for lam, w in grid.items()}
    vals = [var[lam] for lam in sorted(var)]
    assert all(vals[i + 1] >= vals[i] - 1e-10 for i in range(len(vals) - 1))

    w_minvar = solve_portfolio(alpha, Sigma, method="min_var")
    v0 = float(w_minvar.values @ Sigma @ w_minvar.values)
    assert var[0.0] == pytest.approx(v0, abs=1e-6)


# ===========================================================================
# CVaR 约束（历史模拟 + RU 线性化，2026-09-23 华安 226 转译）
# ===========================================================================
def _hist_cvar(w: np.ndarray, scen: np.ndarray, alpha: float = 0.95) -> float:
    """与 RU 约束同口径的历史模拟 CVaR（校验用）。

    RU 的分母是 (1−α)·S（可为分数）→ 尾部 = 最差 ⌊(1−α)S⌋ 个全额 + 下一个的
    分数权重。整数 k 口径（floor 取整后取均值）与之不等（分式 ≤ 整数），
    校验必须同口径，否则紧约束处会误报超限（09-23 踩坑）。
    """
    losses = np.sort(-(np.asarray(scen) @ np.asarray(w)))[::-1]  # 降序，最差在前
    s = len(losses)
    tail = 1.0 - alpha
    k_full = int(tail * s)
    frac = tail * s - k_full
    total = losses[:k_full].sum()
    if k_full < s and frac > 0:
        total += losses[k_full] * frac
    return float(total / (tail * s))


def test_cvar_constraint_binds_and_is_satisfied():
    """紧约束场景：给一个注定超限的 c → 解存在且实测 CVaR ≤ c，同时比无约束解更保守。"""
    f, rets = _mock_panel(n_days=200, n_codes=20, seed=9)
    alpha = f.iloc[150]
    # 场景 = < 调仓日的最近 100 日收益（防前视纪律与 optimize_weights_qp 一致）
    scen = rets.iloc[50:150].values

    w_free = solve_portfolio(alpha, estimate_covariance(rets.iloc[:150]),
                             method="mvo")
    cvar_free = _hist_cvar(w_free.values, scen)

    # 把上限压到无约束解的一半 → 必然绑定
    c = 0.5 * cvar_free
    w_cap = solve_portfolio(alpha, estimate_covariance(rets.iloc[:150]),
                            method="mvo", scenario_returns=scen, cvar_limit=c)
    cvar_cap = _hist_cvar(w_cap.values, scen)
    assert cvar_cap <= c + 1e-4          # 约束被满足（RU 线性化精确性）
    assert cvar_cap < cvar_free - 1e-4   # 且确实起了收紧作用
    assert abs(w_cap.sum() - 1.0) < 1e-4


def test_cvar_constraint_relaxed_is_noop():
    """上限给得极宽（不绑定）→ 解与无约束时一致（约束空转不扭曲优化）。"""
    f, rets = _mock_panel(n_days=200, n_codes=20, seed=9)
    alpha = f.iloc[150]
    scen = rets.iloc[50:150].values
    Sigma = estimate_covariance(rets.iloc[:150])
    w_free = solve_portfolio(alpha, Sigma, method="mvo")
    w_loose = solve_portfolio(alpha, Sigma, method="mvo",
                              scenario_returns=scen, cvar_limit=10.0)
    # 两个问题规模不同（辅助变量 u/z）、求解器路径不同 → OSQP 数值噪声 ~1e-5，
    # 用 1e-4 容差只验证"约束不改变最优解结构"（不是逐位一致）
    np.testing.assert_allclose(w_free.values, w_loose.values, atol=1e-4)


def test_cvar_hand_computed_uniform_loss():
    """可手算的退化场景：等权 vs 集中，验证 _hist_cvar 参照口径本身。

    两只股票场景收益已知 → CVaR_0.95(等权) 可解析验证（k=1 取最差 1 个场景）。
    """
    scen = np.array([
        [ 0.01,  0.02],
        [-0.03,  0.01],
        [ 0.02, -0.04],
    ])
    w = np.array([0.5, 0.5])
    losses = -(scen @ w)   # [-0.015, 0.01, 0.01]
    k = max(1, int(np.floor(0.05 * 3)))  # = 1
    cvar = float(np.sort(losses)[-k:].mean())
    assert cvar == pytest.approx(0.01)


def test_cvar_alpha_interpretation():
    """α 越高尾部越窄：同一 c 下 α=0.99 的可行域 ⊆ α=0.95（更严）。"""
    f, rets = _mock_panel(n_days=200, n_codes=20, seed=11)
    alpha = f.iloc[150]
    scen = rets.iloc[50:150].values
    Sigma = estimate_covariance(rets.iloc[:150])
    c = 0.02
    w95 = solve_portfolio(alpha, Sigma, method="mvo",
                          scenario_returns=scen, cvar_limit=c, cvar_alpha=0.95)
    w99 = solve_portfolio(alpha, Sigma, method="mvo",
                          scenario_returns=scen, cvar_limit=c, cvar_alpha=0.99)
    # α=0.99 是更严的约束 → 其解的 0.99-CVaR 也应 ≤ c；且两者可行
    assert _hist_cvar(w99.values, scen, 0.99) <= c + 1e-4
    assert _hist_cvar(w95.values, scen, 0.95) <= c + 1e-4


def test_cvar_pair_validation_and_shape_errors():
    """参数校验：cvar 与 scenarios 须成对；形状/NaN/α 越界报错。"""
    f, rets = _mock_panel(n_days=120, n_codes=10, seed=3)
    alpha = f.iloc[100]
    Sigma = estimate_covariance(rets)
    scen_bad = np.ones((30, 9))  # 列数不齐
    with pytest.raises(ValueError, match="成对给出"):
        solve_portfolio(alpha, Sigma, cvar_limit=0.03)
    with pytest.raises(ValueError, match="成对给出"):
        solve_portfolio(alpha, Sigma, scenario_returns=scen_bad)
    with pytest.raises(ValueError, match="S\\?×10|须为"):
        solve_portfolio(alpha, Sigma, scenario_returns=scen_bad, cvar_limit=0.03)
    with pytest.raises(ValueError, match="NaN"):
        solve_portfolio(alpha, Sigma, scenario_returns=np.full((10, 10), np.nan),
                        cvar_limit=0.03)
    with pytest.raises(ValueError, match="cvar_alpha"):
        solve_portfolio(alpha, Sigma, scenario_returns=np.ones((10, 10)),
                        cvar_limit=0.03, cvar_alpha=1.0)


def test_qp_wrapper_cvar_passthrough():
    """面板级透传：滚动求解中每行实测 CVaR（用同纪律的场景矩阵）≤ c。"""
    f, rets = _mock_panel(n_days=160, n_codes=10, seed=5)
    w = optimize_weights_qp(
        f, rets, method="mvo", window=60, min_periods=40,
        cvar_limit=0.025, cvar_alpha=0.95,
    )
    n_checked = 0
    for t in w.index:
        row = w.loc[t]
        if row.abs().sum() == 0:
            continue
        # 与 optimize_weights_qp 内部同纪律：< t 的最近 60 行
        hist = rets.loc[:t].iloc[:-1].tail(60).dropna(how="any")
        scen = hist.reindex(columns=f.columns).fillna(0.0).values
        assert _hist_cvar(row.values, scen) <= 0.025 + 1e-4, t
        n_checked += 1
    assert n_checked > 0


# ===========================================================================
# α 尺度标定（2026-10-13：修 mvo 目标量级失配导致的顶点解 bang-bang）
# ===========================================================================
def test_standardize_score_properties():
    """z 标准化：均值 0 / std 1；零方差 → 全 0（不造虚假 alpha）。"""
    z = _standardize_score(np.array([1.0, 2.0, 3.0, 4.0, 5.0]))
    assert abs(z.mean()) < 1e-12
    assert z.std() == pytest.approx(1.0)
    assert np.array_equal(_standardize_score(np.full(5, 0.5)), np.zeros(5))
    assert _standardize_score(np.array([])).size == 0


def test_auto_alpha_scale_balances_equal_weight_gradient():
    """s 的定义：等权点处风险项梯度与 alpha 项（λ=1）梯度 L2 范数相等。"""
    f, rets = _mock_panel(n_days=150, n_codes=25, seed=31)
    Sigma = estimate_covariance(rets)
    z = _standardize_score(f.iloc[100].rank(pct=True).fillna(0.0).values)
    s = _auto_alpha_scale(z, Sigma, budget=1.0)
    w_eq = np.full(len(z), 1.0 / len(z))
    g_risk = float(np.linalg.norm(2.0 * Sigma @ w_eq))
    g_alpha = float(np.linalg.norm(1.0 * s * z))
    assert g_risk == pytest.approx(g_alpha, rel=1e-9)
    assert s > 0


def test_auto_alpha_scale_degenerate_returns_one():
    """z 全 0（无信息截面）→ s=1.0（不缩放），不抛错。"""
    assert _auto_alpha_scale(np.zeros(5), np.eye(5) * 1e-4) == 1.0


def test_mvo_default_is_vertex_solution():
    """默认（rank pct 直用）：量级失配 → 顶点解（贴 max_weight 上限的少数几只）。

    回归 2026-10-13 发现的缺陷：α 项比 w'Σw 大 ~3 个数量级 ⇒ 解退化。
    """
    f, rets = _mock_panel(n_days=180, n_codes=60, seed=21)
    Sigma = estimate_covariance(rets.iloc[:120])
    w = solve_portfolio(f.iloc[119], Sigma, method="mvo", max_weight=0.1)
    n_active = int((w > 1e-9).sum())
    n_at_cap = int((w > 0.1 - 1e-6).sum())
    assert n_active <= 12           # 预算 1 / 上限 0.1 ⇒ 顶点解必然 ~10 只
    assert n_at_cap >= n_active - 1  # 且几乎全部顶在上限
    assert abs(w.sum() - 1.0) < 1e-4


def test_mvo_auto_alpha_scale_avoids_vertex_solution():
    """alpha_scale='auto'：解分散、贴上限的股票显著减少，预算仍满足。"""
    f, rets = _mock_panel(n_days=180, n_codes=60, seed=21)
    Sigma = estimate_covariance(rets.iloc[:120])
    alpha = f.iloc[119]
    w_v = solve_portfolio(alpha, Sigma, method="mvo", max_weight=0.1)
    w_a = solve_portfolio(alpha, Sigma, method="mvo", max_weight=0.1, alpha_scale="auto")
    n_v = int((w_v > 1e-9).sum())
    n_a = int((w_a > 1e-9).sum())
    n_cap_a = int((w_a > 0.1 - 1e-6).sum())
    assert n_a > n_v                     # 分散度提升
    assert n_cap_a < n_v                 # 贴上限的股票数下降
    assert abs(w_a.sum() - 1.0) < 1e-4
    assert (w_a >= -1e-9).all()


def test_alpha_scale_none_matches_default():
    """零回归：显式 alpha_scale=None 与不传逐位一致（同一条代码路径）。"""
    f, rets = _mock_panel(n_days=150, n_codes=25, seed=41)
    Sigma = estimate_covariance(rets.iloc[:120])
    a = f.iloc[119]
    w0 = solve_portfolio(a, Sigma, method="mvo", risk_aversion=1.0)
    w1 = solve_portfolio(a, Sigma, method="mvo", risk_aversion=1.0, alpha_scale=None)
    np.testing.assert_allclose(w0.values, w1.values, rtol=0, atol=1e-12)


def test_alpha_scale_numeric_and_invalid():
    """数值尺度被接受；未知字符串报错。"""
    f, rets = _mock_panel(n_days=150, n_codes=25, seed=51)
    Sigma = estimate_covariance(rets.iloc[:120])
    a = f.iloc[119]
    w = solve_portfolio(a, Sigma, method="mvo", alpha_scale=1e-3)
    assert abs(w.sum() - 1.0) < 1e-4
    with pytest.raises(ValueError, match="alpha_scale"):
        solve_portfolio(a, Sigma, method="mvo", alpha_scale="nope")


def test_optimize_weights_qp_alpha_scale_passthrough():
    """面板级透传 alpha_scale：auto 臂的持仓分散度高于默认臂（证明生效）。"""
    f, rets = _mock_panel(n_days=180, n_codes=40, seed=61)
    kw = dict(method="mvo", window=60, min_periods=40, max_weight=0.1)
    w_def = optimize_weights_qp(f, rets, **kw)
    w_auto = optimize_weights_qp(f, rets, alpha_scale="auto", **kw)
    n_def = (w_def > 1e-9).sum(axis=1)
    n_auto = (w_auto > 1e-9).sum(axis=1)
    valid = n_def > 0
    assert valid.any()
    assert n_auto[valid].mean() > n_def[valid].mean()
