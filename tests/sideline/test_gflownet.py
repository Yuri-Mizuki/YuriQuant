"""Consolidated test suite."""
from __future__ import annotations


# ===========================================================================
# GFlowNet Phase 0 (from test_gflownet_phase0.py)
# ===========================================================================
"""GFlowNet Phase 0 最小闭环测试。

覆盖：canonical 简化（交换律/neg 折叠）、MDP 终止性、canonical 兼容 formula.py、
TB 训练 loss 下降、采样多样性。
"""

import numpy as np
import pandas as pd
import pytest
import torch

from sideline.gflownet.env import FactorMDP
from sideline.gflownet.expr import canonical_formula
from sideline.gflownet.net import TBPolicy
from sideline.gflownet.reward import RewardCache, make_reward_fn
from sideline.gflownet.tb import sample_formulas, train_tb

OPS = ["abs", "sign", "log", "sqrt", "add", "sub", "mul", "div",
       "ts_mean", "ts_rank", "ts_delta", "cs_rank", "cs_zscore", "ts_corr"]
WINS = (5, 10, 20)
FEATS = ["close", "volume"]


@pytest.fixture
def mini_panel():
    rng = np.random.default_rng(0)
    n_days, n_codes = 150, 20
    idx = pd.date_range("2023-01-01", periods=n_days, freq="B")
    codes = [f"{600000 + i:06d}.SH" for i in range(n_codes)]
    phi = 0.3
    rets = np.zeros((n_days, n_codes))
    for t in range(1, n_days):
        rets[t] = phi * rets[t - 1] + rng.normal(0, 0.02, n_codes)
    close = pd.DataFrame(np.exp(np.cumsum(rets, axis=0)), idx, codes)
    volume = pd.DataFrame(rng.lognormal(12, 0.5, (n_days, n_codes)), idx, codes)
    return {"close": close, "volume": volume}, close.pct_change().shift(-1)


def test_commutative_canonical_same():
    """add(close, volume) 与 add(volume, close) canonical 相同（交换律排序）。"""
    mdp = FactorMDP(["add", "mul"], WINS, FEATS)
    def mk(order):
        b = mdp.reset()
        mdp.step(b, mdp._op0)                 # add
        mdp.step(b, mdp._feat0 + FEATS.index(order[0]))
        mdp.step(b, mdp._feat0 + FEATS.index(order[1]))
        return canonical_formula(b)
    assert mk(("close", "volume")) == mk(("volume", "close"))


def test_neg_fold_canonical():
    """reverse(reverse(close)) -> close（双重 neg 折叠）。"""
    mdp = FactorMDP(["reverse", "ts_mean"], WINS, FEATS)
    b = mdp.reset()
    mdp.step(b, mdp._op0)                     # reverse
    mdp.step(b, mdp._op0)                     # reverse 内层
    mdp.step(b, mdp._feat0 + FEATS.index("close"))
    assert canonical_formula(b) == "close"


def test_canonical_parseable(mini_panel):
    """随机轨迹的 canonical 都能被 formula.py 解析求值。"""
    from factor.formula import formula_builder
    panel, rets = mini_panel
    mdp = FactorMDP(OPS, WINS, FEATS)
    rng = np.random.default_rng(1)
    cache = RewardCache()
    reward_fn = make_reward_fn(panel, rets, FEATS, cache=cache)
    # 随机均匀策略采样（每个合法动作等概率，走精确掩码）
    for _ in range(30):
        b = mdp.reset()
        while not b.is_done():
            legal = np.flatnonzero(mdp.legal_mask(b))
            a = int(rng.choice(legal))
            mdp.step(b, a)
        f = canonical_formula(b)
        fp = formula_builder(f, features=FEATS)(panel)
        assert fp is not None and fp.shape == panel["close"].shape
        r = reward_fn(b)
        assert r > 0


# ---------------------------------------------------------------------------
# MDP 终止性
# ---------------------------------------------------------------------------
def test_env_terminates_within_max_len():
    """任意合法动作序列必在 max_len 内终止且根非空。"""
    mdp = FactorMDP(OPS, WINS, FEATS, max_depth=3, max_nodes=9)
    rng = np.random.default_rng(2)
    for _ in range(50):
        b = mdp.reset()
        steps = 0
        while not b.is_done() and steps < mdp.max_len:
            legal = np.flatnonzero(mdp.legal_mask(b))
            mdp.step(b, int(rng.choice(legal)))
            steps += 1
        assert b.is_done(), "轨迹未在 max_len 内终止"
        assert b.root is not None
        assert b.node_count <= b.max_nodes


# ---------------------------------------------------------------------------
# TB 训练
# ---------------------------------------------------------------------------
def test_tb_loss_decreases(mini_panel):
    """TB loss 训练后显著下降（短训练；纯 |IC| 口径，隔离奖励塑形）。"""
    panel, rets = mini_panel
    mdp = FactorMDP(OPS, WINS, FEATS)
    reward_fn = make_reward_fn(panel, rets, FEATS, cache=RewardCache(),
                               long_ir_lambda=0.0, barra_mu=0.0)
    torch.manual_seed(0)
    net = TBPolicy(mdp.n_actions)
    losses = train_tb(mdp, reward_fn, net, n_iters=120, batch_size=4,
                      log_every=0)
    assert losses[-1] < losses[0] * 0.7, f"loss 未下降: {losses[0]:.3f} -> {losses[-1]:.3f}"


def test_sampling_diverse(mini_panel):
    """短训练后采样因子多样（去重率高、batch 内相关性宽松阈值）。"""
    from sideline.gflownet.tb import evaluate_samples
    panel, rets = mini_panel
    mdp = FactorMDP(OPS, WINS, FEATS)
    reward_fn = make_reward_fn(panel, rets, FEATS, cache=RewardCache(),
                               long_ir_lambda=0.0, barra_mu=0.0)
    torch.manual_seed(1)
    net = TBPolicy(mdp.n_actions)
    train_tb(mdp, reward_fn, net, n_iters=100, batch_size=4, log_every=0)
    samples = sample_formulas(net, mdp, reward_fn, 30, seed=3)
    ev = evaluate_samples(mdp, reward_fn, samples, FEATS, panel, n_corr=30)
    assert ev["batch_corr_median_abs"] < 0.5
    assert ev["ic_nonzero_ratio"] > 0.3


# ===========================================================================
# GFlowNet Phase 1 (from test_gflownet_phase1.py)
# ===========================================================================
"""GFlowNet Phase 1（对齐研报）测试。

覆盖：51 算子全覆盖回归保护、市值中性化向量化与含截距 lstsq 等价、低相关筛选。
"""

import numpy as np
import pandas as pd
import pytest

from sideline.gflownet.env import FactorMDP
from sideline.gflownet.reward import neutralize_market_cap
from sideline.gflownet.selection import select_low_corr

# 研报图表6 的 51 算子全集
REPORT_OPS = [
    "abs", "neg", "sign", "log", "inv", "sqrt", "signed_power2", "signed_power3",
    "ts_mean", "ts_std", "ts_max", "ts_min", "ts_rank", "ts_skew", "ts_kurt",
    "ts_median", "ts_delay", "ts_delta", "ts_pct_change", "ts_sum", "ts_argmax",
    "ts_argmin", "ts_decay_linear", "ts_var", "ts_mad", "ts_count", "ts_ema",
    "ts_wma", "ts_slope", "ts_rsquare", "ts_residual", "ts_quantile",
    "add", "sub", "mul", "div", "max2", "min2", "greater", "less",
    "ts_corr", "ts_cov", "ts_beta", "ts_orth",
    "cs_rank", "cs_zscore", "cs_demean", "cs_scale", "cs_normalize",
    "cs_winsorize", "cs_truncate",
]


@pytest.fixture
def small_panel():
    rng = np.random.default_rng(0)
    idx = pd.date_range("2023-01-01", periods=80, freq="B")
    codes = [f"{600000 + i:06d}.SH" for i in range(12)]
    close = pd.DataFrame(rng.normal(0, 1, (80, 12)), idx, codes)
    mc = pd.DataFrame(rng.lognormal(16, 1.2, (80, 12)), idx, codes)
    return {"close": close}, close, mc


def test_report_51_ops_covered():
    """研报 51 算子全集可被 FactorMDP 实例化（别名映射后无 KeyError）。"""
    mdp = FactorMDP(REPORT_OPS, (5, 10, 20), ["close", "volume"])
    assert mdp.n_op == 51


def test_neutralize_market_cap_equals_lstsq(small_panel):
    """向量化市值中性化 == 逐日含截距 lstsq 残差（浮点精度）。"""
    _, f, mc = small_panel
    b = neutralize_market_cap(f, mc)
    out = pd.DataFrame(np.nan, index=f.index, columns=f.columns)
    for d in f.index:
        y = f.loc[d].to_numpy(dtype=float)
        x = np.log(mc.loc[d].to_numpy(dtype=float))
        m = np.isfinite(y) & np.isfinite(x)
        X = np.column_stack([np.ones(m.sum()), x[m]])
        beta, *_ = np.linalg.lstsq(X, y[m], rcond=None)
        out.loc[d, f.columns[m]] = y[m] - X @ beta
    both = b.notna() & out.notna()
    assert both.sum().sum() > 0
    assert float((b[both] - out[both]).abs().max().max()) < 1e-10


def test_neutralize_market_cap_nan_safe(small_panel):
    """因子带 NaN 时中性化不崩且有效样本正确。"""
    _, f, mc = small_panel
    f2 = f.where(np.random.default_rng(1).random(f.shape) > 0.1)
    b = neutralize_market_cap(f2, mc)
    assert int(b.notna().sum().sum()) == int(f2.notna().sum().sum())


def test_select_low_corr_filters(small_panel):
    """低相关筛选：强相关公式被剔除，弱相关保留。"""
    panel, close, mc = small_panel
    feat = {"close": close, "close2": close * 2}  # 两特征完全共线
    samples = [("close", 0.2), ("close2", 0.19), ("close", 0.18)]  # 后两个与第一个相关=1
    selected = select_low_corr(samples, feat, ["close", "close2"], threshold=0.4)
    # close2 与 close 相关 1 应被剔除；重复 close 也应被剔除
    assert len(selected) == 1
    assert selected[0][0] == "close"


# ===========================================================================
# GFlowNet Reward Shaping (from test_gflownet_reward_shaping.py)
# ===========================================================================
"""奖励塑形（研报之二十四）+ RRE 秩稳定性筛选测试。

覆盖：
- factor_long_stats / long_excess_ir：多头超额 IR 的构造与方向性
- build_barra_styles / max_style_corr：风格价差代理与时序相关
- composed_factor_reward：shaping 关闭时退回纯 |IC|；开启时单调正确
- rank_stability：稳定因子 ≈1、噪声因子 ≈0
- make_reward_fn：λ/μ 开关等价性与惩罚生效
- select_low_corr(min_autocorr)：RRE 门槛剔除高换手因子
"""

import numpy as np
import pandas as pd
import pytest

from sideline.gflownet.reward import (
    LONG_IR_LAMBDA,
    build_barra_styles,
    composed_factor_reward,
    factor_long_stats,
    long_excess_ir,
    make_reward_fn,
    max_style_corr,
    rank_stability,
)
from sideline.gflownet.selection import select_low_corr

N_DAYS, N_CODES = 260, 30


def _make_panel(seed: int = 7, momentum_strength: float = 0.6):
    """构造带截面动量结构的面板（ momentum 因子有持续正 IC 与正多头 IR）。"""
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2023-01-01", periods=N_DAYS, freq="B")
    codes = [f"{600000 + i:06d}.SH" for i in range(N_CODES)]
    # 截面稳定的"质量"排序 + 时序缓慢漂移 → 动量风格主导收益横截面
    quality = rng.normal(0, 1, (1, N_CODES))
    rets = np.zeros((N_DAYS, N_CODES))
    for t in range(1, N_DAYS):
        common = rng.normal(0, 0.01)
        rets[t] = (momentum_strength * 0.001 * quality[0]
                   + common
                   + rng.normal(0, 0.01, N_CODES))
    close = pd.DataFrame(np.exp(np.cumsum(rets, axis=0)), idx, codes)
    volume = pd.DataFrame(rng.lognormal(12, 0.5, (N_DAYS, N_CODES)), idx, codes)
    return {"close": close, "volume": volume}, close.pct_change().shift(-1)


@pytest.fixture(scope="module")
def panel():
    return _make_panel()


def test_factor_long_stats_direction(panel):
    """动量排序因子的多头超额均值应为正、IR > 0。"""
    p, rets = panel
    fp = p["close"].pct_change(20)             # 动量因子（有真实信号）
    le, spread = factor_long_stats(fp, rets)
    assert long_excess_ir(le) > 0
    # 多头-空头价差方差大于多头-市场
    assert spread.var() > le.var()


def test_composed_reward_pure_ic_when_shaping_off(panel):
    """λ=0 且 μ=0 时退回纯 |IC| 口径（与旧版一致）。"""
    p, rets = panel
    fp = p["close"].pct_change(20)
    r_off = composed_factor_reward(fp.copy(), rets, long_ir_lambda=0.0,
                                   barra_mu=0.0)
    from sideline.gflownet.reward import rank_ic_series
    expect = float(rank_ic_series(fp, rets).abs().mean())
    assert r_off == pytest.approx(expect)


def test_composed_reward_ir_bonus_positive(panel):
    """有效多头 IR 的因子，λ>0 奖励应高于 λ=0。"""
    p, rets = panel
    fp = p["close"].pct_change(20)
    r0 = composed_factor_reward(fp.copy(), rets, long_ir_lambda=0.0,
                                barra_mu=0.0)
    r1 = composed_factor_reward(fp.copy(), rets, long_ir_lambda=LONG_IR_LAMBDA,
                                barra_mu=0.0)
    assert r1 > r0


def test_composed_reward_barra_penalty(panel):
    """与动量风格完全同向的因子受 Barra 惩罚（μ>0 奖励更低）。"""
    p, rets = panel
    fp = p["close"].pct_change(20)             # 本身就是动量代理
    styles = build_barra_styles(p, rets)
    assert "momentum20" in styles
    sc = max_style_corr(factor_long_stats(fp, rets)[1], styles)
    assert sc > 0.8                            # 自我相关，理应接近 1
    r0 = composed_factor_reward(fp.copy(), rets, barra_mu=0.0)
    r1 = composed_factor_reward(fp.copy(), rets, barra_mu=0.5, styles=styles)
    assert r1 < r0


def test_rank_stability_extremes():
    """缓慢单调因子 autocorr≈1；每日独立重排的噪声因子 autocorr≈0。"""
    idx = pd.date_range("2023-01-01", periods=120, freq="B")
    codes = [f"{i:06d}.SH" for i in range(40)]
    slow = pd.DataFrame([np.arange(40) for _ in idx], idx, codes)   # 排名恒定
    assert rank_stability(slow) > 0.99
    rng = np.random.default_rng(3)
    noise = pd.DataFrame(rng.normal(size=(120, 40)), idx, codes)
    assert rank_stability(noise) < 0.15


def test_make_reward_fn_switch_equivalence(panel):
    """make_reward_fn 在 shaping 关闭时与纯 |IC| 一致；开启后不低于 base。"""
    p, rets = panel
    feats = ["open", "high", "low", "close", "volume"]
    # 用 evaluator 注入固定面板（ts_mean(close,10)），绕开 MDP 构造
    fp = p["close"].rolling(10).mean()
    from sideline.gflownet.reward import rank_ic_series
    ic_abs = float(rank_ic_series(fp, rets).abs().mean())
    r_pure_v = make_reward_fn(p, rets, feats, long_ir_lambda=0.0, barra_mu=0.0,
                              evaluator=lambda f: fp)(None)
    r_shaped_v = make_reward_fn(p, rets, feats, long_ir_lambda=0.5, barra_mu=0.0,
                                evaluator=lambda f: fp)(None)
    assert r_pure_v == pytest.approx(max(ic_abs, 1e-4))
    assert r_shaped_v >= r_pure_v * 0.999     # 该因子 IR>0，shaping 只增不减


def test_select_low_corr_rre_gate():
    """min_autocorr>0 应剔除每日大换血的噪声因子，保留稳定信号因子。"""
    _, rets = _make_panel()
    idx = rets.index
    codes = rets.columns
    rng = np.random.default_rng(11)
    noise = {"f_noisy": pd.DataFrame(rng.normal(size=(len(idx), len(codes))), idx, codes)}
    stable = {"f_stable": rets.cumsum() * 0 +                # 恒定排序（稳定）
              np.tile(np.arange(len(codes)), (len(idx), 1))}
    def ev(formula):
        return (noise if "noisy" in formula else stable)[formula]
    samples = [("f_noisy", 0.9), ("f_stable", 0.8)]           # R 降序
    out0 = select_low_corr(samples, {}, [], threshold=0.4,
                           evaluator=ev, min_autocorr=0.0)
    assert [f for f, _ in out0] == ["f_noisy", "f_stable"]    # 默认不过滤
    out1 = select_low_corr(samples, {}, [], threshold=0.4,
                           evaluator=ev, min_autocorr=0.5)
    assert [f for f, _ in out1] == ["f_stable"]               # 噪声因子被 RRE 剔除


# ===========================================================================
# GFlowNet RGCN Encoder (from test_gflownet_gnn.py)
# ===========================================================================
"""RGCN 状态编码器（AlphaSAGE 探针）单元测试。

覆盖：图构造（节点/边/head 标记）、结构不变性（交换律等价式表示相同，而 GRU
表示不同）、掩码正确性、梯度可回传、与 GRU 编码器输出同宽、GRU 参数集未变。
"""

import numpy as np
import pytest
import torch

from sideline.gflownet.env import FactorMDP
from sideline.gflownet.gnn import N_REL, RGCNEncoder, build_state_graph
from sideline.gflownet.net import TBPolicy, policy_logits

GNN_OPS = ["add", "ts_mean", "sign"]
GNN_WINS = (5, 10)
GNN_FEATS = ["close", "volume"]


@pytest.fixture
def mdp():
    return FactorMDP(GNN_OPS, GNN_WINS, GNN_FEATS, max_depth=3, max_nodes=9)


def _add(b):
    return 0                      # GNN_OPS[0] = add


# ---------------------------------------------------------------------------
# 图构造
# ---------------------------------------------------------------------------
def test_empty_state_graph(mdp):
    """初始空状态：只有一个 arg_slot 占位节点、无任何边、且它就是 head。"""
    b = mdp.reset()
    g = build_state_graph(b, mdp)
    assert g.n_nodes == 1
    assert int(g.node_type[0]) == 2                     # arg_slot
    assert float(g.node_scal[0][0]) == 1.0              # is_head
    assert g.edge_index.shape == (2, 0)
    assert g.edge_type.numel() == 0


def test_graph_after_one_op(mdp):
    """选 add 后：op 节点 + 2 个 arg 槽位。add 是交换律算子 ⇒ 参数共用 arg_comm
    关系（rel=2），反向 rel=6，共 4 条边。"""
    b = mdp.reset()
    mdp.step(b, _add(b))
    g = build_state_graph(b, mdp)
    assert g.n_nodes == 3                               # add + 2 slots
    assert int(g.node_type[0]) == 0                     # op
    assert sorted(int(t) for t in g.node_type[1:]) == [2, 2]
    assert g.edge_index.shape == (2, 4)
    assert set(int(t) for t in g.edge_type) == {2, 6}   # arg_comm 正/反向


def test_head_marker_unique(mdp):
    """任意合法轨迹状态下，is_head 恰好标记一个节点。"""
    rng = np.random.default_rng(0)
    for _ in range(40):
        b = mdp.reset()
        while not b.is_done():
            g = build_state_graph(b, mdp)
            n_head = int((g.node_scal[:, 0] > 0.5).sum())
            assert n_head == 1, f"head 标记数={n_head}"
            legal = np.flatnonzero(mdp.legal_mask(b))
            assert mdp.step(b, int(rng.choice(legal)))


def test_window_slot_is_head_when_pending(mdp):
    """ts_mean 选完后窗口槽位是 head，窗口填好后 head 换成参数槽位。"""
    b = mdp.reset()
    mdp.step(b, 1)                                      # GNN_OPS[1] = ts_mean
    g = build_state_graph(b, mdp)
    head_idx = int(g.node_scal[:, 0].argmax())
    assert int(g.node_type[head_idx]) == 3               # win_slot
    mdp.step(b, mdp._win0)                              # 选窗口 5
    g2 = build_state_graph(b, mdp)
    head_idx2 = int(g2.node_scal[:, 0].argmax())
    assert int(g2.node_type[head_idx2]) == 2             # arg_slot
    assert not bool((g2.node_type == 3).any())           # win 槽位已出队


# ---------------------------------------------------------------------------
# 结构不变性（探针的核心假设）
# ---------------------------------------------------------------------------
def _build_expr(mdp, order):
    b = mdp.reset()
    mdp.step(b, 0)                                       # add
    for name in order:
        mdp.step(b, mdp._feat0 + GNN_FEATS.index(name))
    return b


def test_rgcn_invariant_to_commutative_order(mdp):
    """add(close,volume) 与 add(volume,close) 的图表示逐位相同。"""
    torch.manual_seed(0)
    enc = RGCNEncoder(mdp.n_actions, d=16)
    r1 = enc.state_repr(_build_expr(mdp, ("close", "volume")), mdp)
    r2 = enc.state_repr(_build_expr(mdp, ("volume", "close")), mdp)
    assert r1.shape == r2.shape
    assert torch.allclose(r1, r2, atol=1e-6), "RGCN 表示未对交换律变体保持不变"


def test_gru_not_invariant_to_commutative_order(mdp):
    """同一对等价式，GRU 编码器给出**不同**表示（对照组：说明探针有区分力）。"""
    torch.manual_seed(0)
    net = TBPolicy(mdp.n_actions, d=16, encoder="gru")
    pad = net.vocab_size - 1
    outs = []
    for order in (("close", "volume"), ("volume", "close")):
        b = _build_expr(mdp, order)
        ids, hand, _ = mdp.encode_state(b, pad_id=pad)
        with torch.no_grad():
            outs.append(net.enc.forward_enc(ids, hand))
    assert not torch.allclose(outs[0], outs[1], atol=1e-4), \
        "GRU 表示意外地对交换顺序不变"


# ---------------------------------------------------------------------------
# 与策略头的接口
# ---------------------------------------------------------------------------
def test_encoder_output_width_matches_gru(mdp):
    """两编码器输出同宽 ⇒ 可共用同一 actor 头（单变量对照的前提）。"""
    gru = TBPolicy(mdp.n_actions, d=16, encoder="gru")
    rgcn = TBPolicy(mdp.n_actions, d=16, encoder="rgcn")
    b = _build_expr(mdp, ("close", "volume"))
    ids, hand, _ = mdp.encode_state(b, pad_id=gru.vocab_size - 1)
    with torch.no_grad():
        x_gru = gru.enc.forward_enc(ids, hand)
        x_rgcn = rgcn.enc.state_repr(b, mdp)
    # GRU 带 batch 维、RGCN 返回 1-D，但**最后一维必须相同**（actor 头共享的前提）
    assert x_gru.shape[-1] == x_rgcn.shape[-1] == 16 + 3


def test_rgcn_masked_logits(mdp):
    """非法动作 logits = -inf，合法动作有限值；形状 = n_actions。"""
    net = TBPolicy(mdp.n_actions, d=16, encoder="rgcn")
    b = mdp.reset()
    logits = policy_logits(net, b, mdp)
    assert logits.shape == (mdp.n_actions,)
    mask = mdp.legal_mask(b)
    assert torch.isinf(logits[~torch.from_numpy(mask)]).all()
    assert torch.isfinite(logits[torch.from_numpy(mask)]).all()


def test_rgcn_gradient_flows(mdp):
    """图路径可反传：共享主干全程有梯度，且**图上实际存在**的每条关系都有梯度。"""
    net = TBPolicy(mdp.n_actions, d=16, encoder="rgcn")
    b = mdp.reset()
    mdp.step(b, 0)                                      # add
    mdp.step(b, 1)                                      # ts_mean（窗口待填）
    g = build_state_graph(b, mdp)
    rels = sorted(set(int(t) for t in g.edge_type))
    assert rels, "测试状态不应无关系边"

    logits = policy_logits(net, b, mdp)
    torch.logsumexp(logits, dim=0).backward()

    shared = ["enc.type_emb.weight", "enc.val_emb.weight", "enc.scal_proj.weight",
              "enc.inp.weight", "actor.0.weight"]
    for name in shared:
        p = dict(net.named_parameters())[name]
        assert p.grad is not None, f"共享参数 {name} 无梯度"
    for li in range(len(net.enc.rel_w)):
        for r in rels:
            w = net.enc.rel_w[li][r].weight
            assert w.grad is not None, f"rel_w.{li}.{r}.weight 无梯度（关系在图上存在）"


def test_gru_parameter_set_unchanged():
    """GRU 臂的参数字典键集合与改动前一致（防止「只换编码器」被悄悄破坏）。"""
    net = TBPolicy(10, encoder="gru")
    assert set(net.state_dict().keys()) == {
        "enc.emb.weight",
        "enc.gru.weight_ih_l0", "enc.gru.weight_hh_l0",
        "enc.gru.bias_ih_l0", "enc.gru.bias_hh_l0",
        "actor.0.weight", "actor.0.bias",
        "actor.2.weight", "actor.2.bias",
        "logZ",
    }


def test_invalid_encoder_raises():
    with pytest.raises(ValueError, match="encoder"):
        TBPolicy(10, encoder="transformer")


def test_relation_count():
    """关系数常量与文档一致（4 类边 × 双向）。"""
    assert N_REL == 8
