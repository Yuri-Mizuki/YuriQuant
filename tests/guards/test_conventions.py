"""口径约定守卫：评估口径、IC 唯一实现、成本真源、执行价模式。

2026-12-05 合并：一条守卫对应一类破坏，不再按测试域散放（原 4 个文件）。
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from backtest.costs import TransactionCosts
from backtest.engine import VectorBacktest, build_execution_split
from config import Config
from stats.ic import calc_ic_series
from strategy.cross_section import TopFracLongOnly


def test_registry_schema_and_invariants():
    from evaluation.caliber import SIGNALS, WINDOWS, load_registry

    reg = load_registry()
    bl = reg.get("baselines") or []
    assert bl, "定版登记表不得为空"

    ids = [b["id"] for b in bl]
    assert len(ids) == len(set(ids)), "baseline id 必须唯一"
    for b in bl:
        assert b["status"] in {"production", "working", "superseded"}, b["id"]
        assert b["window"] in WINDOWS, b["id"]
        assert b["signal_key"] in SIGNALS, b["id"]
        assert isinstance(b["reproducible_local"], bool), b["id"]
        if not b["reproducible_local"]:
            assert b.get("regen_cmd"), f"{b['id']} 非本机可复现则必须给 regen_cmd"

    prod = [b for b in bl if b["status"] == "production"]

    # 不变量（2026-11-10 精确化，2026-11-12 再收紧）：
    # `yqcore` 立档后，一个策略族可以有多条并列 production 的**档位**（按资金规模
    # 分档，互不取代，见 baselines.yaml 规则 10）；2026-11-12 起进一步规定
    # **定版策略只放 yqcore 族**（规则 12，v2-dingban 已并入 breadth）。所以两层约束：
    #   ① 无 family 的 production 条目 **至多一条**（0 = 已全部迁进族；1 = 迁移未完成）；
    #   ② 所有 production 必须落在某个有 default 的族里。
    plain = [b for b in prod if not b.get("family")]
    assert len(plain) <= 1, (
        "无 family 的 production 定版至多一条（v1→v2 这种线性更替）；"
        f"多于一条说明又出现了「同策略另立版本号」，实际 {[b['id'] for b in plain]}")

    from collections import defaultdict
    fams = defaultdict(list)
    for b in prod:
        if b.get("family"):
            fams[b["family"]].append(b)
    for fam, items in fams.items():
        assert len(items) >= 2, f"{fam} 只有一档，不该用 family（直接做普通条目即可）"
        tiers = [b.get("tier") for b in items]
        assert all(tiers), f"{fam} 的每条都必须给 tier"
        ids = [b.get("id") for b in items]
        assert len(set(ids)) == len(ids), f"{fam} 的 id 必须唯一"
        # 2026-11-13 方案/版本结构：一个 tier（= 方案）下允许多个 variant（版本）。
        # 同 tier 多条时 variant 必填且唯一，group 一致，且恰有一个 default_variant
        # —— `get_tier("<group>")` 与 `assert_group_invariants()` 都靠它定位。
        for t in sorted(set(tiers)):
            same = [b for b in items if b.get("tier") == t]
            if len(same) == 1:
                continue
            vers = [b.get("variant") for b in same]
            assert all(vers), (
                f"{fam}/{t} 有多条同 tier 但缺 variant：{[b['id'] for b in same]}")
            assert len(set(vers)) == len(vers), f"{fam}/{t} 的 variant 必须唯一：{vers}"
            assert len({b.get("group") for b in same}) == 1, (
                f"{fam}/{t} 的多条版本必须共用同一个 group 名")
            assert sum(1 for b in same if b.get("default_variant")) == 1, (
                f"{fam}/{t} 必须恰有一个 default_variant（按方案名取版本靠它）")
        assert sum(1 for b in items if b.get("default")) == 1, (
            f"{fam} 必须恰好一档 default: true（规则 3 的「基线取 production 那条」"
            "在同族多档时必须能唯一定位）")

    # 规则 12（2026-11-12）：定版策略只放一个族里，不得再出现第二个族或
    # 「族 + 散条目」并存的局面 —— 那正是 v2-dingban 与 yqcore-breadth 报两个数的成因。
    families = {b["family"] for b in prod if b.get("family")}
    assert len(families) <= 1, f"定版只能有一个族（规则 12），实际 {sorted(families)}"

def test_registry_family_entries_are_consistent():
    """有 family 的条目必须给 tier；无 family 的不该有 tier（防半迁移状态）。"""
    from evaluation.caliber import load_registry

    for b in load_registry().get("baselines") or []:
        if b.get("family"):
            assert b.get("tier"), f"{b['id']} 有 family 但缺 tier"
        else:
            assert not b.get("tier"), f"{b['id']} 无 family 却写了 tier"

def test_registry_conventions_match_code():
    from evaluation.caliber import DEFAULT_WINDOW, WINDOWS, load_registry

    conv = (load_registry().get("conventions") or {})
    assert conv.get("windows", {}).get("prod") == WINDOWS["prod"]
    assert DEFAULT_WINDOW == "prod"
    assert conv.get("sharpe") == "geometric"

def test_rebalance_dates_is_first_trading_day_of_month():
    from evaluation.caliber import rebalance_dates

    idx = pd.bdate_range("2020-01-01", periods=400)
    reb = rebalance_dates(idx)
    assert len(reb) > 0
    for t in reb:
        same_month = idx[idx.to_period("M") == t.to_period("M")]
        assert t == same_month[0]

def test_fingerprint_deterministic_and_sensitive():
    from evaluation.caliber import fingerprint_panel

    p = pd.DataFrame(np.arange(12.0).reshape(4, 3),
                     index=pd.bdate_range("2020-01-01", periods=4))
    assert fingerprint_panel(p) == fingerprint_panel(p.copy())
    p2 = p.copy()
    p2.iloc[0, 0] += 1.0
    assert fingerprint_panel(p2) != fingerprint_panel(p)

def test_sharpe_pair_geometric_le_arithmetic():
    from backtest.metrics import sharpe_ratio
    from evaluation.caliber import sharpe_pair

    rng = np.random.default_rng(0)
    dr = pd.Series(rng.normal(0.0008, 0.012, 800),
                   index=pd.bdate_range("2020-01-02", periods=800))
    out = sharpe_pair(dr)
    assert out["sharpe"] == pytest.approx(sharpe_ratio(dr))
    assert out["sharpe_arith"] == pytest.approx(dr.mean() / dr.std() * np.sqrt(252.0))
    assert out["sharpe_arith"] > out["sharpe"]        # 几何 ≤ 算术（波动拖累）

def test_sharpe_pair_degenerate_is_nan():
    from evaluation.caliber import sharpe_pair

    dr = pd.Series([0.0] * 40, index=pd.bdate_range("2021-01-04", periods=40))
    out = sharpe_pair(dr)
    assert np.isnan(out["sharpe"]) and np.isnan(out["sharpe_arith"])

def test_cost_profile_kinds():
    from backtest.costs import ImpactCostModel, TransactionCosts
    from evaluation.caliber import cost_profile

    imp = cost_profile("impact")
    assert isinstance(imp, TransactionCosts)
    assert isinstance(imp.impact, ImpactCostModel)
    assert imp.slippage_bp == 0.0                    # 冲击替代固定滑点
    flat = cost_profile("flat")
    assert flat.impact is None and flat.slippage_bp > 0
    with pytest.raises(KeyError):
        cost_profile("nope")

def _has_data() -> bool:
    try:
        from evaluation.caliber import BASE_DIR
    except Exception:
        return False
    return (BASE_DIR / "close_adj.parquet").exists()

@pytest.mark.skipif(not _has_data(), reason="无本地基础面板（reports/alla_rolling/_base）")
def test_load_context_warmup_extends_before_window():
    """``ret_hist``（Σ 暖机）必须**长于**回测窗口。

    2026-10-13 实测缺陷：探针把收益面板截断到回测窗口 ⇒ 窗口最早 4 个调仓日
    历史 < min_periods ⇒ ``rolling_covariance`` 返回 None ⇒ 组合静默空仓
    （压低 QP 约 2.7pp/年）。本测试锁死「暖机面板不截断」。
    """
    from evaluation.caliber import load_context

    # 双机数据分布：ens_h1h5 的信号面板不在本机时跳过（本测试读真实面板，
    # 其余 caliber 用例均走 mock；面板缺失 ≠ 代码缺陷）。2026-11-20 加守卫。
    panel = Path(__file__).resolve().parents[2] / "reports/alla_rolling_p2_online/pred/p2_defv__h1.parquet"
    if not panel.exists():
        pytest.skip(f"信号面板不在本机：{panel}")
    ctx = load_context(signal="p2_defv", window="prod", begin=20240101, end=20241231)
    assert ctx.ret_hist.index.min() < ctx.pred.index.min()
    assert len(ctx.ret_hist) > len(ctx.pred)
    # 窗口内 fwd 与 ret_hist 是**两个**面板：fwd 从窗口起点算、ret_hist 更早
    assert ctx.fwd.index.equals(ctx.pred.index)

def test_profiles_are_explicit_and_production_is_default():
    from evaluation.caliber import DEFAULT_PROFILE, PROFILES

    assert DEFAULT_PROFILE == "production"
    p = PROFILES["production"]
    assert (p.cost, p.execution, p.capital) == ("production", "open", 1.0e6)
    f = PROFILES["fair"]
    assert (f.cost, f.execution, f.capital) == ("impact", "close", 1.0e8)
    assert p.execution != f.execution and p.capital != f.capital

def test_cost_profile_production_matches_default_costs():
    """``cost_profile("production")`` 必须与生产真源 ``default_costs()`` 逐字同源。"""
    from backtest.costs import default_costs
    from evaluation.caliber import cost_profile

    a, b = cost_profile("production"), default_costs()
    assert a.slippage_bp == b.slippage_bp
    assert a.commission_rate == b.commission_rate
    assert a.stamp_duty == b.stamp_duty
    assert (a.impact is None) == (b.impact is None)

def test_next_day_rebalance_is_trading_day_after_month_first():
    from evaluation.caliber import next_day_rebalance

    idx = pd.bdate_range("2020-01-01", periods=200)
    rb = next_day_rebalance(idx)
    assert len(rb) > 0
    pos = {d: i for i, d in enumerate(idx)}
    for t in rb:
        assert t in pos
        prev = idx[pos[t] - 1]
        same_month = idx[idx.to_period("M") == prev.to_period("M")]
        assert prev == same_month[0]          # 前一天是当月首个交易日

@pytest.mark.parametrize("freq", ["D", "W", "2W", "M", "2M", "Q"])
def test_rebalance_dates_match_engine_for_all_freqs(freq):
    """``rebalance_dates(freq)`` 必须与引擎 ``_get_rebalance_days`` 逐位一致。

    2026-11-10 新增：频率参数化（周频实验）后，两套实现一旦漂移，回测会静默退化为
    「恒用最后一期权重」（2026-10-13 踩过），且**不会报错**。
    2026-11-13 加 2M / Q（solo 节奏研究）：下面那条集合断言防止「新增频率忘了加进
    本参数化列表」—— 漏掉的频率会静默逃过守卫。
    """
    from backtest.engine import VectorBacktest
    from evaluation.caliber import REBALANCE_FREQS, rebalance_dates

    assert set(REBALANCE_FREQS) == {"D", "W", "2W", "M", "2M", "Q"}, \
        "REBALANCE_FREQS 变了 ⇒ 须同步本测试的参数化列表"
    idx = pd.bdate_range("2019-01-02", "2026-09-07")
    bt = VectorBacktest.__new__(VectorBacktest)      # 只借用纯函数，不构造完整对象
    bt.rebalance_freq = freq
    assert set(rebalance_dates(idx, freq=freq)) == bt._get_rebalance_days(idx)

def test_rebalance_dates_phase_takes_nth_trading_day():
    """``phase=p`` = 周期内第 p 个交易日，且每周/每月恰好一只（节假日回退末日）。"""
    from evaluation.caliber import rebalance_dates

    # 含春节缺口：2024-02-05..02-09 整周只有 02-05、02-06、02-07、02-08 四个交易日
    idx = pd.DatetimeIndex(pd.to_datetime(
        ["2024-02-01", "2024-02-02", "2024-02-05", "2024-02-06",
         "2024-02-07", "2024-02-08", "2024-02-19", "2024-02-20"]))
    got = rebalance_dates(idx, freq="W", phase=1)
    assert list(got) == [pd.Timestamp("2024-02-02"), pd.Timestamp("2024-02-06"),
                         pd.Timestamp("2024-02-20")]
    # 该周只有 1 个交易日时，phase 应回退到那唯一一天而不是丢整周
    only = pd.DatetimeIndex(pd.to_datetime(["2024-02-09", "2024-02-19", "2024-02-20"]))
    assert list(rebalance_dates(only, freq="W", phase=2))[0] == pd.Timestamp("2024-02-09")

def test_rebalance_dates_rejects_unknown_freq():
    from evaluation.caliber import rebalance_dates

    with pytest.raises(KeyError):
        rebalance_dates(pd.bdate_range("2020-01-01", periods=10), freq="X")


def test_rebalance_2w_is_invariant_to_start_date():
    """2W 调仓日锚定固定历元周号：不同起始日的日历在重叠区间必须 100% 同日。"""
    from backtest.calendar import rebalance_days

    base = pd.bdate_range("2015-01-05", "2026-11-30")
    cut = pd.Timestamp("2019-01-07")  # 完整周一，避免跨周中间截断
    r15 = set(d for d in rebalance_days(base, freq="2W") if d >= cut)
    r18 = set(d for d in rebalance_days(base[base >= "2018-01-01"], freq="2W") if d >= cut)
    r19 = set(rebalance_days(base[base >= cut], freq="2W"))
    assert r15 == r19 and r18 == r19


def test_topping_overlay_plan_matches_live_on_single_week_pulse(monkeypatch):
    """周频 topping-guard 单周过热脉冲：离线 overlay_plan 必须在生效周前一周末发信号，
    使 T+1 开盘恰落在生效周首日（与实盘 live_weight 逐日一致，绝不晚一周跳过脉冲）。
    """
    from research import topping_overlay as to

    idx = pd.bdate_range("2026-01-05", "2026-02-27")
    periods = pd.period_range("2026-01-05", "2026-02-27", freq="W-FRI")
    # 第 3 周（2026-01-19..23）为单周降仓脉冲 0.6，第 4 周（2026-01-26..30）恢复 1.0
    w = pd.Series(1.0, index=periods)
    pulse_w = pd.Timestamp("2026-01-19").to_period("W-FRI")
    w.loc[pulse_w] = 0.6

    monkeypatch.setattr(to, "overlay_spec", lambda oid="topping-guard": {"freq": "W"})
    monkeypatch.setattr(to, "weekly_weights", lambda oid="topping-guard": w)

    sig_days, _ = to.overlay_plan(idx, freq="M", overlay_id="topping-guard", execution="open")
    pos = {d: i for i, d in enumerate(idx)}
    exec_days = {idx[pos[t] + 1] for t in sig_days if pos[t] + 1 < len(idx)}

    # 降仓生效周首日 2026-01-19（信号日 2026-01-16）与恢复周首日 2026-01-26（信号日 2026-01-23）必须全命中
    assert pd.Timestamp("2026-01-16") in sig_days
    assert pd.Timestamp("2026-01-23") in sig_days
    assert pd.Timestamp("2026-01-19") in exec_days
    assert pd.Timestamp("2026-01-26") in exec_days

def test_execution_open_without_fill_raises():
    """未加载成交价面板却要求 T+1 执行 → 必须明确报错（而非静默用 close）。"""
    from evaluation.caliber import (
        CaliberContext,
        cost_profile,
        evaluate_strategy,
    )

    ctx = CaliberContext(window="prod", signal="x", begin="20200101",
                         pred=pd.DataFrame(), close=pd.DataFrame(),
                         fwd=pd.DataFrame(), mask=pd.DataFrame(),
                         mask_same_day=pd.DataFrame(),
                         amt=pd.DataFrame(), vol60=pd.DataFrame(),
                         ret_hist=pd.DataFrame(), fingerprint="t",
                         execution="open", fill=None)

    class _Noop:
        def target_weights(self, *a, **k):
            return pd.Series(dtype=float)

    with pytest.raises(ValueError, match="ctx.fill"):
        evaluate_strategy(_Noop(), ctx, cost_profile("production"), 1e6)

def test_composite_signals_are_declared_without_path():
    """复合信号靠 components 现场构造，**不能**同时写 path（两个真相源会分叉）。"""
    from evaluation.caliber import SIGNALS

    comps = {k: v for k, v in SIGNALS.items() if v.get("components")}
    for name, spec in comps.items():
        assert "path" not in spec, f"{name} 是复合信号，不该有 path"
        assert spec["components"], name
        for sub, w in spec["components"].items():
            assert sub in SIGNALS, f"{name} 的分量 {sub} 未登记"
            assert SIGNALS[sub].get("path"), f"{name} 的分量 {sub} 必须有落盘面板"
            assert float(w) > 0, f"{name} 的分量 {sub} 权重须为正"
        assert spec.get("reproducible") is True, name

def test_weighted_rank_average_matches_experiment():
    """向量化加权实现必须与实验侧逐日实现**逐位一致**（重复面板 = 整数权重）。"""
    from evaluation.caliber import weighted_rank_average
    from research.alla_common import rank_average

    rng = np.random.default_rng(7)
    idx = pd.bdate_range("2020-01-01", periods=6)
    cols = [f"s{i:03d}" for i in range(40)]
    panels = [pd.DataFrame(rng.normal(size=(6, 40)), index=idx, columns=cols)
              for _ in range(3)]
    panels[1].iloc[2, 5] = np.nan            # 交集语义：一格缺 ⇒ 该格不进结果

    fast = weighted_rank_average(panels, [2.0, 1.0, 1.0])
    slow = rank_average([panels[0], panels[0], panels[1], panels[2]])
    pd.testing.assert_frame_equal(fast.astype("float64"), slow.astype("float64"),
                                  check_names=False, rtol=1e-9, atol=1e-9)

def test_weighted_rank_average_weights_and_nan():
    from evaluation.caliber import weighted_rank_average

    idx = pd.bdate_range("2020-01-01", periods=2)
    a = pd.DataFrame([[1.0, 2.0, 3.0], [3.0, 1.0, 2.0]], index=idx,
                     columns=list("abc"))
    b = pd.DataFrame(a.values[:, ::-1], index=idx, columns=list("abc"))

    eq = weighted_rank_average([a, b])
    # b 是 a 的逐行反序 ⇒ 两者秩逐位互补，等权平均恒为 2/3
    assert np.allclose(eq.iloc[0].values, 2.0 / 3.0)
    only_a = weighted_rank_average([a, b], [1.0, 0.0])
    assert np.allclose(only_a.iloc[0].values, a.rank(axis=1, pct=True).iloc[0])

    b_nan = b.copy()
    b_nan.iloc[0, 0] = np.nan
    out = weighted_rank_average([a, b_nan])
    assert np.isnan(out.iloc[0, 0]), "任一分量缺失 ⇒ 该格不输出（取交集）"
    assert not np.isnan(out.iloc[0, 1])


N_DAYS, N_CODES = 120, 40

def _panels(seed=5):
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2024-01-01", periods=N_DAYS, freq="B")
    codes = [f"{600000 + i:06d}.SH" for i in range(N_CODES)]
    factor = pd.DataFrame(rng.normal(0, 1, (N_DAYS, N_CODES)), idx, codes)
    rets = pd.DataFrame(rng.normal(0, 0.02, (N_DAYS, N_CODES)), idx, codes)
    return factor, rets

def test_reward_wrapper_matches_canonical():
    """薄封装 == 真源（无 NaN 情形逐元素一致）。"""
    rank_ic_series = pytest.importorskip("sideline.gflownet.reward").rank_ic_series
    factor, rets = _panels()
    got = rank_ic_series(factor, rets)
    exp = calc_ic_series(factor, rets)
    assert got.index.equals(factor.index)          # 训练面板为主索引
    both = got.notna() & exp.notna()
    assert (got.isna() == exp.isna()).all()
    assert float((got[both] - exp[both]).abs().max()) == 0.0

def test_reward_wrapper_masks_nonfinite_to_nan():
    """常数因子（截面零方差）→ NaN，不是 ±inf。

    canonical 走 pandas corrwith，退化行可能返回 ±inf；奖励端做 abs(ic).mean()，
    inf 会直接毒化奖励，故薄封装保留 NaN 语义（收敛前自实现版本亦如此）。
    """
    rank_ic_series = pytest.importorskip("sideline.gflownet.reward").rank_ic_series
    factor, rets = _panels()
    factor.iloc[3] = 7.0                            # 该行因子为常数
    got = rank_ic_series(factor, rets)
    assert bool(np.isfinite(got.dropna()).all())

def test_reward_wrapper_index_covers_factor_rows():
    """收益面板缺行时，因子侧对应日取 NaN（索引对齐到 factor_panel）。"""
    rank_ic_series = pytest.importorskip("sideline.gflownet.reward").rank_ic_series
    factor, rets = _panels()
    got = rank_ic_series(factor, rets.iloc[5:])
    assert len(got) == N_DAYS
    assert got.iloc[:5].isna().all()

def test_returns_rank_fast_path_exact_without_extra_nan():
    """因子不比收益多出 NaN 时，性能捷径与默认路径完全一致。"""
    factor, rets = _panels()
    fast = calc_ic_series(factor, rets, returns_rank=rets.rank(axis=1))
    slow = calc_ic_series(factor, rets)
    assert (fast.isna() == slow.isna()).all()
    assert float((fast - slow).abs().max()) == 0.0

def test_returns_rank_fast_path_exact_for_whole_row_nan():
    """因子**整行**缺失（窗口预热）不影响：该行掩码全 False，两侧结果一致。"""
    factor, rets = _panels()
    factor.iloc[:15] = np.nan
    fast = calc_ic_series(factor, rets, returns_rank=rets.rank(axis=1))
    slow = calc_ic_series(factor, rets)
    assert (fast.isna() == slow.isna()).all()
    assert float((fast - slow).abs().max()) == 0.0

def test_returns_rank_fast_path_diverges_on_scattered_nan():
    """因子在收益有效处还有**行内散点缺失**时，捷径与默认路径分叉。

    这条断言是**刻意**的：它把已知分歧钉在测试里（30% 散点缺失时日均 IC 差
    约 1e-2，与 IC 量级 3e-2~5e-2 同阶）。若将来有人以为"捷径等价"而把它推广到
    入库/报告路径，本测试与 ``calc_ic_series`` docstring 的警告会同时提醒他。
    """
    factor, rets = _panels()
    rng = np.random.default_rng(1)
    factor = factor.mask(rng.random(factor.shape) < 0.30)
    fast = calc_ic_series(factor, rets, returns_rank=rets.rank(axis=1))
    slow = calc_ic_series(factor, rets)
    diff = (fast - slow).abs().dropna()
    assert diff.mean() > 1e-4                      # 确有分叉，不是等价实现
    assert fast.notna().sum() == slow.notna().sum()  # 但有效行集合不变

def test_tradable_mask_and_min_samples():
    """tradable 掩码只在可交易子集上算；min_samples 低于门槛记 NaN。

    2026-10-19 审计 P1：入库 IC（无掩码、n≥5）与评估 IC（有掩码、n≥15/30）
    必须通过显式参数选择，而不是各自维护一份实现。
    """
    factor, rets = _panels()
    mask = pd.DataFrame(True, index=factor.index, columns=factor.columns)
    mask.iloc[0, :20] = False
    got = calc_ic_series(factor, rets, tradable=mask)
    exp = factor.iloc[0][mask.iloc[0]].corr(rets.iloc[0][mask.iloc[0]],
                                            method="spearman")
    assert got.iloc[0] == pytest.approx(exp)

    # 20 个有效样本：min_samples=30 时为 NaN，=5 时有值
    assert np.isnan(calc_ic_series(factor, rets, tradable=mask,
                                   min_samples=30).iloc[0])
    assert not np.isnan(calc_ic_series(factor, rets, tradable=mask,
                                       min_samples=5).iloc[0])


SETTINGS_PATH = Path(__file__).resolve().parents[2] / "config" / "settings.yaml"

_RATE_KEYS = ("commission_rate", "commission_min", "stamp_duty", "slippage_bp")

_SHORT_KEYS = ("short_borrow_rate", "short_margin_ratio")

@pytest.fixture(scope="module")
def raw_settings() -> dict:
    with open(SETTINGS_PATH, encoding="utf-8") as f:
        return yaml.safe_load(f)

def test_costs_section_exists_and_complete(raw_settings):
    """顶层 `costs` 段必须存在且含全部费率键。"""
    assert "costs" in raw_settings, "settings.yaml 缺少顶层 costs 段（交易成本唯一真源）"
    costs = raw_settings["costs"]
    for k in _RATE_KEYS + _SHORT_KEYS:
        assert k in costs, f"costs 段缺少 {k}"

def test_no_cost_keys_left_in_other_sections(raw_settings):
    """费率不得再出现在 backtest / model_portfolio 段（防止回到双源）。"""
    for section in ("backtest", "model_portfolio"):
        blk = raw_settings.get(section) or {}
        stray = [k for k in blk if "commission" in k or "slippage" in k
                 or "stamp" in k or "borrow" in k or "margin_ratio" in k]
        assert not stray, f"{section} 段仍残留费率键 {stray}；费率只应出现在顶层 costs 段"

def test_config_costs_accessor_matches_yaml(raw_settings):
    """Config.costs() 访问器（单一真源的类型化出口）与 yaml 原值一致。

    防的是"yaml 改了、访问器默认值没跟上"这类漂移——引擎与生产管线都走访问器，
    访问器与 yaml 不一致时两边会静默用不同费率。
    """
    acc = Config.costs()
    raw = raw_settings["costs"]
    for k in _RATE_KEYS + _SHORT_KEYS:
        assert k in acc, f"Config.costs() 缺少 {k}"
        assert acc[k] == pytest.approx(float(raw[k])), f"{k} 访问器与 yaml 不一致"

def test_engine_default_costs_match_config():
    """引擎未显式传 costs 时的缺省费率 == 配置里的唯一真源。"""
    from backtest import VectorBacktest
    from strategy.cross_section import build_strategy

    bt = VectorBacktest(strategy=build_strategy("topk_lo", 5), rebalance_freq="W")
    cfg = Config.get()["costs"]
    assert bt.costs.commission_rate == pytest.approx(cfg["commission_rate"])
    assert bt.costs.commission_min == pytest.approx(cfg["commission_min"])
    assert bt.costs.stamp_duty == pytest.approx(cfg["stamp_duty"])
    assert bt.costs.slippage_bp == pytest.approx(cfg["slippage_bp"])

def test_engine_default_short_costs_match_config():
    """空头腿成本同样读 costs 段（借券费/保证金比例）。"""
    from backtest import VectorBacktest
    from strategy.cross_section import build_strategy

    bt = VectorBacktest(strategy=build_strategy("topk_lo", 5), rebalance_freq="W")
    cfg = Config.get()["costs"]
    assert bt.short_costs.borrow_rate == pytest.approx(cfg["short_borrow_rate"])

def test_production_pipeline_and_engine_agree():
    """两条取费率的路（引擎缺省 / 生产管线 default_costs）必须给出同一组数字。

    这是收敛的核心诉求：网格实验（走 default_costs）选出的参数，
    必须能用引擎默认原样复跑。
    """
    from backtest import VectorBacktest
    from backtest.costs import default_costs
    from strategy.cross_section import build_strategy

    bt = VectorBacktest(strategy=build_strategy("topk_lo", 5), rebalance_freq="W")
    prod = default_costs()
    assert bt.costs.commission_rate == pytest.approx(prod.commission_rate)
    assert bt.costs.stamp_duty == pytest.approx(prod.stamp_duty)
    assert bt.costs.slippage_bp == pytest.approx(prod.slippage_bp)

def test_default_costs_zero_for_precost_comparison():
    """factor_cost=False 置零（无成本对照口径），不受 costs 段影响。"""
    from backtest.costs import default_costs

    z = default_costs(factor_cost=False)
    assert z.commission_rate == 0.0 and z.stamp_duty == 0.0 and z.slippage_bp == 0.0

def test_default_costs_source_is_the_backtest_layer():
    """成本工厂真源在 ``backtest.costs``；scripts 层不得再定义（2026-09-11 下沉）。

    该函数原先定义在 ``scripts/pipelines/run_model_portfolio.py``，被主实验
    （``rolling_grid_alla``）、生产（``alla_daily_rank``）与多个实验脚本
    **反向 import**——实验入口脚本成了生产链路的依赖库。成本是回测层概念，
    归 ``backtest/``；谁再把它搬回 scripts 层，本测试立刻红。
    """
    import re

    from backtest.costs import default_costs  # noqa: F401  （真源存在性）

    root = Path(__file__).resolve().parents[2]
    offenders = []
    for f in (root / "scripts").rglob("*.py"):
        if re.search(r"^def default_costs\s*\(", f.read_text(encoding="utf-8"), re.M):
            offenders.append(str(f.relative_to(root)))
    assert not offenders, (
        "scripts 层重新定义了 default_costs（应 import backtest.costs）:\n"
        + "\n".join(offenders))

def test_stamp_duty_schedule_boundaries():
    """政策边界日：2023-08-28 当日即为万5，前一日仍千1。"""
    from backtest.costs import stamp_duty_on

    assert stamp_duty_on(20230825) == pytest.approx(0.001)
    assert stamp_duty_on(20230827) == pytest.approx(0.001)
    assert stamp_duty_on(20230828) == pytest.approx(0.0005)   # 生效当日
    assert stamp_duty_on(20260907) == pytest.approx(0.0005)

def test_stamp_duty_accepts_all_date_types():
    """PIT 日历是 int YYYYMMDD：int 必须先转 str，否则 pd.Timestamp(20230828) 落 1970。"""
    import numpy as np
    import pandas as pd

    from backtest.costs import stamp_duty_on

    for d in (20230828, np.int64(20230828), "2023-08-28", "20230828",
              pd.Timestamp("2023-08-28")):
        assert stamp_duty_on(d) == pytest.approx(0.0005), f"{d!r} 税率取错"

def test_stamp_duty_none_falls_back_to_current_rate():
    """不传日期时兜底现行税率（万5），不是历史千1。"""
    from backtest.costs import stamp_duty_on

    assert stamp_duty_on(None) == pytest.approx(0.0005)

def test_calc_applies_date_dependent_stamp_duty():
    """开启 stamp_duty_schedule 后 calc 按日期取税率；未开启则用固定值。"""
    import numpy as np

    from backtest.costs import TransactionCosts

    c = TransactionCosts(commission_rate=0.0001, stamp_duty=0.0005, slippage_bp=10.0,
                         stamp_duty_schedule=True)
    w0, w1, cap = np.zeros(2), np.array([0.5, 0.5]), 100000.0
    old = c.calc(w0, w1, 1.0, cap, date=20190102)    # 千1 ⇒ 往返 32bp
    new = c.calc(w0, w1, 1.0, cap, date=20240102)    # 万5 ⇒ 往返 27bp
    assert old == pytest.approx(320.0), f"2023 前应 32bp，实得 {old / cap * 1e4:.1f}bp"
    assert new == pytest.approx(270.0), f"2023 后应 27bp，实得 {new / cap * 1e4:.1f}bp"
    # 差额正好 = 印花税差 5bp（单边换手 1.0 ⇒ 卖出额 = capital）
    assert old - new == pytest.approx(cap * 0.0005)

def test_fixed_stamp_duty_not_overridden_by_date():
    """🚨 回归守卫：未开启时变时，date **不得**覆盖显式给定的 stamp_duty。

    2026-11-11 踩过：时变逻辑曾无条件生效，导致
    `default_costs(factor_cost=False)`（零成本对照）被重新收上印花税，
    `test_backtest_engine` 两个净值精确性测试因净收益被扣税而失败。
    零成本对照的「零」必须是真零。
    """
    import numpy as np

    from backtest.costs import TransactionCosts, default_costs

    zero = TransactionCosts(commission_rate=0, commission_min=0,
                            stamp_duty=0, slippage_bp=0)
    fee = zero.calc(np.zeros(2), np.array([0.5, 0.5]), 1.0, 100000.0, date=20240102)
    assert fee == 0.0, "零成本对象在传 date 后仍产生了印花税"
    # default_costs(factor_cost=False) 同样必须为零
    z = default_costs(factor_cost=False)
    assert z.calc(np.zeros(2), np.array([0.5, 0.5]), 1.0, 100000.0,
                  date=20240102) == 0.0

def test_default_costs_enables_schedule():
    """生产口径 `default_costs()` 必须开启时变（跨政策窗口的唯一正确做法）。"""
    from backtest.costs import default_costs

    assert default_costs().stamp_duty_schedule is True
    assert default_costs(factor_cost=False).stamp_duty_schedule is False

def test_config_stamp_duty_is_current_rate():
    """配置里的 stamp_duty 是**现行**税率（万5）；千1 是 2023-08-28 前的历史值。"""
    assert Config.costs()["stamp_duty"] == pytest.approx(0.0005)
    assert Config.costs()["commission_rate"] == pytest.approx(0.0001)


ZERO_COSTS = TransactionCosts(commission_rate=0.0, stamp_duty=0.0, slippage_bp=0.0, commission_min=0.0)  # 含最低佣金一并置零

def _panels_exec():
    """3 只股票 × 4 天的手工价量面板（open/close），便于手算校验。"""
    days = pd.to_datetime(["2024-01-02", "2024-01-03", "2024-01-04", "2024-01-05"])
    cols = ["A", "B", "C"]
    close = pd.DataFrame(
        [[10.0, 20.0, 30.0], [11.0, 19.0, 33.0],
         [12.0, 18.0, 36.0], [11.0, 21.0, 34.0]],
        index=days, columns=cols)
    open_ = pd.DataFrame(
        [[10.0, 20.0, 30.0], [10.5, 20.5, 31.0],
         [11.5, 19.5, 34.0], [12.0, 20.0, 35.0]],
        index=days, columns=cols)
    return close, open_

def test_build_execution_split_values():
    close, open_ = _panels_exec()
    rb = {pd.Timestamp("2024-01-02")}          # 信号日 01-02，执行日 01-03
    on, idr = build_execution_split(open_, close, rb)
    # 执行日 01-03：隔夜 = O/C(-1)-1 = 10.5/10-1；日内 = C/O-1 = 11/10.5-1
    assert on.loc["2024-01-03", "A"] == pytest.approx(10.5 / 10.0 - 1)
    assert idr.loc["2024-01-03", "A"] == pytest.approx(11.0 / 10.5 - 1)
    # 非执行日：隔夜 = cc，日内 = 0
    assert on.loc["2024-01-04", "A"] == pytest.approx(12.0 / 11.0 - 1)
    assert idr.loc["2024-01-04", "A"] == 0.0
    # 调仓日当天（01-02）不受影响：隔夜 = NaN（首日）
    assert pd.isna(on.loc["2024-01-02", "A"])

def test_engine_next_open_matches_manual():
    """正确配方：信号 shift(1) + 调仓日=执行日。手算对账。"""
    close, open_ = _panels_exec()
    signal = pd.DataFrame({"A": [1.0, np.nan, np.nan, np.nan],
                           "B": [np.nan] * 4, "C": [np.nan] * 4},
                          index=close.index)
    # 信号 01-02 收盘产生 → shift(1) 后在 01-03（执行日）生效
    sig_lag = signal.shift(1)
    exec_day = pd.Timestamp("2024-01-03")
    rb = {exec_day}
    on, idr = build_execution_split(open_, close, {pd.Timestamp("2024-01-02")})

    bt = VectorBacktest(strategy=TopFracLongOnly(frac=1.0, weight_mode="equal"),
                        rebalance_freq="M", initial_capital=1_000_000.0,
                        costs=ZERO_COSTS)
    res = bt.run(sig_lag, close / close.shift(1) - 1.0, horizon=1,
                 rebalance_days=rb, check_convention=False,
                 execution_split=(on, idr))
    eq = res.equity_curve
    # 01-02: 未执行（信号次日生效）→ 空仓
    assert eq.loc["2024-01-02"] == pytest.approx(1.0)
    # 01-03: 开盘 1.0 全仓 A（fill=开盘价 10.5）→ 日内 11/10.5-1
    assert eq.loc["2024-01-03"] == pytest.approx(11.0 / 10.5)
    # 01-04: 收盘持有 12/11
    assert eq.loc["2024-01-04"] == pytest.approx(12.0 / 10.5)
    # 01-05: 11（回吐 01-04 的涨幅）
    assert eq.loc["2024-01-05"] == pytest.approx(11.0 / 10.5)

def test_engine_next_open_vs_close_fill_gap_priced_in():
    """开盘买入价高于信号收盘价时，隔夜缺口被如实计入（对比收盘成交口径）。"""
    close, open_ = _panels_exec()
    signal = pd.DataFrame({"A": [1.0, np.nan, np.nan, np.nan],
                           "B": [np.nan] * 4, "C": [np.nan] * 4},
                          index=close.index)
    rb_signal = {pd.Timestamp("2024-01-02")}
    on, idr = build_execution_split(open_, close, rb_signal)

    # T 收盘成交：01-02 收盘以 10.0 买入 → 01-03 净值 = 11/10
    bt_close = VectorBacktest(strategy=TopFracLongOnly(frac=1.0, weight_mode="equal"),
                              rebalance_freq="M", initial_capital=1.0, costs=ZERO_COSTS)
    r_close = bt_close.run(signal, close / close.shift(1) - 1.0, horizon=1,
                           rebalance_days=rb_signal, check_convention=False)
    # T+1 开盘成交：01-03 以开盘价 10.5 买入 → 净值 = 11/10.5
    bt_open = VectorBacktest(strategy=TopFracLongOnly(frac=1.0, weight_mode="equal"),
                             rebalance_freq="M", initial_capital=1.0, costs=ZERO_COSTS)
    r_open = bt_open.run(signal.shift(1), close / close.shift(1) - 1.0, horizon=1,
                         rebalance_days={pd.Timestamp("2024-01-03")},
                         check_convention=False,
                         execution_split=(on, idr))
    c_close = r_close.equity_curve.loc["2024-01-03"]
    c_open = r_open.equity_curve.loc["2024-01-03"]
    assert c_close == pytest.approx(11.0 / 10.0)          # 收盘成交：赚满 10→11
    assert c_open == pytest.approx(11.0 / 10.5)           # 开盘成交：缺口 10→10.5 未吃，
                                                          # 只赚开盘 10.5→收盘 11 的日内段
    assert c_open < c_close                               # 隔夜缺口被计入

def test_execution_split_rejects_horizon_gt1():
    days = pd.to_datetime([f"2024-01-{d:02d}" for d in range(2, 13)])   # 10 个交易日
    close = pd.DataFrame(100.0, index=days, columns=["A", "B"])
    open_ = close.copy()
    signal = pd.DataFrame(1.0, index=days, columns=["A", "B"])
    on, idr = build_execution_split(open_, close, {days[0]})
    bt = VectorBacktest(strategy=TopFracLongOnly(frac=1.0, weight_mode="equal"),
                        rebalance_freq="M", initial_capital=1.0, costs=ZERO_COSTS)
    with pytest.raises(NotImplementedError, match="仅支持 horizon=1"):
        bt.run(signal, close / close.shift(1) - 1.0, horizon=5,
               rebalance_days={days[0]}, check_convention=False,
               execution_split=(on, idr))

def test_caliber_run_once_buys_at_next_open():
    """caliber 适配层：build 收信号日 T、run 收执行日 E=T+1，成交价必须生效。

    回归背景：2026-10-19 审计发现 9 处调用把「执行日 E」同时传给
    ``build_execution_split``，fill 被写到 E+1，open 臂退化为 T+1 收盘成交。
    本测试直接驱动 ``caliber.run_once``（白盒口径对拍），
    断言执行日净值 = Close(E)/Fill(E)，而不是 1.0 或 Close(E)/Close(T)。
    """
    import pandas as pd

    from backtest.costs import TransactionCosts
    from backtest.engine import VectorBacktest
    from evaluation import caliber

    close, open_ = _panels_exec()
    days = close.index
    pred = pd.DataFrame({"A": [1.0, np.nan, np.nan, np.nan],
                         "B": [np.nan] * 4, "C": [np.nan] * 4}, index=days)
    mask = pd.DataFrame(True, index=days, columns=close.columns)
    fwd = close.pct_change(fill_method=None)
    ones = pd.DataFrame(1.0, index=days, columns=close.columns)
    ctx = caliber.CaliberContext(
        window="prod", signal="test", begin=str(days[0].date()),
        pred=pred, close=close, fwd=fwd, mask=mask, mask_same_day=mask,
        amt=ones, vol60=ones,
        ret_hist=fwd, fingerprint="unit-test", execution="open", fill=open_)
    bt = VectorBacktest(strategy=TopFracLongOnly(frac=1.0, weight_mode="equal"),
                        rebalance_freq="M", initial_capital=1.0,
                        costs=TransactionCosts(commission_rate=0.0,
                                               stamp_duty=0.0,
                                               slippage_bp=0.0,
                                               commission_min=0.0))
    eq = caliber.run_once(bt, ctx, "open").equity_curve
    # 信号 T=01-02 → 执行日 E=01-03 以开盘 10.5 买入：净值 = 11/10.5
    assert eq.loc[days[0]] == pytest.approx(1.0)
    assert eq.loc[days[1]] == pytest.approx(11.0 / 10.5)
    assert eq.loc[days[2]] == pytest.approx(12.0 / 10.5)

def test_run_once_close_uses_same_day_mask():
    """close 路径必须用 ``mask_same_day``。

    ``mask[T]``（T+1 口径）要求「T+1 也可交易」，用它做 T 日收盘成交 = 拿未来
    状态剔股。构造：A 在 day0 可交易、day1 不可交易（mask_t1[day0]=False）；
    同日掩码 day0=True。若用错掩码，day0 不会建仓 ⇒ 净值停在 1.0。
    """
    import pandas as pd

    from backtest.costs import TransactionCosts
    from backtest.engine import VectorBacktest
    from evaluation import caliber

    days = pd.bdate_range("2024-01-01", periods=3)
    close = pd.DataFrame({"A": [10.0, 11.0, 11.0]}, index=days)
    fwd = close.pct_change(fill_method=None).fillna(0.0)
    pred = pd.DataFrame({"A": [1.0, 1.0, 1.0]}, index=days)
    mask_t1 = pd.DataFrame({"A": [False, True, True]}, index=days)
    mask_same = pd.DataFrame({"A": [True, True, True]}, index=days)
    ones = pd.DataFrame(1.0, index=days, columns=close.columns)
    ctx = caliber.CaliberContext(
        window="prod", signal="test", begin=str(days[0].date()),
        pred=pred, close=close, fwd=fwd, mask=mask_t1, mask_same_day=mask_same,
        amt=ones, vol60=ones, ret_hist=fwd, fingerprint="unit-test",
        execution="close", fill=None)
    bt = VectorBacktest(strategy=TopFracLongOnly(frac=1.0, weight_mode="equal"),
                        rebalance_freq="M", initial_capital=1.0,
                        costs=TransactionCosts(commission_rate=0.0,
                                               stamp_duty=0.0,
                                               slippage_bp=0.0,
                                               commission_min=0.0))
    eq = caliber.run_once(bt, ctx, "close").equity_curve
    assert eq.loc[days[1]] == pytest.approx(1.1)

def test_all_build_execution_split_callers_pass_signal_days():
    """静态守卫：调用 ``build_execution_split`` 时不得传「执行日」集合。

    审计 P0-1 的根因是 9 个调用都把 ``rb_exec``（E）传进 build。这里用 AST
    扫描全部入库调用，要求最后一个位置参数名不含 ``exec``（约定：
    ``rb_signal`` / ``signal_days`` / 字面量信号日集合）。
    """
    import ast
    from pathlib import Path

    root = Path(__file__).resolve().parents[2]
    bad: list[str] = []
    for p in sorted((root / "scripts").rglob("*.py")):
        src = p.read_text(encoding="utf-8")
        if "build_execution_split(" not in src:
            continue
        tree = ast.parse(src)
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            fn = node.func
            name = fn.attr if isinstance(fn, ast.Attribute) else getattr(fn, "id", "")
            if name != "build_execution_split" or not node.args:
                continue
            arg = ast.get_source_segment(src, node.args[-1]) or ""
            if "exec" in arg:
                bad.append(f"{p.relative_to(root)}:{node.lineno} -> {arg}")
    assert not bad, "build_execution_split 收到执行日集合（应传信号日 T）:\n" + "\n".join(bad)
