"""Consolidated test suite."""
from __future__ import annotations


# ===========================================================================
# BufferedTopFracLongOnly (from test_strategy_buffer.py)
# ===========================================================================
"""BufferedTopFracLongOnly 缓冲带行为单测。"""
import pandas as pd
import pytest

from strategy.cross_section import BufferedTopFracLongOnly


def _cross(values: dict) -> pd.Series:
    return pd.Series(values)


# 10 只股票、分数 10(最高)~1(最低)；entry=round(0.2*10)=2, exit=round(0.4*10)=4
_CS10 = {c: 10 - i for i, c in enumerate("abcdefghij")}


def test_first_rebalance_is_naive_top_entry():
    s = BufferedTopFracLongOnly(0.2, 0.4)
    w = s.get_weights(_cross(_CS10))
    assert list(w.index) == ["a", "b"]
    assert w.sum() == pytest.approx(1.0)


def test_buffer_band_retains_holding_naive_would_drop():
    s = BufferedTopFracLongOnly(0.2, 0.4)
    s.get_weights(_cross(_CS10))
    # b 从第 2 掉到第 3（entry 带外、exit 带内）→ 保留，且无空缺时不补新
    cs2 = _cross({"a": 10, "c": 9, "b": 8, "d": 7, "e": 6,
                  "f": 5, "g": 4, "h": 3, "i": 2, "j": 1})
    w = s.get_weights(cs2)
    assert set(w.index) == {"a", "b"}
    assert w.sum() == pytest.approx(1.0)


def test_holding_below_exit_band_sold_and_vacancy_filled_by_best_candidate():
    s = BufferedTopFracLongOnly(0.2, 0.4)
    s.get_weights(_cross(_CS10))
    # b 掉到第 5（exit 带外）→ 卖出；空缺由非持仓中排名最高且 rank<=entry 的 c 补
    cs2 = _cross({"a": 10, "c": 9, "d": 8, "e": 7, "b": 6,
                  "f": 5, "g": 4, "h": 3, "i": 2, "j": 1})
    w = s.get_weights(cs2)
    assert set(w.index) == {"a", "c"}


def test_missing_signal_holding_is_sold():
    s = BufferedTopFracLongOnly(0.2, 0.4)
    s.get_weights(_cross(_CS10))
    # b 当日无信号（截面缺值）→ 卖出，由 c 补足
    cs2 = _cross({"a": 10, "c": 9, "d": 8, "e": 7, "f": 6,
                  "g": 5, "h": 4, "i": 3, "j": 2})
    w = s.get_weights(cs2)
    assert "b" not in w.index
    assert "c" in w.index


def test_empty_cross_section_resets_state():
    s = BufferedTopFracLongOnly(0.2, 0.4)
    s.get_weights(_cross(_CS10))
    w = s.get_weights(pd.Series(dtype=float))
    assert w.empty
    # 状态已重置：下一期视为建仓期
    w2 = s.get_weights(_cross(_CS10))
    assert set(w2.index) == {"a", "b"}


def test_invalid_entry_exit_raises():
    with pytest.raises(ValueError):
        BufferedTopFracLongOnly(0.4, 0.2)


# ===========================================================================
# SectorCapBufferedTopKLongOnly (from test_strategy_sector_buffered.py)
# ===========================================================================
"""`SectorCappedBufferedTopKLongOnly` 单测（2026-11-10 新增）。

这个类是小资金档 `yqcore-focus-k8` 的实现，锁四件事：

1. **行业去重真的生效** —— 每行业最多 `max_per_sector` 只，且欠仓（不越界补足）。
2. **缓冲带与行业名额叠加时语义不变** —— 上期持仓只要排名仍在 `k·exit_mult` 内、
   且行业有名额就保留。
3. **`min_holdings` 是"留现金"不是"补股票"** —— 持仓不足时每只按 1/min_holdings 配，
   权重和 < 1，差额是现金。
4. **`gross_exposure` 是纯缩放** —— 权重和 = gross_exposure，相对权重不变。

另有一条**等价性**测试：`max_per_sector=1 + exit_mult=1 + min_holdings=1` 时应与
`SectorCappedTopKLongOnly(max_per_sector=1)` 选出同一批股票（同一 tie-break）。
"""

import numpy as np
import pandas as pd
import pytest

from strategy.cross_section import (
    BufferedTopKLongOnly,
    SectorCappedBufferedTopKLongOnly,
    SectorCappedTopKLongOnly,
)

D = pd.Timestamp("2026-09-04")
D2 = pd.Timestamp("2026-10-09")


def _sec(mapping: dict, date: pd.Timestamp = D) -> pd.DataFrame:
    return pd.DataFrame([mapping], index=[date])


def test_cap_one_per_sector():
    """行业 A 占前 3 高分，上限 1 ⇒ 只取 A 的第 1；B/C 的股票仍在 TopK 内 ⇒ 一并纳入。"""
    cs = pd.Series({"a1": 10, "a2": 9, "a3": 8, "b1": 7, "c1": 6})
    sec = _sec({"a1": "A", "a2": "A", "a3": "A", "b1": "B", "c1": "C"})
    s = SectorCappedBufferedTopKLongOnly(sec, k=5, exit_mult=1.0, max_per_sector=1)
    w = s.get_weights_at(D, cs)
    assert set(w.index) == {"a1", "b1", "c1"}
    assert w.sum() == pytest.approx(1.0)


def test_does_not_reach_beyond_topk_to_fill_k():
    """🚨 语义边界：被行业挡掉的空缺**不往下补**（只在 TopK 内选）。

    这是「实际持仓 < k」的来源，也是本类与 `SectorCappedTopKLongOnly` 的差别所在：
    后者会继续往下扫直到凑满 k。要不要改成补满见 `reports/focus_micro/README.md`。
    """
    cs = pd.Series({"a1": 10, "a2": 9, "a3": 8, "b1": 7, "c1": 6, "d1": 5})
    sec = _sec({"a1": "A", "a2": "A", "a3": "A",
                "b1": "B", "c1": "C", "d1": "D"})
    s = SectorCappedBufferedTopKLongOnly(sec, k=3, exit_mult=1.0, max_per_sector=1)
    w = s.get_weights_at(D, cs)
    assert set(w.index) == {"a1"}, "TopK3 全是 A 行业 ⇒ 只留 a1，不拿 b1/c1 补满"


def test_underfills_when_industries_scarce():
    """全部同行业 + 上限 1 ⇒ 只买 1 只（不越界凑数），这是"实际持仓<k"的来源。"""
    cs = pd.Series({"a1": 10, "a2": 9, "a3": 8})
    sec = _sec({c: "A" for c in cs.index})
    s = SectorCappedBufferedTopKLongOnly(sec, k=3, max_per_sector=1)
    w = s.get_weights_at(D, cs)
    assert set(w.index) == {"a1"}
    assert w.sum() == pytest.approx(1.0)     # min_holdings=1 ⇒ 满仓押一只


def test_buffer_keeps_holding_within_exit_band():
    """上期持有 a1（本期排名 3，在 2×2=4 的保留带内）⇒ 保留；a2 掉到带外 ⇒ 换掉。"""
    sec = _sec({"a1": "A", "a2": "B", "b1": "B", "c1": "C", "d1": "D"})
    s = SectorCappedBufferedTopKLongOnly(sec, k=2, exit_mult=2.0, max_per_sector=1)
    w1 = s.get_weights_at(D, pd.Series({"a1": 10, "a2": 9, "b1": 8, "c1": 7, "d1": 6}))
    assert set(w1.index) == {"a1", "a2"}
    # 下期：b1 升到第 1，a2 掉到第 5（>4），a1 第 3
    sec2 = _sec({"a1": "A", "a2": "B", "b1": "B", "c1": "C", "d1": "D"}, D2)
    s.sectors = pd.concat([sec, sec2])
    w2 = s.get_weights_at(D2, pd.Series({"b1": 10, "c1": 9, "a1": 8, "d1": 7, "a2": 6}))
    assert "a1" in w2.index, "a1 排名 3 在保留带(≤4)内，应保留"
    assert "a2" not in w2.index, "a2 排名 5 超出保留带，应换掉"
    assert "b1" in w2.index, "b1 是本期第 1，应进"


def test_min_holdings_leaves_cash():
    """持仓 2 只但 min_holdings=5 ⇒ 每只 1/5，权重和 0.4（其余现金）。"""
    cs = pd.Series({"a1": 10, "b1": 9})
    sec = _sec({"a1": "A", "b1": "B"})
    s = SectorCappedBufferedTopKLongOnly(sec, k=5, max_per_sector=1, min_holdings=5)
    w = s.get_weights_at(D, cs)
    assert set(w.index) == {"a1", "b1"}
    assert w.sum() == pytest.approx(2 / 5)
    assert np.allclose(w.to_numpy(), 0.2)


def test_gross_exposure_scales_weights_only():
    """gross_exposure=0.75 ⇒ 权重和 0.75，相对权重不变。"""
    cs = pd.Series({"a1": 10, "b1": 9, "c1": 8})
    sec = _sec({"a1": "A", "b1": "B", "c1": "C"})
    full = SectorCappedBufferedTopKLongOnly(sec, k=3, max_per_sector=1)
    part = SectorCappedBufferedTopKLongOnly(
        sec, k=3, max_per_sector=1, gross_exposure=0.75)
    wf, wp = full.get_weights_at(D, cs), part.get_weights_at(D, cs)
    assert wf.sum() == pytest.approx(1.0)
    assert wp.sum() == pytest.approx(0.75)
    pd.testing.assert_series_equal(wp / wp.sum(), wf / wf.sum(), check_names=False)


def test_na_industry_shares_one_slot():
    """无行业分类（NaN）共用一个 `__NA__` 名额，不是每只一个。"""
    cs = pd.Series({"x1": 10, "x2": 9, "a1": 8})
    sec = _sec({"x1": None, "x2": None, "a1": "A"})
    s = SectorCappedBufferedTopKLongOnly(sec, k=3, max_per_sector=1)
    w = s.get_weights_at(D, cs)
    assert set(w.index) == {"x1", "a1"}


def test_is_subset_of_sector_cap_when_selection_not_binding():
    """`SectorCappedTopKLongOnly` 会往下补满 k，本类只在 TopK 内选 ⇒ 本类是它的子集。"""
    cs = pd.Series({"a1": 10, "a2": 9, "b1": 8, "b2": 7, "c1": 6, "d1": 5})
    sec = _sec({"a1": "A", "a2": "A", "b1": "B", "b2": "B", "c1": "C", "d1": "D"})
    ref = SectorCappedTopKLongOnly(sec, k=4, max_per_sector=1).get_weights_at(D, cs)
    new = SectorCappedBufferedTopKLongOnly(
        sec, k=4, exit_mult=1.0, max_per_sector=1).get_weights_at(D, cs)
    assert set(ref.index) == {"a1", "b1", "c1", "d1"}, "旧类补满 4 只"
    assert set(new.index) == {"a1", "b1"}, "新类只在 TopK4 内去重（Top4 = a1,a2,b1,b2）"
    assert set(new.index) < set(ref.index)


def test_matches_plain_buffer_when_every_name_distinct_industry():
    """每只都在不同行业 + 上限 1 ⇒ 与 `BufferedTopKLongOnly` 同选股。"""
    codes = [f"s{i}" for i in range(6)]
    cs = pd.Series({c: 10.0 - i for i, c in enumerate(codes)})
    sec = _sec({c: c.upper() for c in codes})
    ref = BufferedTopKLongOnly(k=3, exit_mult=1.0).get_weights_at(D, cs)
    new = SectorCappedBufferedTopKLongOnly(
        sec, k=3, exit_mult=1.0, max_per_sector=1).get_weights_at(D, cs)
    assert set(ref.index) == set(new.index)


def test_empty_cross_section_and_missing_date():
    s = SectorCappedBufferedTopKLongOnly(_sec({"a": "A"}), k=3, max_per_sector=1)
    assert s.get_weights_at(D, pd.Series(dtype=float)).empty
    # 面板里没有的日期 ⇒ 行业全 NaN，仍能出权重（都进 __NA__）
    w = s.get_weights_at(pd.Timestamp("2026-11-02"), pd.Series({"a": 1.0}))
    assert list(w.index) == ["a"]


def test_get_weights_without_date_raises():
    s = SectorCappedBufferedTopKLongOnly(_sec({"a": "A"}), k=3)
    with pytest.raises(NotImplementedError):
        s.get_weights(pd.Series({"a": 1.0}))


def test_invalid_params_raise():
    sec = _sec({"a": "A"})
    with pytest.raises(ValueError):
        SectorCappedBufferedTopKLongOnly(sec, k=0)
    with pytest.raises(ValueError):
        SectorCappedBufferedTopKLongOnly(sec, exit_mult=0.5)
    with pytest.raises(ValueError):
        SectorCappedBufferedTopKLongOnly(sec, max_per_sector=0)
    with pytest.raises(ValueError):
        SectorCappedBufferedTopKLongOnly(sec, min_holdings=0)
    with pytest.raises(ValueError):
        SectorCappedBufferedTopKLongOnly(sec, gross_exposure=0.0)
    with pytest.raises(ValueError):
        SectorCappedBufferedTopKLongOnly(sec, gross_exposure=1.5)


# ---- min_sectors：行业数地板（2026-11-10 新增）----

def test_min_sectors_extends_beyond_topk_for_new_industries():
    """TopK 内只剩 1 个行业 ⇒ 从 TopK 之外补「新行业」各 1 只，补到 min_sectors 为止。"""
    cs = pd.Series({"a1": 10, "a2": 9, "a3": 8, "b1": 7, "c1": 6, "d1": 5, "e1": 4})
    sec = _sec({"a1": "A", "a2": "A", "a3": "A",
                "b1": "B", "c1": "C", "d1": "D", "e1": "E"})
    # 无地板：TopK3 全 A ⇒ 只剩 a1
    off = SectorCappedBufferedTopKLongOnly(sec, k=3, max_per_sector=1)
    assert set(off.get_weights_at(D, cs).index) == {"a1"}
    # 地板 3：补 b1（B）、c1（C）；d1 排名 6 > k·1.0 会被上限挡住 ⇒ 不补
    on = SectorCappedBufferedTopKLongOnly(
        sec, k=3, max_per_sector=1, min_sectors=3)
    w = on.get_weights_at(D, cs)
    assert set(w.index) == {"a1", "b1", "c1"}
    assert w.sum() == pytest.approx(1.0)


def test_min_sectors_respects_rank_cap():
    """``sector_rank_mult`` 是硬上限：新行业候选排名超过 k·mult 就停止下探。"""
    cs = pd.Series({"a1": 10, "a2": 9, "a3": 8, "b1": 7, "z1": 1})
    sec = _sec({"a1": "A", "a2": "A", "a3": "A", "b1": "B", "z1": "Z"})
    # k=3, mult=1.0 ⇒ 候选上限排名 3 ⇒ b1(4) 已越界，只能只有 a1
    w = SectorCappedBufferedTopKLongOnly(
        sec, k=3, max_per_sector=1, min_sectors=2,
        sector_rank_mult=1.0).get_weights_at(D, cs)
    assert set(w.index) == {"a1"}
    # mult=3.0 ⇒ 上限排名 9 ⇒ b1 可用
    w2 = SectorCappedBufferedTopKLongOnly(
        sec, k=3, max_per_sector=1, min_sectors=2,
        sector_rank_mult=3.0).get_weights_at(D, cs)
    assert set(w2.index) == {"a1", "b1"}


def test_min_sectors_never_exceeds_k_holdings():
    """补位受 ``len(port) < k`` 约束，不会为了凑行业数超过 k 只。"""
    cs = pd.Series({f"s{i}": 100 - i for i in range(12)})
    sec = _sec({f"s{i}": f"X{i}" for i in range(12)})   # 12 个不同行业
    w = SectorCappedBufferedTopKLongOnly(
        sec, k=4, max_per_sector=1, min_sectors=4,
        sector_rank_mult=5.0).get_weights_at(D, cs)
    assert len(w.index) == 4


def test_min_sectors_zero_is_noop():
    """默认 0 ⇒ 与不传完全一致（历史数字逐位不变的保证）。"""
    cs = pd.Series({"a1": 10, "a2": 9, "b1": 8, "c1": 7})
    sec = _sec({"a1": "A", "a2": "A", "b1": "B", "c1": "C"})
    base = SectorCappedBufferedTopKLongOnly(sec, k=3, max_per_sector=1)
    zero = SectorCappedBufferedTopKLongOnly(sec, k=3, max_per_sector=1, min_sectors=0)
    pd.testing.assert_series_equal(base.get_weights_at(D, cs),
                                   zero.get_weights_at(D, cs))


def test_min_sectors_does_not_override_max_per_sector():
    """补进来的股票也必须守 ``max_per_sector``：已满的行业不会再补第 2 只。"""
    cs = pd.Series({"a1": 10, "a2": 9, "b1": 8, "b2": 7, "c1": 6})
    sec = _sec({"a1": "A", "a2": "A", "b1": "B", "b2": "B", "c1": "C"})
    w = SectorCappedBufferedTopKLongOnly(
        sec, k=4, max_per_sector=1, min_sectors=3,
        sector_rank_mult=3.0).get_weights_at(D, cs)
    got = [("A" if c.startswith("a") else c[0].upper()) for c in w.index]
    assert len(got) == len(set(got)), f"行业重复: {list(w.index)}"


def test_min_sectors_gt_k_raises():
    with pytest.raises(ValueError):
        SectorCappedBufferedTopKLongOnly(_sec({"a": "A"}), k=3, min_sectors=4)
    with pytest.raises(ValueError):
        SectorCappedBufferedTopKLongOnly(_sec({"a": "A"}), k=3, min_sectors=-1)
    with pytest.raises(ValueError):
        SectorCappedBufferedTopKLongOnly(_sec({"a": "A"}), k=3, sector_rank_mult=0.5)


# ===========================================================================
# SectorCapTopKLongOnly (from test_strategy_sector_cap.py)
# ===========================================================================
"""SectorCappedTopKLongOnly 行业上限约束单测（2026-10-09 新增）。

覆盖：上限生效 / 行业不足时欠仓 / 与 TopK 一致（分散时）/ tie-break 口径 /
哨兵桶（行业缺失）/ 未知日期 / 空截面 / 接口与参数校验。
"""
import pandas as pd
import pytest

from strategy.cross_section import SectorCappedTopKLongOnly, TopKLongOnly

D = pd.Timestamp("2026-09-04")


def _sectors(mapping: dict) -> pd.DataFrame:
    """构造单日 date × code 行业面板。"""
    return pd.DataFrame([mapping], index=[D])


def test_cap_limits_per_sector_picks():
    """行业 A 有 4 只高分股，上限 2 ⇒ 只取 A 的前 2，再由 B 补足。"""
    cs = pd.Series({"a1": 10, "a2": 9, "b1": 8, "b2": 7, "a3": 6, "a4": 5})
    sec = _sectors({"a1": "A", "a2": "A", "b1": "B", "b2": "B",
                    "a3": "A", "a4": "A"})
    s = SectorCappedTopKLongOnly(sec, k=4, max_per_sector=2)
    w = s.get_weights_at(D, cs)
    assert set(w.index) == {"a1", "a2", "b1", "b2"}
    assert w.sum() == pytest.approx(1.0)


def test_cap_underfills_when_sectors_scarce():
    """行业数 × 上限 < k ⇒ 欠仓，不越界补足。"""
    cs = pd.Series({"a1": 10, "a2": 9, "a3": 8, "a4": 7})
    sec = _sectors({c: "A" for c in cs.index})
    s = SectorCappedTopKLongOnly(sec, k=4, max_per_sector=2)
    w = s.get_weights_at(D, cs)
    assert set(w.index) == {"a1", "a2"}


def test_matches_topk_when_cap_not_binding():
    """每只独立行业、上限 1 ⇒ 与 TopK 完全一致（同一 tie-break）。"""
    cs = pd.Series({c: 10 - i for i, c in enumerate("abcdefghij")})
    sec = _sectors({c: c for c in cs.index})
    s = SectorCappedTopKLongOnly(sec, k=3, max_per_sector=1)
    w = s.get_weights_at(D, cs)
    ref = TopKLongOnly(k=3).get_weights(cs)
    assert list(w.index) == list(ref.index)


def test_tie_break_follows_column_order():
    """并列时按列序（与全仓唯一 rank(method='first') 一致）。"""
    cs = pd.Series({"z": 5.0, "a": 5.0, "m": 5.0})
    sec = _sectors({c: c for c in cs.index})
    s = SectorCappedTopKLongOnly(sec, k=1, max_per_sector=1)
    assert list(s.get_weights_at(D, cs).index) == ["z"]


def test_nan_sector_goes_to_sentinel_bucket():
    """行业缺失归入同一哨兵桶，同样受上限约束。"""
    cs = pd.Series({"x1": 10, "x2": 9, "x3": 8, "k1": 7})
    sec = _sectors({"x1": float("nan"), "x2": float("nan"),
                    "x3": float("nan"), "k1": "K"})
    s = SectorCappedTopKLongOnly(sec, k=3, max_per_sector=2)
    assert set(s.get_weights_at(D, cs).index) == {"x1", "x2", "k1"}


def test_unknown_date_all_sentinel():
    """日期不在行业面板 ⇒ 全部归哨兵桶，按上限只取 1 只。"""
    cs = pd.Series({"a": 10, "b": 9, "c": 8})
    sec = _sectors({"a": "A", "b": "B", "c": "C"})
    s = SectorCappedTopKLongOnly(sec, k=3, max_per_sector=1)
    assert len(s.get_weights_at(pd.Timestamp("2030-01-01"), cs)) == 1


def test_empty_cross_section_returns_empty():
    s = SectorCappedTopKLongOnly(_sectors({"a": "A"}), k=3, max_per_sector=2)
    assert s.get_weights_at(D, pd.Series(dtype=float)).empty


def test_sector_cap_get_weights_without_date_raises():
    s = SectorCappedTopKLongOnly(_sectors({"a": "A"}), k=3)
    with pytest.raises(NotImplementedError):
        s.get_weights(pd.Series({"a": 1.0}))


def test_sector_cap_invalid_params_raise():
    with pytest.raises(ValueError):
        SectorCappedTopKLongOnly(_sectors({"a": "A"}), k=0)
    with pytest.raises(ValueError):
        SectorCappedTopKLongOnly(_sectors({"a": "A"}), max_per_sector=0)


# ===========================================================================
# Cross-section Tie Handling (from test_strategy_tie.py)
# ===========================================================================
"""top-k 选取的 tie-break 确定性（2026-09-11 统一后锁死）

背景：``strategy/examples.py`` 三处 top-k 原用 ``vals.sort_values()``
（pandas 默认 quicksort，不稳定），与 ``strategy.constraints.build_signal_weights``
的 ``rank(ascending=False, method="first")`` 语义相反。真实因子库实测约 4.4% 的
截面在 top-k 边界并列，最坏情况下两种语义选出的持仓完全无交集
（``scripts/oneoff/probe_tie_stable_sort.py``）。

现全仓统一为 ``rank(method="first")``——并列时**列序靠前者优先**。本文件把
"确定性 tie 语义"钉死，防止回潮。
"""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from strategy.constraints import build_signal_weights
from strategy.cross_section import (
    BufferedTopFracLongOnly,
    TopFracLongOnly,
    TopKLongOnly,
    TopKLongShort,
)


def _codes(n: int = 10) -> list[str]:
    return [f"C{i:02d}" for i in range(n)]


def _rowwise(panel: pd.DataFrame, strat) -> pd.DataFrame:
    return pd.concat([strat.get_weights(row) for _, row in panel.iterrows()],
                     axis=1).T.fillna(0.0)


# ===========================================================================
# 1) 并列时按列序（method="first"）确定性取股
# ===========================================================================
def test_topk_longonly_tie_break_column_order():
    """全同值：取列序最靠前的 k 只。"""
    vals = pd.Series(1.0, index=_codes())
    w = TopKLongOnly(k=3, weight_mode="equal").get_weights(vals)
    assert list(w.index) == ["C00", "C01", "C02"]
    assert np.allclose(w.values, 1 / 3)


def test_topfrac_longonly_tie_break_column_order():
    vals = pd.Series(1.0, index=_codes())
    w = TopFracLongOnly(frac=0.30).get_weights(vals)   # k = round(0.3*10) = 3
    assert list(w.index) == ["C00", "C01", "C02"]


def test_topk_longshort_tie_break_column_order():
    """全同值：多头取列序前 k，空头取列序后 k（不重叠）。"""
    vals = pd.Series(1.0, index=_codes())
    w = TopKLongShort(k=2, weight_mode="equal").get_weights(vals)
    long_codes = [c for c in w.index if w[c] > 0]
    short_codes = [c for c in w.index if w[c] < 0]
    assert long_codes == ["C00", "C01"]
    assert sorted(short_codes) == ["C08", "C09"]
    assert not set(long_codes) & set(short_codes)


def test_mixed_values_ties_filled_by_column_order():
    """最高值优先，其余名额按列序补足。"""
    vals = pd.Series(1.0, index=_codes())
    vals["C07"] = 5.0
    w = TopKLongOnly(k=3, weight_mode="equal").get_weights(vals)
    assert set(w.index) == {"C07", "C00", "C01"}


# ===========================================================================
# 2) 与 constraints 的面板级实现同语义（2026-09-11 统一）
# ===========================================================================
@pytest.mark.parametrize("k", [1, 3, 5, 9])
def test_topk_longonly_matches_equal_topk_under_ties(k):
    """tie 截面下 ``TopKLongOnly`` 与 ``build_signal_weights(equal_topk)`` 逐位一致。

    这是本批统一的核心断言——旧版二者在 tie 上刻意不同（本测试会红）。
    """
    idx = pd.date_range("2024-01-01", periods=4, freq="B")
    panel = pd.DataFrame(1.0, index=idx, columns=_codes())   # 全并列
    panel.iloc[1, 7] = 5.0                                   # 行内混合
    panel.iloc[2, :] = np.arange(10)                         # 严格递增，无 tie
    panel.iloc[3, [0, 1, 2]] = np.nan                        # 含缺失

    a = build_signal_weights(panel, "equal_topk", k=k)
    b = (_rowwise(panel, TopKLongOnly(k, "equal"))
         .reindex(columns=a.columns).fillna(0.0))
    assert np.allclose(a.values, b.values, atol=1e-15)


# ===========================================================================
# 3) 边界与幂等
# ===========================================================================
def test_empty_section_returns_empty_not_all():
    """空截面返回空权重（旧实现 ``index[-0:]`` 会返回全部索引 → inf 权重）。"""
    empty = pd.Series(dtype=float)
    assert TopKLongOnly(k=5).get_weights(empty).empty
    assert TopKLongOnly(k=5).get_weights(pd.Series([np.nan, np.nan])).empty
    assert TopFracLongOnly(0.2).get_weights(empty).empty


def test_repeated_calls_are_identical():
    """同一输入重复调用结果逐位一致（可复现性）。"""
    vals = pd.Series(1.0, index=_codes())
    s = TopFracLongOnly(frac=0.20)
    first = s.get_weights(vals)
    for _ in range(5):
        assert s.get_weights(vals).equals(first)


def test_buffered_is_deterministic_on_ties():
    """``BufferedTopFracLongOnly`` 一直是确定的（内部已用 ``method="first"``）。"""
    idx = pd.date_range("2024-01-01", periods=3, freq="B")
    panel = pd.DataFrame(1.0, index=idx, columns=_codes())

    def run() -> pd.DataFrame:
        s = BufferedTopFracLongOnly(frac_entry=0.2, frac_exit=0.4)
        return pd.concat([s.get_weights(r) for _, r in panel.iterrows()],
                         axis=1).T.fillna(0.0)

    assert run().equals(run())


# ===========================================================================
# 4) 静态守卫：不得再对原始因子值用不稳定的 sort_values()
# ===========================================================================
def test_no_unstable_sort_on_raw_values():
    src = (Path(__file__).resolve().parents[2] / "strategy" / "cross_section.py"
           ).read_text(encoding="utf-8")
    assert "vals.sort_values()" not in src, (
        "top-k 选取不得再对原始因子值调用 sort_values()（quicksort 不稳定）；"
        "请走 _top_k_indices / _bottom_k_indices"
    )
