"""alla_daily_rank 每日排名脚本的核心纯函数单测（不依赖全A数据缓存）。"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest


def test_tail_n_days():
    from scripts.pipelines.alla_daily_rank import HORIZON, TAIL_BUFFER, WARMUP, tail_n_days
    assert tail_n_days(500) == 500 + WARMUP + HORIZON + TAIL_BUFFER
    assert tail_n_days(750) - tail_n_days(500) == 250


def test_preprocess_panel():
    from scripts.pipelines.alla_daily_rank import preprocess_panel
    idx = pd.bdate_range("2024-01-01", periods=3)
    p = pd.DataFrame({"a": [1.0, 1.0, np.inf], "b": [2.0, 4.0, -np.inf],
                      "c": [3.0, 3.0, 3.0]}, index=idx)
    out = preprocess_panel(p)
    assert out.dtypes.unique()[0] == np.float32
    # inf → NaN；第3行剩余唯一有效值 c 的截面 std 退化 → 整行 NaN（截面=行向）
    assert np.isnan(out.loc[idx[2], "a"]) and np.isnan(out.loc[idx[2], "b"])
    assert np.isnan(out.loc[idx[2], "c"])
    # 第1行 [1,2,3] 截面 zscore：b = (2-2)/1 = 0
    assert out.loc[idx[0], "b"] == pytest.approx(0.0, abs=1e-6)


def test_load_selection_exact_and_fallback(tmp_path):
    from scripts.pipelines.alla_daily_rank import load_selection
    names = ["alpha158_KLEN", "bp"]
    (tmp_path / "y2026__h1.json").write_text(
        json.dumps(names), encoding="utf-8")
    got, year = load_selection(pd.Timestamp("2026-09-04"), tmp_path)
    assert got == names and year == 2026
    # 跨年缺失 → 回退最近年份
    got, year = load_selection(pd.Timestamp("2027-03-02"), tmp_path)
    assert got == names and year == 2026
    # 无任何文件 → 报错
    with pytest.raises(FileNotFoundError):
        load_selection(pd.Timestamp("2027-03-02"), tmp_path / "empty")


def test_load_selection_horizon_and_exclude(tmp_path):
    """h1/h5 各读各自清单；exclude 是**硬剔除**（不轮转回填），空清单报错。"""
    from scripts.pipelines.alla_daily_rank import load_selection
    (tmp_path / "y2026__h1.json").write_text(
        json.dumps(["alpha158_KLEN", "limit_pos", "bp"]), encoding="utf-8")
    (tmp_path / "y2026__h5.json").write_text(
        json.dumps(["alpha158_KLEN", "bp"]), encoding="utf-8")

    # 默认读 h1 全量；显式 horizon=5 读 h5 清单（两者独立）
    got1, _ = load_selection(pd.Timestamp("2026-09-04"), tmp_path)
    assert got1 == ["alpha158_KLEN", "limit_pos", "bp"]
    got5, _ = load_selection(pd.Timestamp("2026-09-04"), tmp_path, horizon=5)
    assert got5 == ["alpha158_KLEN", "bp"]

    # exclude 硬剔除：命中即移除，顺序保持
    got_ex, _ = load_selection(pd.Timestamp("2026-09-04"), tmp_path,
                               exclude=("limit_pos",))
    assert got_ex == ["alpha158_KLEN", "bp"]
    # 名单里没有的名字 = 空操作（跨 horizon 名单本就不同，不告警）
    got_noop, _ = load_selection(pd.Timestamp("2026-09-04"), tmp_path,
                                 horizon=5, exclude=("limit_pos",))
    assert got_noop == ["alpha158_KLEN", "bp"]
    # 默认 exclude=() → 与不传等价（零回归）
    got_none, _ = load_selection(pd.Timestamp("2026-09-04"), tmp_path,
                                 exclude=())
    assert got_none == got1
    # 全部被剔除 → 明确报错，不静默返回空清单
    with pytest.raises(ValueError, match="清单为空"):
        load_selection(pd.Timestamp("2026-09-04"), tmp_path,
                       exclude=("alpha158_KLEN", "limit_pos", "bp"))


def test_rank_average_matches_experiment():
    """单日秩平均必须与实验侧 `rolling_grid_alla::_rank_average` 同口径。

    生产链不能跨模块 import 私有名（tests/test_layering 拦截），故各写一份实现；
    本测试用随机面板在**单日**情形上逐位比对两边输出，防口径漂移。
    只覆盖主路径（交集 >= 30 只）：真实单日截面 5000 只，实验侧 `len(ok) < 30`
    的退化分支在生产链不可达，刻意不镜像（那份实现是"禁止凑数"的兜底）。
    """
    import importlib
    rg = importlib.import_module("scripts.pipelines.rolling_grid_alla")
    from scripts.pipelines.alla_daily_rank import _rank_average_single_day

    rng = np.random.default_rng(0)
    d = pd.Timestamp("2026-09-04")
    codes = [f"c{i:03d}" for i in range(120)]
    a = pd.DataFrame(rng.normal(size=(1, 120)), index=[d], columns=codes)
    b = pd.DataFrame(rng.normal(size=(1, 120)), index=[d], columns=codes)
    # 故意造缺失：a 缺 3 只、b 缺另 2 只 → 交集口径须一致
    a.iloc[0, :3] = np.nan
    b.iloc[0, 4:6] = np.nan

    got = _rank_average_single_day([a, b])
    exp = rg._rank_average([a, b]).loc[d]
    pd.testing.assert_series_equal(got, exp.astype(np.float32), check_names=False)

    # 仅一个面板 < min_panels=2 → 全 NaN（不做单模型退化）
    only = _rank_average_single_day([a])
    assert only.isna().all() and isinstance(only, pd.Series)
    assert len(only) == 120


def test_rank_average_weighted():
    """加权秩平均（--h1-weight，v1w2-cheap）：等权时与均值路径一致、权重语义正确。

    语义（与实验侧 ``cheap_lever_revalidate_920::_wrank_avg`` 同口径）：交集内
    ``Σw_k·r_k / Σw_k``。三断言：① 等权 weights=[0.5,0.5] 与缺省均值逐位相同；
    ② w=[1,0] 退化为面板 a 的秩；③ 手工算的加权值逐位吻合（含 NaN 掩码）。
    """
    from scripts.pipelines.alla_daily_rank import _rank_average_single_day

    rng = np.random.default_rng(1)
    d = pd.Timestamp("2026-09-04")
    codes = [f"c{i:03d}" for i in range(60)]
    a = pd.DataFrame(rng.normal(size=(1, 60)), index=[d], columns=codes)
    b = pd.DataFrame(rng.normal(size=(1, 60)), index=[d], columns=codes)
    a.iloc[0, :2] = np.nan          # 交集 = 除前 2 只外
    b.iloc[0, 5:7] = np.nan

    # ① 等权路径逐位 == 缺省均值
    pd.testing.assert_series_equal(
        _rank_average_single_day([a, b], weights=[0.5, 0.5]),
        _rank_average_single_day([a, b]), check_names=False)

    # ② w=[1,0]：纯 a 的截面秩
    got = _rank_average_single_day([a, b], weights=[1.0, 0.0])
    exp = a.iloc[0].rank(pct=True)
    inter = a.iloc[0].notna() & b.iloc[0].notna()
    pd.testing.assert_series_equal(
        got, exp.where(inter).astype(np.float32), check_names=False)

    # ③ 手工加权（0.25/0.75）逐位吻合
    w = (0.25, 0.75)
    ra, rb = a.iloc[0].rank(pct=True), b.iloc[0].rank(pct=True)
    exp = (w[0] * ra + w[1] * rb).astype(np.float32)
    got = _rank_average_single_day([a, b], weights=list(w))
    pd.testing.assert_series_equal(got, exp, check_names=False)


def _make_status(parquet_path: Path, predict_date: pd.Timestamp):
    codes = ["c0", "c1", "c2", "c3", "c4", "c5"]
    raw_close = pd.Series([10.0, 11.0, 12.0, 13.0, 14.0, 15.0], index=codes)
    rows = [
        # c0 正常；c1 停牌；c2 ST；c3 收盘=涨停价（封板）；c4 收盘<涨停价（未封）；
        # c5 收盘=跌停价（封板）
        dict(date=predict_date, code="c0", is_suspended=False, is_st=False,
             high_limited=None, low_limited=None),
        dict(date=predict_date, code="c1", is_suspended=True, is_st=False,
             high_limited=None, low_limited=None),
        dict(date=predict_date, code="c2", is_suspended=False, is_st=True,
             high_limited=None, low_limited=None),
        dict(date=predict_date, code="c3", is_suspended=False, is_st=False,
             high_limited=10.0, low_limited=8.0),
        dict(date=predict_date, code="c4", is_suspended=False, is_st=False,
             high_limited=15.0, low_limited=12.0),
        dict(date=predict_date, code="c5", is_suspended=False, is_st=False,
             high_limited=16.0, low_limited=14.0),
    ]
    st = pd.DataFrame(rows)
    st["date"] = pd.to_datetime(st["date"])
    st = st.set_index(["date", "code"])
    st.to_parquet(parquet_path)
    close_raw = pd.DataFrame([raw_close], index=[predict_date])
    return close_raw, codes


def test_signal_day_tradable(tmp_path):
    from scripts.pipelines.alla_daily_rank import signal_day_tradable
    d = pd.Timestamp("2026-09-04")
    cache = tmp_path / "cache"
    cache.mkdir()
    close_raw, codes = _make_status(cache / "history_stock_status.parquet", d)

    mask = signal_day_tradable(close_raw, d, cache_root=str(cache))
    assert mask["c0"] and mask["c4"]              # 正常 / 未触涨停价
    assert not mask["c1"] and not mask["c2"]      # 停牌 / ST
    assert not mask["c3"]                         # 收盘 == 涨停价（封板）
    assert mask["c5"]                             # raw=15 在 lo=14 之上，未封跌停

    # 状态表缺失 → 全可交易
    mask2 = signal_day_tradable(close_raw, d, cache_root=str(tmp_path / "none"))
    assert mask2.all()

    # 状态表存在但预测日无行 → 降级日线推断（行情有该日则推断，见 fallback 测试）；
    # 行情也无该日（降级不可用）→ **停牌与 ST 沿用最近可得值**（2026-11-10 事故口径：
    # 二者是持续状态，直接 fillna(False) 等于把 ST/停牌整批放行），其余放行。
    cache2 = tmp_path / "cache2"
    cache2.mkdir()
    _make_status(cache2 / "history_stock_status.parquet", d)
    idx = pd.MultiIndex.from_product(
        [pd.to_datetime(["2026-09-03", "2026-09-04"]), ["c0"]],
        names=["date", "code"])
    pd.DataFrame({"close": [10.0, 10.0], "volume": [1e6, 1e6]},
                 index=idx).to_parquet(cache2 / "daily_all_a.parquet")
    mask3 = signal_day_tradable(close_raw, d + pd.Timedelta(days=1),
                                cache_root=str(cache2))
    assert not mask3["c1"], "断更后应沿用最近可得的停牌状态"
    assert not mask3["c2"], "断更后应沿用最近可得的 ST 状态"
    assert mask3[["c0", "c3", "c4", "c5"]].all(), "无状态记录的股票放行（不臆造风险）"


def test_build_ranking():
    from scripts.pipelines.alla_daily_rank import build_ranking
    codes = [f"c{i}" for i in range(10)]
    scores = pd.Series(np.arange(10.0), index=codes)        # c9 最高
    tradable = pd.Series([i % 3 != 0 for i in range(10)], index=codes)
    ranking, picks = build_ranking(scores, tradable, frac=0.2)

    assert list(ranking.index[:3]) == ["c9", "c8", "c7"]
    assert ranking["rank"].iloc[0] == 1
    assert ranking["score"].is_monotonic_decreasing
    k = max(1, int(round(10 * 0.2)))
    assert ranking["top_frac"].sum() == k == 2
    assert ranking.loc["c9", "pct_rank"] == pytest.approx(1.0)
    # picks = top_frac ∧ tradable；等权
    assert set(picks.index) <= set(ranking.index[ranking["top_frac"]])
    assert all(tradable[c] for c in picks.index)
    if len(picks):
        assert np.allclose(picks["weight"], 1.0 / len(picks))
    # NaN 分数剔除
    scores2 = scores.copy()
    scores2["c9"] = np.nan
    ranking2, _ = build_ranking(scores2, tradable, frac=0.2)
    assert "c9" not in ranking2.index and len(ranking2) == 9


def test_build_deliverable():
    """可交付组合：可交易 TopN 等权；k<=0 不产；不足 k 时全取。"""
    from scripts.pipelines.alla_daily_rank import build_deliverable
    codes = [f"c{i}" for i in range(10)]
    scores = pd.Series(np.arange(10.0, 0, -1), index=codes)   # c0 最高
    ranking = pd.DataFrame({
        "score": scores,
        # c1 / c9 不可交易
        "tradable": [True, False, True, True, True, True, True, True, True, False],
    }, index=codes)

    out = build_deliverable(ranking, 3)
    # 不可交易的 c1 被跳过且不占名额 → c0, c2, c3
    assert list(out.index) == ["c0", "c2", "c3"]
    assert np.allclose(out["weight"], 1.0 / 3)
    # k<=0 → 空表（= 不生成该产物），且负数不越界
    assert build_deliverable(ranking, 0).empty
    assert build_deliverable(ranking, -1).empty
    # k 超过可交易只数 → 全取（8 只）
    assert len(build_deliverable(ranking, 100)) == 8
    # 无 tradable 列 → 退化为按分数取前 k
    assert list(build_deliverable(ranking[["score"]], 2).index) == ["c0", "c1"]


def test_build_ranking_annotations():
    """两级行业标注（industry_series 产物）+ 旧 Series 口径兼容。"""
    from scripts.pipelines.alla_daily_rank import build_ranking
    codes = ["c0", "c1", "c2", "c3"]
    scores = pd.Series([4.0, 3.0, 2.0, 1.0], index=codes)
    tradable = pd.Series(True, index=codes)
    names = pd.Series({"c0": "贵州茅台", "c1": "宁德时代", "c3": "中国平安"})
    industry = pd.DataFrame({
        "industry_l2": pd.Series({"c0": "白酒Ⅱ", "c1": "电池", "c2": "半导体"}),
        "industry_l1": pd.Series({"c0": "食品饮料", "c1": "电力设备", "c2": "电子"}),
    })

    ranking, picks = build_ranking(scores, tradable, frac=0.5,
                                   names=names, industry=industry)
    # 名称列：缺失的 c2 填空串
    assert ranking.loc["c0", "name"] == "贵州茅台"
    assert ranking.loc["c2", "name"] == ""
    # 二级列：缺失 → "二级未知"（与一级的 "未知" 区分）；一级列：缺失 → "未知"
    assert ranking.loc["c3", "industry_l2"] == "二级未知"
    assert ranking.loc["c3", "industry_l1"] == "未知"
    assert ranking.loc["c2", "industry_l2"] == "半导体"
    assert ranking.loc["c2", "industry_l1"] == "电子"
    # 列顺序：rank/name 在最前，二级先于一级
    assert list(ranking.columns[:4]) == ["rank", "name", "industry_l2", "industry_l1"]
    assert {"name", "industry_l2", "industry_l1"} <= set(picks.columns)
    # 旧口径兼容：传 Series → 落为 industry_l1，二级列空串
    legacy = pd.Series({"c0": "食品饮料", "c1": "电力设备"})
    ranking_legacy, _ = build_ranking(scores, tradable, frac=0.5,
                                      names=names, industry=legacy)
    assert ranking_legacy.loc["c0", "industry_l1"] == "食品饮料"
    assert (ranking_legacy["industry_l2"] == "").all()
    # 不传标注 → 无对应列
    ranking2, _ = build_ranking(scores, tradable, frac=0.5)
    assert "name" not in ranking2.columns
    assert "industry_l1" not in ranking2.columns
    assert "industry_l2" not in ranking2.columns


def test_glossary_covers_sealed_and_alpha158_price():
    """limit_pos 与 Alpha158 价格相对族必须有释义（报告层不再显示「未收录释义」）。"""
    from scripts.pipelines.alla_daily_rank import lookup_glossary
    for name in ("limit_pos", "alpha158_LOW0", "alpha158_OPEN0",
                 "alpha158_HIGH0", "alpha158_VWAP0"):
        cn, desc = lookup_glossary(name)
        assert cn != name, f"{name} 缺中文名"
        assert desc != "未收录释义", f"{name} 缺释义"
    # 未收录的仍走兜底，不被通配误伤
    assert lookup_glossary("no_such_factor_xyz") == ("no_such_factor_xyz", "未收录释义")


def test_build_ranking_flag_column():
    """flag 列：不可交易行标中文标记；列序前三不变，picks 语义不变。"""
    from scripts.pipelines.alla_daily_rank import build_ranking
    codes = ["c0", "c1", "c2"]
    scores = pd.Series([3.0, 2.0, 1.0], index=codes)
    tradable = pd.Series([False, True, True], index=codes)
    ranking, picks = build_ranking(scores, tradable, frac=1.0)

    assert ranking["flag"].tolist() == ["不可交易", "", ""]
    assert ranking.columns[-1] == "flag"
    assert list(ranking.columns[:3]) == ["rank", "score", "pct_rank"]
    # picks 只含可交易者，其 flag 全为空
    assert set(picks.index) == {"c1", "c2"}
    assert (picks["flag"] == "").all()


def test_industry_series():
    """返回两级 DataFrame；无二级输入时二级列空串（下游落 "二级未知"）。"""
    from scripts.pipelines.alla_daily_rank import industry_series
    d = pd.Timestamp("2026-09-04")
    panel = pd.DataFrame(
        {"c0": ["801120"], "c1": ["801760"], "c2": [np.nan]},
        index=pd.DatetimeIndex([d]))
    name_map = pd.Series({"801120": "食品饮料", "801760": "电力设备"})
    got = industry_series(panel, d, name_map)
    assert list(got.columns) == ["industry_l1", "industry_l2"]
    assert got.loc["c0", "industry_l1"] == "食品饮料"
    assert got.loc["c1", "industry_l1"] == "电力设备"
    # 无二级面板 → 二级列统一空串
    assert (got["industry_l2"] == "").all()
    # 无行业归属的股票不出现在返回中（下游 reindex 后落为 NaN → "未知"）
    assert "c2" not in got.index
    # 缺名表 → 回退行业代码
    got2 = industry_series(panel, d, pd.Series(dtype=object))
    assert got2.loc["c0", "industry_l1"] == "801120"
    # 带二级面板 → 二级列填中文名
    panel_l2 = pd.DataFrame({"c0": ["801121"], "c1": ["801761"]},
                            index=pd.DatetimeIndex([d]))
    got3 = industry_series(panel, d, name_map, panel_l2=panel_l2,
                           name_map_l2=pd.Series({"801121": "白酒Ⅱ"}))
    assert got3.loc["c0", "industry_l2"] == "白酒Ⅱ"
    # 名表缺该二级代码 → 回退代码
    assert got3.loc["c1", "industry_l2"] == "801761"
    # 空面板 / 非预测日 → 空
    assert industry_series(None, d, name_map).empty
    assert industry_series(panel, d + pd.Timedelta(days=1), name_map).empty


def test_build_industry_table():
    """按申万**二级**聚合，附一级归属列（组内众数）。"""
    from scripts.pipelines.alla_daily_rank import build_industry_table
    codes = ["c0", "c1", "c2", "c3", "c4"]
    ranking = pd.DataFrame({
        "rank": range(1, 6),
        "name": ["龙头A", "龙头B", "", "", ""],
        "industry_l2": ["白酒Ⅱ", "白酒Ⅱ", "半导体", "半导体", "半导体"],
        "industry_l1": ["食品饮料", "食品饮料", "电子", "电子", "电子"],
        "score": [3.0, 1.0, 0.5, 0.0, -0.5],
        "pct_rank": [1.0, 0.8, 0.6, 0.4, 0.2],
        "top_frac": [True, False, True, False, False],
    }, index=codes)

    out = build_industry_table(ranking)
    # 按 mean_score 降序：白酒Ⅱ mean=2.0 > 半导体 mean=0.0
    assert list(out.index) == ["白酒Ⅱ", "半导体"]
    assert list(out["rank"]) == [1, 2]
    assert list(out["industry_l1"]) == ["食品饮料", "电子"]
    assert out.loc["白酒Ⅱ", "n_stocks"] == 2
    assert out.loc["白酒Ⅱ", "mean_score"] == pytest.approx(2.0)
    assert out.loc["半导体", "top_frac_share"] == pytest.approx(1 / 3, abs=5e-5)
    # top_stock = 行业内全A排名最高的成员（带名称时 "code 名称"）
    assert out.loc["白酒Ⅱ", "top_stock"] == "c0 龙头A"
    assert out.loc["半导体", "top_stock"] == "c2"
    # 无二级列 → 全部并入"未知"一行
    out2 = build_industry_table(ranking.drop(columns=["industry_l2"]))
    assert list(out2.index) == ["未知"] and out2.loc["未知", "n_stocks"] == 5


def test_build_industry_table_l1():
    """一级行业上卷：同口径聚合 + 可交易口径两列 + 缺列时的退化。"""
    from scripts.pipelines.alla_daily_rank import build_industry_table_l1
    codes = ["c0", "c1", "c2", "c3", "c4"]
    ranking = pd.DataFrame({
        "rank": range(1, 6),
        "name": ["龙头A", "龙头B", "", "", ""],
        "industry_l2": ["白酒Ⅱ", "白酒Ⅱ", "半导体", "半导体", "半导体"],
        "industry_l1": ["食品饮料", "食品饮料", "电子", "电子", "电子"],
        "score": [3.0, 1.0, 0.5, 0.0, -0.5],
        "pct_rank": [1.0, 0.8, 0.6, 0.4, 0.2],
        "top_frac": [True, True, True, False, False],
        "tradable": [False, True, True, True, True],
    }, index=codes)

    out = build_industry_table_l1(ranking)
    # mean_score：食品饮料 (3.0+1.0)/2 = 2.0 > 电子 0.0
    assert list(out.index) == ["食品饮料", "电子"]
    assert list(out["rank"]) == [1, 2]
    assert out.loc["食品饮料", "n_stocks"] == 2
    assert out.loc["食品饮料", "mean_score"] == pytest.approx(2.0)
    assert out.loc["电子", "top_frac_share"] == pytest.approx(1 / 3, abs=5e-5)
    # top_stock = 全池第一（c0 不可交易仍可入选）；可交易龙头跳过 c0 取 c1
    assert out.loc["食品饮料", "top_stock"] == "c0 龙头A"
    assert out.loc["食品饮料", "top_stock_tradable"] == "c1 龙头B"
    # picks 口径 = top_frac & tradable：c0 被 tradable 剔，只剩 c1
    assert out.loc["食品饮料", "n_picks"] == 1
    assert out.loc["电子", "n_picks"] == 1
    assert out.loc["食品饮料", "pick_share"] == pytest.approx(0.5)
    # 缺 tradable 列 → 不臆造可交易性（n_picks=0、可交易龙头为空）
    out2 = build_industry_table_l1(ranking.drop(columns=["tradable"]))
    assert list(out2["n_picks"]) == [0, 0]
    assert list(out2["top_stock_tradable"]) == ["", ""]
    # 缺 industry_l1 列 → 全部并入"未知"一行
    out3 = build_industry_table_l1(ranking.drop(columns=["industry_l1"]))
    assert list(out3.index) == ["未知"] and out3.loc["未知", "n_stocks"] == 5
    # CSV 回读场景：index 退化为 RangeIndex、code 落到列里 → 仍须用 code 而非名次
    from_csv = ranking.copy()
    from_csv.insert(0, "code", from_csv.index)
    from_csv.index = pd.RangeIndex(len(from_csv))
    out4 = build_industry_table_l1(from_csv)
    assert out4.loc["食品饮料", "top_stock"] == "c0 龙头A"
    assert out4.loc["电子", "top_stock"] == "c2"


def test_write_outputs_industry_merged(tmp_path):
    """行业表合并单文件（level 列区分 L1/L2），不再单列 l1 文件（2026-10-09 精简）。"""
    from scripts.pipelines.alla_daily_rank import merge_industry_tables, write_outputs
    d = pd.Timestamp("2026-09-04")
    ranking = pd.DataFrame({
        "rank": [1, 2], "name": ["贵州茅台", "宁德时代"],
        "industry_l2": ["白酒Ⅱ", "电池"], "industry_l1": ["食品饮料", "电力设备"],
        "score": [3.0, 1.0], "pct_rank": [1.0, 0.9],
        "top_frac": [True, True], "tradable": [True, True],
    }, index=["c0", "c1"])
    l2 = pd.DataFrame({"rank": [1], "n_stocks": [1], "mean_score": [3.0]}, index=["白酒Ⅱ"])
    l1 = pd.DataFrame({"rank": [1], "n_stocks": [1], "mean_score": [3.0]}, index=["食品饮料"])
    merged = merge_industry_tables(l2, l1)
    paths = write_outputs(ranking, ranking.copy(), d, {"n_scored": 2},
                          industry_table=merged, out_dir=tmp_path)
    assert paths["industry"].endswith("industry_rank_20260904.csv")
    # 一级不再单列文件
    assert not (tmp_path / "industry_rank_l1_20260904.csv").exists()
    back = pd.read_csv(tmp_path / "industry_rank_20260904.csv")
    assert back.columns[0] == "industry"
    assert list(back["level"]) == ["L2", "L1"]
    # 不传行业表 → 不产出该键、不落盘（换目录，避免命中上一份产物）
    sub = tmp_path / "no_ind"
    paths2 = write_outputs(ranking, ranking.copy(), d, {}, out_dir=sub)
    assert "industry" not in paths2
    assert not (sub / "industry_rank_20260904.csv").exists()


def test_merge_industry_tables():
    """二级/一级合并：level 列置首、列取并集、对方独有列留空。"""
    from scripts.pipelines.alla_daily_rank import merge_industry_tables
    l2 = pd.DataFrame({"rank": [1, 2], "n_stocks": [3, 5],
                       "industry_l1": ["食品饮料", "电子"]},
                      index=["白酒Ⅱ", "半导体"])
    l1 = pd.DataFrame({"rank": [1, 2], "n_stocks": [3, 5], "n_picks": [1, 2],
                       "pick_share": [0.3, 0.4], "top_stock_tradable": ["a", "b"]},
                      index=["食品饮料", "电子"])
    out = merge_industry_tables(l2, l1)
    assert out.columns[0] == "level"
    assert list(out["level"]) == ["L2", "L2", "L1", "L1"]
    assert list(out.index) == ["白酒Ⅱ", "半导体", "食品饮料", "电子"]
    assert out.index.name == "industry"
    # L2 行无 n_picks（一级独有列留空）；L1 行有
    assert pd.isna(out.loc["白酒Ⅱ", "n_picks"])
    assert out.loc["食品饮料", "n_picks"] == 1
    assert out.loc["白酒Ⅱ", "industry_l1"] == "食品饮料"
    # 空输入 / 单边输入
    assert merge_industry_tables(pd.DataFrame(), pd.DataFrame()).empty
    assert len(merge_industry_tables(l2, pd.DataFrame())) == 2
    assert len(merge_industry_tables(pd.DataFrame(), l1)) == 2


def _mk_daily(tmp_path) -> Path:
    """构造最小 daily_all_a.parquet（主板/创业板/北交所 × 2 日）。"""
    root = tmp_path
    idx = pd.MultiIndex.from_product(
        [pd.to_datetime(["2026-09-04", "2026-09-07"]),
         ["600000.SH", "300001.SZ", "830001.BJ"]],
        names=["date", "code"])
    daily = pd.DataFrame({
        "open":   [10.00, 20.00, 5.00, 11.00, 21.00, 5.00],
        "high":   [10.50, 20.50, 5.10, 11.00, 21.50, 5.00],
        "low":    [9.90, 19.80, 4.95, 11.00, 20.90, 5.00],
        "close":  [10.00, 20.00, 5.00, 11.00, 21.00, 5.00],
        "volume": [1e6, 2e6, 3e6, 5e5, 2e6, 0.0],
    }, index=idx)
    p = root / "daily_all_a.parquet"
    p.parent.mkdir(parents=True, exist_ok=True)
    daily.to_parquet(p)
    return root


def test_limit_from_daily(tmp_path):
    from data.tradability import estimate_limit_from_daily
    root = _mk_daily(tmp_path)
    close_raw = pd.DataFrame({
        "600000.SH": [10.0, 11.0], "300001.SZ": [20.0, 21.0],
        "830001.BJ": [5.0, 5.0]},
        index=pd.to_datetime(["2026-09-04", "2026-09-07"]))
    hi, lo, susp = estimate_limit_from_daily(
        close_raw, pd.Timestamp("2026-09-07"), cache_root=str(root))
    # 主板 ±10% / 创业板 ±20% / 北交所 ±30%
    assert hi["600000.SH"] == 11.00 and hi["300001.SZ"] == 24.00
    assert hi["830001.BJ"] == 6.50 and lo["830001.BJ"] == 3.50
    # 停牌：成交量 0
    assert susp["830001.BJ"] and not susp["600000.SH"]
    # 行情无预测日 → None
    assert estimate_limit_from_daily(close_raw, pd.Timestamp("2026-09-30"),
                                     cache_root=str(root)) is None


def test_signal_day_tradable_fallback(tmp_path):
    """状态表缺预测日 → 降级日线推断：一字板/停牌不可交易，正常股可交易。"""
    from scripts.pipelines.alla_daily_rank import signal_day_tradable
    root = _mk_daily(tmp_path)
    # 状态表只到 09-02（预测日 09-07 缺失 → 触发降级）
    st_idx = pd.MultiIndex.from_product(
        [pd.to_datetime(["2026-09-02"]), ["600000.SH", "300001.SZ"]],
        names=["date", "code"])
    st = pd.DataFrame({
        "pre_close": [10.0, 20.0], "high_limited": [11.0, 24.0],
        "low_limited": [9.0, 16.0], "is_st": [False, False],
        "is_suspended": [False, False]}, index=st_idx)
    st.to_parquet(root / "history_stock_status.parquet")

    close_raw = pd.DataFrame({
        "600000.SH": [10.0, 11.0], "300001.SZ": [20.0, 21.0],
        "830001.BJ": [5.0, 5.0]},
        index=pd.to_datetime(["2026-09-04", "2026-09-07"]))
    tradable = signal_day_tradable(close_raw, pd.Timestamp("2026-09-07"),
                                   cache_root=str(root))
    # 600000 收盘 11.00 = 涨停价 11.00 → 一字封板不可交易
    assert not tradable["600000.SH"]
    # 300001 收盘 21.00 < 24.00 → 可交易
    assert tradable["300001.SZ"]
    # 830001 停牌（volume=0）→ 不可交易
    assert not tradable["830001.BJ"]


def test_write_outputs(tmp_path):
    from scripts.pipelines.alla_daily_rank import write_outputs
    d = pd.Timestamp("2026-09-04")
    ranking = pd.DataFrame({
        "rank": [1, 2], "name": ["贵州茅台", "宁德时代"],
        "industry": ["食品饮料", "电力设备"],
        "score": [3.0, 1.0], "pct_rank": [1.0, 0.9],
        "top_frac": [True, False], "tradable": [True, True],
    }, index=["c0", "c1"])
    picks = ranking[ranking["top_frac"]].copy()
    ind = pd.DataFrame({"rank": [1], "n_stocks": [2], "mean_score": [2.0]},
                       index=["食品饮料"])
    paths = write_outputs(ranking, picks, d, {"n_scored": 2},
                          industry_table=ind, out_dir=tmp_path)

    assert "industry" in paths
    assert (tmp_path / "industry_rank_20260904.csv").exists()
    assert not (tmp_path / "latest_industry_rank.csv").exists()
    # 2026-10-09 精简：latest 机制整体移除，不再写任何 latest 副本
    assert not (tmp_path / "latest_picks.csv").exists()
    # 排名/持仓 CSV 含中文名列（utf-8-sig 回读）
    rk = pd.read_csv(tmp_path / "ranking_20260904.csv", index_col=0)
    assert rk.loc["c0", "name"] == "贵州茅台"
    # 无行业表 → 不产出 industry 键
    paths2 = write_outputs(ranking, picks, d, {}, out_dir=tmp_path)
    assert "industry" not in paths2


def test_write_outputs_deliverable(tmp_path):
    """--deliverable-k 启用时额外产 portfolio_<ds>.csv；默认不产（零回归）。"""
    from scripts.pipelines.alla_daily_rank import write_outputs
    d = pd.Timestamp("2026-09-04")
    ranking = pd.DataFrame({
        "rank": [1, 2], "name": ["贵州茅台", "宁德时代"], "score": [3.0, 1.0],
        "pct_rank": [1.0, 0.9], "top_frac": [True, True], "tradable": [True, False],
    }, index=["c0", "c1"])
    picks = ranking[ranking["top_frac"] & ranking["tradable"]].copy()
    dlv = ranking[ranking["tradable"]].head(1).copy()
    dlv["weight"] = 1.0

    paths = write_outputs(ranking, picks, d, {}, deliverable=dlv, out_dir=tmp_path)
    assert "deliverable" in paths
    fp = tmp_path / "portfolio_20260904.csv"
    assert fp.exists()
    got = pd.read_csv(fp, index_col=0)
    assert list(got.index) == ["c0"]

    # 默认（deliverable=None）→ 不产该键（保持 6 文件零回归）
    paths2 = write_outputs(ranking, picks, d, {}, out_dir=tmp_path)
    assert "deliverable" not in paths2


def test_write_main_locked_raises(tmp_path, monkeypatch):
    """主输出被占用（用户打开着 CSV）→ 明确报错而非静默/半写。"""
    import scripts.pipelines.alla_daily_rank as mod
    d = pd.Timestamp("2026-09-04")
    ranking = pd.DataFrame({
        "rank": [1], "name": ["贵州茅台"], "score": [3.0],
        "pct_rank": [1.0], "top_frac": [True], "tradable": [True],
    }, index=["c0"])
    monkeypatch.setattr(mod, "_write_table", lambda p, df: False)
    with pytest.raises(PermissionError, match="被其他进程占用"):
        mod.write_outputs(ranking, ranking.copy(), d, {}, out_dir=tmp_path)


def test_append_history_idempotent(tmp_path):
    from scripts.pipelines.alla_daily_rank import append_history
    row1 = {"predict_date": "20260904", "n_scored": 5000, "runtime_sec": 100.0}
    row2 = {"predict_date": "20260905", "n_scored": 5010, "runtime_sec": 90.0}
    append_history(row1, out_dir=tmp_path)
    append_history(row2, out_dir=tmp_path)
    df = pd.read_csv(tmp_path / "history.csv", dtype={"predict_date": str})
    assert list(df["predict_date"]) == ["20260904", "20260905"]

    # 同日重跑 → 覆盖不追加
    row1b = {"predict_date": "20260904", "n_scored": 5020, "runtime_sec": 80.0}
    append_history(row1b, out_dir=tmp_path)
    df = pd.read_csv(tmp_path / "history.csv", dtype={"predict_date": str})
    assert list(df["predict_date"]) == ["20260904", "20260905"]
    assert df.loc[df["predict_date"] == "20260904", "n_scored"].iloc[0] == 5020


def test_feature_dispatch_sets():
    """选择文件里的名字必须能被六条路径之一接住（含 2026-09-08 重选后的实际组合）。

    2026-10-09 新增 P5(B5) 族——fundind 定版清单会选到 sue_q / asset_growth_yoy，
    此前未接线会被兜底进基本面路径后 KeyError。
    """
    from scripts.pipelines.alla_daily_rank import (
        _ALPHA_PREFIXES,
        _CONSTRUCTED_KEYS,
        _HOLDER_NUM_KEYS,
        _HOLDER_TOP_KEYS,
        _P5_KEYS,
        _PLEDGE_KEYS,
        compute_features,
    )
    names = ["bp", "sp_ttm", "div_yield", "ep_ttm", "holder_num_yoy",
             "ln_mktcap", "holder_num_chg", "pcf_ttm", "alpha158_KLEN",
             "alpha360_VOLUME48", "altman_zscore", "pledge_ratio",
             "sue_q", "asset_growth_yoy"]
    alpha = [n for n in names if n.startswith(_ALPHA_PREFIXES)]
    holder = [n for n in names if n in (_HOLDER_NUM_KEYS | _HOLDER_TOP_KEYS)]
    pledge = [n for n in names if n in _PLEDGE_KEYS]
    constructed = [n for n in names if n in _CONSTRUCTED_KEYS]
    p5 = [n for n in names if n in _P5_KEYS]
    fund = [n for n in names
            if n not in alpha and n not in holder and n not in pledge
            and n not in constructed and n not in p5]
    assert len(alpha) == 2 and len(holder) == 2 and len(fund) == 6
    assert constructed == ["altman_zscore"] and pledge == ["pledge_ratio"]
    assert p5 == ["sue_q", "asset_growth_yoy"]
    # compute_features 的分派逻辑是纯集合划分，这里静态校验划分无遗漏
    assert set(alpha) | set(holder) | set(fund) | set(pledge) | set(constructed) \
        | set(p5) == set(names)
    # P5 族是 fundind 面板「只剥行业」域的成员，必须与基本面族同域（口径一致）
    from scripts.pipelines.rolling_grid_alla import FUNDAMENTAL_FAMILY_SETS
    assert _P5_KEYS <= FUNDAMENTAL_FAMILY_SETS
    # 防呆：修改分派集合时保持函数签名可导入
    assert callable(compute_features)


def test_glossary_covers_selection_2026():
    """当年选择文件的全部 50 因子都有中文释义（防漏表）。"""
    import json
    from pathlib import Path

    from scripts.pipelines.alla_daily_rank import lookup_glossary
    p = (Path(__file__).resolve().parents[2] / "reports" / "alla_rolling"
         / "selection" / "y2026__h1.json")
    if not p.exists():
        # reports/ 不入库（实验产物），CI 上没有该文件——守卫的是本机漏表，
        # 缺文件时跳过而非失败（与 test_e2e_pipeline / test_investment_report 同惯例）
        pytest.skip("本机无 alla_rolling 当年选择文件")
    names = json.loads(p.read_text(encoding="utf-8"))
    assert len(names) == 50
    missing = [n for n in names if lookup_glossary(n)[1] == "未收录释义"]
    assert not missing, f"缺释义的因子: {missing}"


def test_explain_features():
    from scripts.pipelines.alla_daily_rank import explain_features, factor_family
    imp = pd.Series({"alpha360_VOLUME48": 8.0, "bp": 1.0, "ln_mktcap": 1.0})
    out = explain_features(imp)
    assert list(out["feature"]) == ["alpha360_VOLUME48", "bp", "ln_mktcap"]
    assert list(out["rank"]) == [1, 2, 3]
    # share 归一化到 1，cum_share 递增
    assert out["share"].sum() == pytest.approx(1.0)
    assert list(out["cum_share"]) == [0.8, 0.9, 1.0]
    # 中文名与释义（VOLUME 通配 + 静态表 + 族）
    assert out.loc[0, "name_cn"] == "48日量能回溯"
    assert "成交量" in out.loc[0, "description"]
    assert out.loc[1, "name_cn"] == "账面市值比"
    assert factor_family("bp") == "估值因子" and factor_family("ln_mktcap") == "规模因子"
    assert factor_family("alpha360_VOLUME48") == "量价因子"


def test_explain_stocks():
    from scripts.pipelines.alla_daily_rank import explain_stocks
    codes = ["c0", "c1"]
    contrib = pd.DataFrame({
        "bp": [0.8, -0.2], "alpha158_KLEN": [-0.2, 0.5],
        "alpha360_VOLUME48": [-0.3, 0.1], "bias": [0.0, 0.0]},
        index=codes)
    z_scores = {"bp": pd.Series({"c0": 1.5, "c1": -0.5}),
                "alpha158_KLEN": pd.Series({"c0": 1.0, "c1": -2.0}),
                "alpha360_VOLUME48": pd.Series({"c0": 0.5, "c1": 0.3})}
    ranking = pd.DataFrame({"rank": [1, 2], "name": ["股A", "股B"],
                            "industry_l2": ["白酒Ⅱ", "半导体"],
                            "industry_l1": ["食品饮料", "电子"],
                            "score": [2.0, 1.0]}, index=codes)
    out = explain_stocks(contrib, z_scores, ranking, n_factors=2)
    assert list(out["code"]) == codes
    # c0 主驱动 = |贡献| 最大的 bp(+0.8)，次驱动 VOLUME48(-0.3) 为拖累
    assert out.loc[0, "drv1_feature"] == "bp" and out.loc[0, "drv1_z"] == 1.5
    assert out.loc[0, "drv2_feature"] == "alpha360_VOLUME48"
    assert "主要驱动" in out.loc[0, "summary"] and "拖累" in out.loc[0, "summary"]
    assert "z=+1.50" in out.loc[0, "summary"]
    # c1 主驱动 KLEN(+0.5) 但 z=-2.0 → 低值看多标注
    assert out.loc[1, "drv1_feature"] == "alpha158_KLEN"
    assert out.loc[1, "drv1_name"] == "K线长度"
    assert "低值看多" in out.loc[1, "summary"]
    # 行业两列随排名表带出（二级在前）
    assert list(out["industry_l2"]) == ["白酒Ⅱ", "半导体"]
    assert list(out["industry_l1"]) == ["食品饮料", "电子"]
    # 列集合固定：code + 标注 + 2 组驱动 + summary
    assert list(out.columns) == ["code", "name", "industry_l2", "industry_l1",
                                 "rank", "score",
                                 "drv1_feature", "drv1_name", "drv1_contrib", "drv1_z",
                                 "drv2_feature", "drv2_name", "drv2_contrib", "drv2_z",
                                 "summary"]


def test_compute_market_cap_scale(tmp_path):
    from scripts.pipelines.alla_daily_rank import compute_market_cap

    idx = pd.date_range("2026-09-04", periods=2)
    codes = ["600001.SH", "600002.SH"]
    close_raw = pd.DataFrame([[10.0, 20.0], [10.0, 20.0]], idx, codes)
    # TOT_SHARE=10 亿股（balance 表，ann_date 前向填充）→ 市值 = 10 × 10 = 100 亿
    balance = pd.DataFrame({
        "code": ["600001.SH", "600002.SH"],
        "ann_date": [pd.Timestamp("2026-03-31")] * 2,
        "report_period": [pd.Timestamp("2025-12-31")] * 2,
        "TOT_SHARE": [1e9, 1e9],
    })
    tables = {"income": pd.DataFrame(), "balance": balance,
              "cashflow": pd.DataFrame(), "equity": pd.DataFrame(),
              "dividend": pd.DataFrame()}
    cap = compute_market_cap(close_raw, tables)
    assert list(cap.index) == list(idx)
    assert list(cap.columns) == codes
    assert cap.iloc[0, 0] == pytest.approx(100.0)   # 10元 × 10亿股 / 1e8
    assert cap.iloc[0, 1] == pytest.approx(200.0)   # 20元 × 10亿股 / 1e8


def test_preproc_switch_zero_regression():
    """面板变换钩子：默认（未设）== 旧 zscore 口径；设置后生效；清除后逐位回归。

    对应「消融开关必须零回归」：不传参 == 旧行为一字不差。
    """
    from scripts.pipelines.alla_daily_rank import preprocess_panel, set_panel_transform
    idx = pd.bdate_range("2024-01-01", periods=3)
    p = pd.DataFrame({"a": [1.0, 2.0, 3.0], "b": [2.0, 4.0, 6.0],
                      "c": [3.0, 3.0, 3.0]}, index=idx)
    base = preprocess_panel(p)
    try:
        set_panel_transform(lambda x: x * 0.0 + 7.0)
        assert (preprocess_panel(p) == 7.0).all().all()
    finally:
        set_panel_transform(None)
    pd.testing.assert_frame_equal(preprocess_panel(p), base)


def test_ortho_transform_matches_preprocess_factor():
    """make_ortho_transform 与 panels_neu 构建口径（build_alla_factor_neutralized）逐位一致。"""
    from factor.preprocessing import preprocess_factor
    from scripts.pipelines.alla_daily_rank import make_ortho_transform

    idx = pd.bdate_range("2024-01-01", periods=4)
    cols = [f"s{i}" for i in range(12)]
    rng = np.random.default_rng(0)
    p = pd.DataFrame(rng.normal(size=(4, 12)), index=idx, columns=cols)
    mc = pd.DataFrame(rng.uniform(1e8, 1e11, size=(4, 12)), index=idx,
                      columns=cols)
    ind = pd.DataFrame(
        rng.choice(["801010.SI", "801080.SI"], size=(4, 12)), index=idx,
        columns=cols)

    p32 = p.astype(np.float32).replace([np.inf, -np.inf], np.nan)
    want = preprocess_factor(p32, market_cap_panel=mc, industry_panel=ind)
    want = (want.replace([np.inf, -np.inf], np.nan).astype(np.float32)
            .clip(-10.0, 10.0))
    got = make_ortho_transform(mc, ind)(p)
    pd.testing.assert_frame_equal(got, want)
    assert got.dtypes.unique()[0] == np.float32
    # 中性化确实动了值（否则等于没接上）
    assert not np.allclose(got.to_numpy(), p32.to_numpy(), equal_nan=True)


def test_ortho_fundind_transform_matches_builder():
    """E5 fundind 变换：族内只剥行业、族外与标准 ortho 逐位一致。

    族内分支须与 scripts/builders/build_alla_factor_neutralized_fundind::_process_one
    的 ``preprocess_factor(p, industry_panel=ind)``（不传市值面板）同口径。
    """
    from factor.preprocessing import preprocess_factor
    from scripts.pipelines.alla_daily_rank import (
        make_ortho_fundind_transform,
        make_ortho_transform,
    )

    idx = pd.bdate_range("2024-01-01", periods=5)
    cols = [f"s{i}" for i in range(12)]
    rng = np.random.default_rng(7)
    size = rng.normal(size=(5, 12))
    p = size * 3.0 + rng.normal(size=(5, 12))      # 明确带市值载荷
    p = pd.DataFrame(p, index=idx, columns=cols)
    mc = pd.DataFrame(np.exp(size) * 1e9, index=idx, columns=cols)
    ind = pd.DataFrame(rng.choice(["801010.SI", "801080.SI"], size=(5, 12)),
                       index=idx, columns=cols)

    tf = make_ortho_fundind_transform(mc, ind, {"fam_x"})
    p32 = p.astype(np.float32).replace([np.inf, -np.inf], np.nan)

    want_fam = preprocess_factor(p32, industry_panel=ind)
    want_fam = (want_fam.replace([np.inf, -np.inf], np.nan).astype(np.float32)
                .clip(-10.0, 10.0))
    pd.testing.assert_frame_equal(tf(p, "fam_x"), want_fam)

    # 族外：与标准 ortho（行业 + log 市值）逐位一致
    pd.testing.assert_frame_equal(tf(p, "other_y"),
                                  make_ortho_transform(mc, ind)(p))
    # 两条分支确实不同 —— 否则等于没按族分派（静默退化成标准 ortho）
    assert not np.allclose(tf(p, "fam_x").to_numpy(),
                           tf(p, "other_y").to_numpy(), equal_nan=True)


def test_ortho_transform_tolerates_unaligned_covariates():
    """协变量面板列/日期多于因子面板时自动重对齐（不 IndexingError）。

    实测事故（2026-09-17）：`_base/market_cap` 5801 列 vs 因子面板 5683 列 →
    neutralize 内按行布尔掩码直接崩（Unalignable boolean Series）。
    """
    from scripts.pipelines.alla_daily_rank import make_ortho_transform

    idx = pd.bdate_range("2024-01-01", periods=3)
    cols = [f"s{i}" for i in range(6)]
    extra_cols = cols + ["ghost"]
    rng = np.random.default_rng(1)
    p = pd.DataFrame(rng.normal(size=(3, 6)), index=idx, columns=cols)
    mc = pd.DataFrame(rng.uniform(1e8, 1e11, size=(3, 7)), index=idx,
                      columns=extra_cols)
    ind = pd.DataFrame(rng.choice(["801010.SI"], size=(3, 7)), index=idx,
                       columns=extra_cols)
    out = make_ortho_transform(mc, ind)(p)
    assert list(out.columns) == cols
    assert out.notna().to_numpy().any()


def test_preproc_cli_default_is_ortho():
    """CLI 默认必须是 ortho + ortho 选择目录（2026-09-17 口径切换，防静默回退）。"""
    from scripts.pipelines.alla_daily_rank import (
        DEFAULT_PREPROC,
        ORTHO_SELECTION_DIR,
        SELECTION_DIR,
    )
    assert DEFAULT_PREPROC == "ortho"
    assert SELECTION_DIR != ORTHO_SELECTION_DIR
    assert ORTHO_SELECTION_DIR.name == "selection"
    assert ORTHO_SELECTION_DIR.parent.name == "alla_rolling_ortho"


def test_tradable_labels_default_off():
    """训练标签掩码口径默认关闭（治本项，但要先对照实验，不得静默改变每日榜口径）。"""
    from scripts.pipelines.alla_daily_rank import DEFAULT_TRADABLE_LABELS
    assert DEFAULT_TRADABLE_LABELS is False


def test_train_and_predict_threads_tradable_mask():
    """train_and_predict 须保留 tradable_mask 参数（否则掩码开关会空转）。"""
    import inspect

    from scripts.pipelines.alla_daily_rank import train_and_predict
    sig = inspect.signature(train_and_predict)
    assert "tradable_mask" in sig.parameters
    assert sig.parameters["tradable_mask"].default is None


def test_attach_file_log_with_date_placeholder(tmp_path, monkeypatch):
    """--log-file 支持 {date} 占位、自动建目录、日志确实落盘（失败留痕的保险）。"""
    import logging

    from scripts.pipelines import alla_daily_rank as m

    monkeypatch.setattr(m, "ROOT", tmp_path)
    m.log.setLevel(logging.INFO)  # 生产是全新进程，basicConfig 已设 INFO；pytest 下补上
    p = m.attach_file_log("logs/rank_{date}.log")
    assert p.parent == tmp_path / "logs" and p.name.startswith("rank_")
    assert len(p.name) == len("rank_YYYYMMDD.log")
    m.log.info("hello-file-log")
    try:
        assert "hello-file-log" in p.read_text(encoding="utf-8")
    finally:  # 摘掉本测试挂的文件句柄，避免泄漏到其它用例
        for h in list(m.log.handlers):
            if getattr(h, "baseFilename", None) == str(p):
                m.log.removeHandler(h)
                h.close()


def test_index_features_requires_explicit_out_tag(monkeypatch):
    """--market-features 必须显式配 --out-tag。

    否则带市场特征的榜单会落进生产/预设目录（dingban 预设 out_tag=_defv）——
    与定版口径同目录混淆，属本项目最贵的一类事故（口径错配无痕）。
    """
    from scripts.pipelines import alla_daily_rank as m

    monkeypatch.setattr("sys.argv", ["alla_daily_rank", "--market-features"])
    with pytest.raises(SystemExit):
        m.main()

