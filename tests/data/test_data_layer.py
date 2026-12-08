"""
数据层通路测试
==============

覆盖：config 加载、DataSource 抽象接口、DataCache 增量缓存、
Universe point-in-time 成分股查询。用 MockDataSource 模拟数据，不依赖真实凭证。
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest
from conftest import MockDataSource

from config import Config
from data.cache import DataCache
from data.universe import Universe


def test_config_loads():
    cfg = Config.load()
    assert cfg["datasource"]["type"] in ("amazing_data", "csv")
    assert "begin_date" in cfg["fetch"]


def test_calendar_not_empty(tmp_path: Path, mock_ds):
    cache = DataCache(mock_ds, cache_root=tmp_path)
    cal = cache.get_calendar(20230101, 20240131)
    assert len(cal) > 0
    assert cal[0] >= 20230101
    assert cal[-1] <= 20240131


def test_calendar_end_none_covers_today(tmp_path: Path):
    """end=None 语义 = 覆盖到今天（2026-09-08 修复回归测试）。

    旧行为：end=None 永不回源，本地日历被历史某次显式 end 封顶后，
    所有"更新到最新"的调用永远看不到新交易日。新行为：陈旧日历触发
    回源、结果不泄漏未来交易日、已覆盖今天则不重复回源。
    """
    today = int(pd.Timestamp.now().strftime("%Y%m%d"))
    future = int((pd.Timestamp.now() + pd.Timedelta(days=30))
                 .strftime("%Y%m%d"))

    class _CalDS(MockDataSource):
        def __init__(self):
            super().__init__()
            self.fetches = 0
            self._cal = self._gen_calendar(20220101, future)

        def get_calendar(self, begin: int = 20100101, end: int | None = None):
            self.fetches += 1
            return [d for d in self._cal
                    if d >= begin and (end is None or d <= end)]

    ds = _CalDS()
    # 本地陈旧日历（停在 20240101）
    pd.DataFrame({"date": ds._gen_calendar(20220101, 20240101)}).to_parquet(
        tmp_path / "calendar.parquet")
    cache = DataCache(ds, cache_root=tmp_path)

    cal = cache.get_calendar(20220101)
    assert ds.fetches == 1                 # 陈旧 → 回源
    assert len(cal) > 0 and max(cal) <= today   # 不泄漏未来交易日
    cache.get_calendar(20220101)
    assert ds.fetches == 1                 # 已覆盖今天 → 不再回源


def test_code_info_schema(mock_ds):
    """get_code_info 返回列与基类 docstring 一致（schema 断言，防实现跑偏）。

    基类约定：index=code，列 symbol/status/pre_close/high_limited/low_limited/price_tick。
    Amazing 实现会把 SDK 的 security_status 归一化为 status；Mock 应保持一致。
    """
    df = mock_ds.get_code_info()
    assert list(df.columns) == [
        "symbol", "status", "pre_close", "high_limited", "low_limited", "price_tick",
    ]
    # index 为股票代码
    assert len(df) == len(mock_ds.MOCK_CODES)
    assert set(df.index) == set(mock_ds.MOCK_CODES)
    # 数值列合理：涨停价 >= 昨收 >= 跌停价，最小变动单位 > 0
    assert (df["high_limited"] >= df["pre_close"]).all()
    assert (df["low_limited"] <= df["pre_close"]).all()
    assert (df["price_tick"] > 0).all()


def test_code_info_rename_normalization(tmp_path: Path, mock_ds):
    """Amazing 实现的归一化路径：security_status → status 由 DataCache 落盘后可见。

    用 cache.get_code_info 落盘（Mock 直通），验证列名统一为小写 schema；
    真实 SDK 的 security_status 列由 datasource 层 rename（无法在无 SDK 环境
    直接单测，映射关系见 data/datasource.py 的 get_code_info 实现）。
    """
    cache = DataCache(mock_ds, cache_root=tmp_path)
    df = cache.get_code_info()
    assert "status" in df.columns
    assert "security_status" not in df.columns


def test_hs300_constituent_count(tmp_path: Path, mock_ds):
    cache = DataCache(mock_ds, cache_root=tmp_path)
    uni = Universe(cache)
    codes = uni.get_hs300(20240101)
    assert len(codes) == 50


def test_daily_kline_first_full_fetch(tmp_path: Path, mock_ds):
    cache = DataCache(mock_ds, cache_root=tmp_path)
    uni = Universe(cache)
    codes = uni.get_hs300(20240101)

    kline = cache.get_daily_kline(codes, 20230101, 20240131)
    assert not kline.empty
    assert kline.index.get_level_values("code").nunique() == len(codes)


def test_daily_kline_incremental_update_only_adds_new_rows(tmp_path: Path, mock_ds):
    cache = DataCache(mock_ds, cache_root=tmp_path)
    uni = Universe(cache)
    codes = uni.get_hs300(20240101)

    kline1 = cache.get_daily_kline(codes, 20230101, 20240131)
    n1 = len(kline1)

    # 模拟数据源新增了 20240201 以后的数据
    mock_ds._cal = mock_ds._gen_calendar(20230101, 20240301)
    kline2 = cache.get_daily_kline(codes, 20230101, 20240301)
    n2 = len(kline2)

    assert n2 > n1
    # 增量更新不应重新产生重复的 (date, code) 行
    assert not kline2.index.duplicated().any()


def test_daily_kline_cache_hit_respects_requested_dates(tmp_path: Path, mock_ds):
    cache = DataCache(mock_ds, cache_root=tmp_path)
    codes = Universe(cache).get_hs300(20240101)

    cache.get_daily_kline(codes, 20230101, 20240131)
    result = cache.get_daily_kline(codes, 20230115, 20230120)

    dates = result.index.get_level_values("date")
    assert dates.min() >= pd.Timestamp("2023-01-15")
    assert dates.max() <= pd.Timestamp("2023-01-20")


def test_backward_factor_cached(tmp_path: Path, mock_ds):
    cache = DataCache(mock_ds, cache_root=tmp_path)
    uni = Universe(cache)
    codes = uni.get_hs300(20240101)

    backward = cache.get_backward_factor(codes)
    assert not backward.empty
    assert set(backward.columns) == set(codes)
    assert (cache.root / "backward_factor.parquet").exists()


def test_wide_table_narrow_request_keeps_cached_columns(tmp_path: Path, mock_ds):
    """窄池请求不得丢弃已缓存列：每日增量更新只传当期成分并集，
    若按请求列过滤落盘，历史成员的复权因子列会被永久清掉（幸存者偏差）。"""
    cache = DataCache(mock_ds, cache_root=tmp_path)
    uni = Universe(cache)
    codes = sorted(uni.get_hs300(20240101))

    full = cache.get_backward_factor(codes)
    subset = codes[: len(codes) // 2]
    cache.get_backward_factor(subset)

    cached = pd.read_parquet(cache.root / "backward_factor.parquet")
    assert set(cached.columns) == set(full.columns)

    # 请求列的数据仍以新拉取为准（keep="last" 去重）
    again = cache.get_backward_factor(subset)
    assert set(again.columns) == set(subset)
    assert again.notna().all().all()


@pytest.mark.parametrize(
    "table", ["equity_structure", "dividend", "share_holder", "holder_num", "balance_sheet"]
)
def test_sparse_table_narrow_request_keeps_cached_rows(tmp_path: Path, mock_ds, table: str):
    """窄池请求不得丢弃已缓存行：稀疏事件表（股本结构/分红/股东/财务）按 code
    整表覆盖，若落盘只写本次请求 code 的行，历史成员的事件会被永久清掉
    （幸存者偏差——已退出成分的基本面因子构建拿不到历史公告数据）。"""
    cache = DataCache(mock_ds, cache_root=tmp_path)
    codes = sorted(mock_ds.MOCK_CODES)
    getter = getattr(cache, f"get_{table}")

    full = getter(codes)
    assert not full.empty
    subset = codes[: len(codes) // 2]
    getter(subset)

    cached = pd.read_parquet(cache.root / f"{table}.parquet")
    assert set(cached["code"].unique()) == set(codes)

    # 返回值仍按请求 code 过滤（请求 code 的行以新拉取为准）
    again = getter(subset)
    assert set(again["code"].unique()) == set(subset)


def test_history_stock_status_cached(tmp_path: Path, mock_ds):
    cache = DataCache(mock_ds, cache_root=tmp_path)
    uni = Universe(cache)
    codes = uni.get_hs300(20240101)

    status = cache.get_history_stock_status(codes, 20230101, 20240131)
    assert not status.empty
    assert {"high_limited", "low_limited", "is_suspended"}.issubset(
        status.reset_index().columns
    )
    assert (cache.root / "history_stock_status.parquet").exists()


def test_membership_mask_point_in_time(tmp_path: Path, mock_ds):

    cache = DataCache(mock_ds, cache_root=tmp_path)
    uni = Universe(cache)
    dates = pd.date_range("2023-01-01", "2023-01-10", freq="B")

    mask = uni.get_membership_mask("000300.SH", dates)
    # MockDataSource 的成分股 in_date 是 2023-01-03，之前的日期应全为 False
    before = dates[dates < pd.Timestamp("2023-01-03")]
    after = dates[dates >= pd.Timestamp("2023-01-03")]
    if len(before) > 0:
        assert not mask.loc[before].any().any()
    assert mask.loc[after].all().all()


def test_narrow_fetch_does_not_overwrite_cache(tmp_path: Path, mock_ds):
    """窄区间 + 少量 code 的增量查询不得覆盖丢失缓存里其余 code / 日期。

    回归 P0：早期 _refresh_long_table 把按 (codes, 日期) 过滤后的子集写回
    parquet，一次窄查询会永久销毁其余股票 / 历史日期。
    """
    cache = DataCache(mock_ds, cache_root=tmp_path)
    codes = Universe(cache).get_hs300(20240101)
    cache.get_daily_kline(codes, 20230101, 20240131)
    p = cache.root / "daily_hs300.parquet"
    full_rows = len(pd.read_parquet(p))
    full_codes = set(pd.read_parquet(p).index.get_level_values("code").unique())

    # 扩展数据源后，仅查 2 只票、半个月新区间（触发 fetch + 写盘）
    mock_ds._cal = mock_ds._gen_calendar(20230101, 20240301)
    cache.get_daily_kline(codes[:2], 20240201, 20240215)

    after = pd.read_parquet(p)
    # 其余 code 与历史日期仍在，未被窄查询覆盖
    assert set(after.index.get_level_values("code").unique()) == full_codes
    assert len(after) >= full_rows


def test_build_panel_core(tmp_path: Path, mock_ds):
    """build_panel 返回 (panel, returns)，含基础行情 + 财务 PIT 字段，口径一致。"""
    cache = DataCache(mock_ds, cache_root=tmp_path)
    cfg = {"universe": {"index_code": "000300.SH", "adjust": "backward"}}

    from data.cache_helpers import build_panel
    panel, returns = build_panel(cfg, 20230101, 20231231, cache=cache)

    # 基础行情字段
    for f in ("close", "open", "high", "low", "volume", "amount"):
        assert f in panel, f"缺字段 {f}"
        assert panel[f].shape == panel["close"].shape
    assert panel["close"].index.is_monotonic_increasing
    # 财务 PIT 字段（Mock 的 income 含 OPERA_REV / balance 含 TOTAL_ASSETS）
    assert "OPERA_REV" in panel
    assert "TOTAL_ASSETS" in panel
    assert "TOT_SHARE_EQUITY_EXCL_MIN_INT" in panel
    # returns = close.pct_change().shift(-1)，形状/索引与 close 对齐
    assert returns.shape == panel["close"].shape
    assert returns.index.equals(panel["close"].index)
    assert returns.columns.equals(panel["close"].columns)
    # returns 与"用同一 close 现算的次日收益"逐元素一致（口径不漂移）
    expected = panel["close"].pct_change(fill_method=None).shift(-1)
    pd.testing.assert_frame_equal(returns, expected)
    # 至少存在有效收益（首行因 mask/复权可能为 NaN，不强制）
    assert returns.notna().any().any()


def test_build_panel_market_cap(tmp_path: Path, mock_ds):
    """include_market_cap=True 时 panel 额外含 close_m / market_cap / mask。"""
    cache = DataCache(mock_ds, cache_root=tmp_path)
    cfg = {"universe": {"index_code": "000300.SH", "adjust": "backward"}}

    import numpy as np

    from data.cache_helpers import build_panel

    panel, _ = build_panel(cfg, 20230101, 20231231, cache=cache, include_market_cap=True)

    assert "close_m" in panel
    assert "market_cap" in panel
    assert "mask" in panel
    # close_m 与 close 形状一致；market_cap = TOT_SHARE × close_m，均为正或 NaN
    assert panel["close_m"].shape == panel["close"].shape
    assert panel["market_cap"].shape == panel["close"].shape
    assert panel["mask"].shape == panel["close"].shape
    mc_pos = panel["market_cap"].dropna(how="all")
    # 允许 NaN（未上市 / 缺股本），但**有效值必须为正**：0 或负市值会被下游当作
    # 合法值参与排序，把该股推到市值最小端（2026-12-05 修断言：原写法把 NaN 也
    # 判为 False，与上一行注释「均为正或 NaN」自相矛盾）。
    vals = mc_pos.to_numpy(dtype=float).ravel()
    valid = vals[np.isfinite(vals)]
    assert valid.size and (valid > 0).all()


def test_build_panel_returns_masked(tmp_path: Path, mock_ds):
    """close 已应用 membership mask：成分 in_date(2023-01-03) 前的行情应为 NaN。"""
    cache = DataCache(mock_ds, cache_root=tmp_path)
    cfg = {"universe": {"index_code": "000300.SH", "adjust": "backward"}}

    from data.cache_helpers import build_panel
    panel, _ = build_panel(cfg, 20230101, 20230110, cache=cache)
    close = panel["close"]
    before = close.index[close.index < pd.Timestamp("2023-01-03")]
    after = close.index[close.index >= pd.Timestamp("2023-01-03")]
    if len(before) > 0:
        assert close.loc[before].isna().all().all()
    assert close.loc[after].notna().all().all()


def test_narrow_calendar_query_does_not_truncate(tmp_path: Path, mock_ds):
    """窄区间日历查询不得覆盖丢失已有的完整日历（回归 P0）。"""
    cache = DataCache(mock_ds, cache_root=tmp_path)
    cache.get_calendar(20230101, 20241231)
    p = cache.root / "calendar.parquet"
    full_len = len(pd.read_parquet(p))
    # 窄区间再查一次
    cache.get_calendar(20240101, 20240131)
    assert len(pd.read_parquet(p)) == full_len


# ===========================================================================
# PIT 事件表刷新策略（2026-08-27）：指数成分/行业分类按 refreshed_on 水位回源
# ===========================================================================

class _CountingConstituentDS(MockDataSource):
    """统计成分接口调用次数，可编程返回"新增成员"，用于验证刷新策略。"""

    def __init__(self):
        super().__init__()
        self.constituent_calls = 0
        self.extra_codes: list[str] = []

    def get_index_constituent(self, index_code: str) -> pd.DataFrame:
        self.constituent_calls += 1
        df = super().get_index_constituent(index_code)
        for code in self.extra_codes:
            df = pd.concat([df, pd.DataFrame([{
                "con_code": code, "in_date": "2024-06-03",
                "out_date": pd.NaT, "INDEX_NAME": "沪深300",
            }])], ignore_index=True)
        return df


def _mark_refreshed(cache: DataCache, table: str, days_ago: int) -> None:
    """把表的 refreshed_on 水位拨回到 days_ago 天前。"""
    import datetime as dt
    cache._set_refreshed_on(
        table, (dt.date.today() - dt.timedelta(days=days_ago)).isoformat())


def test_constituent_cache_fresh_no_refetch(tmp_path: Path, mock_ds):
    """水位新鲜（<7 天）时直接读缓存，不访问数据源。"""
    ds = _CountingConstituentDS()
    cache = DataCache(ds, cache_root=tmp_path)
    cache.get_index_constituent("000300.SH")
    assert ds.constituent_calls == 1
    _mark_refreshed(cache, "index_constituent_000300_SH", days_ago=1)
    cache.get_index_constituent("000300.SH")
    assert ds.constituent_calls == 1, "水位新鲜不应回源"


def test_constituent_cache_stale_refetches_and_merges(tmp_path: Path, mock_ds):
    """过期（>=7 天）回源：新成员并入本地表，旧事件保留。"""
    ds = _CountingConstituentDS()
    cache = DataCache(ds, cache_root=tmp_path)
    first = cache.get_index_constituent("000300.SH")
    n_first = len(first)
    _mark_refreshed(cache, "index_constituent_000300_SH", days_ago=10)

    # 数据源出现新纳入成员
    ds.extra_codes = ["600999.SH"]
    merged = cache.get_index_constituent("000300.SH")

    assert ds.constituent_calls == 2
    assert len(merged) == n_first + 1
    assert (merged["con_code"] == "600999.SH").sum() == 1
    # 本地表已合并落盘：再次强制过期重拉也仍含两代事件（只增不删）
    ds.extra_codes = []
    _mark_refreshed(cache, "index_constituent_000300_SH", days_ago=10)
    again = cache.get_index_constituent("000300.SH")
    assert (again["con_code"] == "600999.SH").sum() == 1


def test_constituent_refetch_failure_falls_back_to_local(tmp_path: Path, mock_ds):
    """回源抛错（无凭证/离线）时回退本地缓存而非清空。"""

    class _BrokenAfterFirst(_CountingConstituentDS):
        def get_index_constituent(self, index_code: str) -> pd.DataFrame:
            if self.constituent_calls >= 1:
                raise ConnectionError("SDK 离线")
            return super().get_index_constituent(index_code)

    ds = _BrokenAfterFirst()
    cache = DataCache(ds, cache_root=tmp_path)
    cache.get_index_constituent("000300.SH")
    _mark_refreshed(cache, "index_constituent_000300_SH", days_ago=30)
    fallback = cache.get_index_constituent("000300.SH")
    assert len(fallback) > 0, "回源失败必须回退本地旧表"


def test_constituent_empty_fetch_keeps_local(tmp_path: Path, mock_ds):
    """回源成功但返回空表时保留本地缓存（网络抖动不应清掉历史）。"""

    class _EmptyLater(_CountingConstituentDS):
        def get_index_constituent(self, index_code: str) -> pd.DataFrame:
            if self.constituent_calls >= 1:
                return pd.DataFrame()
            return super().get_index_constituent(index_code)

    ds = _EmptyLater()
    cache = DataCache(ds, cache_root=tmp_path)
    cache.get_index_constituent("000300.SH")
    _mark_refreshed(cache, "index_constituent_000300_SH", days_ago=10)
    kept = cache.get_index_constituent("000300.SH")
    assert len(kept) > 0


def test_constituent_missing_source_raises_when_no_local(tmp_path: Path):
    """本地无缓存且回源失败：应抛错而非静默返回空池（防误判为空成分）。"""

    class _AlwaysBroken(_CountingConstituentDS):
        def get_index_constituent(self, index_code: str) -> pd.DataFrame:
            raise ConnectionError("SDK 离线")

    cache = DataCache(_AlwaysBroken(), cache_root=tmp_path)
    with pytest.raises(ConnectionError):
        cache.get_index_constituent("000300.SH")


def test_industry_classification_same_refresh_policy(tmp_path: Path, mock_ds):
    """行业分类走同一刷新通道：fresh 不回源、过期回源合并不丢旧行业。"""
    calls = {"n": 0}

    class _CountingIndustry(MockDataSource):
        def get_industry_classification(self, level: int = 1) -> pd.DataFrame:
            calls["n"] += 1
            return pd.DataFrame({
                "code": ["600000.SH"],
                "industry_code": [f"L{level}_BANK"],
                "industry_name": ["银行"],
                "level": [level],
                "in_date": ["2023-01-01"],
                "out_date": [pd.NaT],
            })

    ds = _CountingIndustry()
    cache = DataCache(ds, cache_root=tmp_path)
    cache.get_industry_classification(1)
    _mark_refreshed(cache, "industry_classification_level1", days_ago=1)
    cache.get_industry_classification(1)
    assert calls["n"] == 1, "水位新鲜不应回源"

    # 过期 + 数据源多了一个行业 → 合并两行
    class _Multi(_CountingIndustry):
        def get_industry_classification(self, level: int = 1) -> pd.DataFrame:
            df = super().get_industry_classification(level)
            extra = pd.DataFrame([{
                "code": "600001.SH", "industry_code": f"L{level}_REIT",
                "industry_name": "房地产", "level": level,
                "in_date": "2024-07-01", "out_date": pd.NaT,
            }])
            return pd.concat([df, extra], ignore_index=True)

    cache2 = DataCache(_Multi(), cache_root=tmp_path)
    cache2.get_industry_classification(1)
    _mark_refreshed(cache2, "industry_classification_level1", days_ago=10)
    merged = cache2.get_industry_classification(1)
    assert len(merged) == 2


def test_new_ipo_code_does_not_refetch_existing_codes_history(tmp_path: Path):
    """新股上市只应从 begin_date 补拉新代码，不得把全部老代码全量重拉覆写。"""
    calls: list[tuple[list[str], int, int]] = []

    class _SpyKlineDS(MockDataSource):
        def get_daily_kline(self, code_list, begin_date: int, end_date: int) -> pd.DataFrame:
            codes = list(code_list)
            calls.append((codes, begin_date, end_date))
            idx = pd.MultiIndex.from_product(
                [pd.DatetimeIndex([pd.Timestamp(str(begin_date)), pd.Timestamp(str(end_date))]).unique(),
                 codes],
                names=["date", "code"],
            )
            return pd.DataFrame(
                {"open": 10.0, "high": 10.5, "low": 9.5, "close": 10.0,
                 "volume": 1000.0, "amount": 10000.0},
                index=idx,
            )

    ds = _SpyKlineDS()
    cache = DataCache(ds, cache_root=tmp_path)
    old_codes = ["000001.SZ", "000002.SZ"]
    cache.get_daily_kline(old_codes, 20240102, 20240110, pool="all_a")
    calls.clear()

    # 新增一只新股 000003.SZ，日期推进到 20240111
    cache.get_daily_kline(old_codes + ["000003.SZ"], 20240102, 20240111, pool="all_a")
    # 已有代码只拉增量 [20240111, 20240111]，新股才从 20240102 拉
    assert (old_codes, 20240111, 20240111) in calls
    assert (["000003.SZ"], 20240102, 20240111) in calls
    assert all(
        not (set(old_codes) <= set(c) and b == 20240102)
        for c, b, _ in calls
    ), f"不应因新股重拉老代码全历史：{calls}"


def test_merge_membership_events_closes_open_out_date_without_ghost_row():
    """旧缓存 out_date=NaT、新数据同一 (code, industry_code, in_date) 闭合 out_date 时，
    必须替换为闭合行，不能保留旧 NaT 鬼行导致永不退出。"""
    cached = pd.DataFrame([
        {"code": "600000.SH", "industry_code": "L1_BANK", "industry_name": "银行",
         "level": 1, "in_date": "2020-01-01", "out_date": pd.NaT},
        {"code": "600001.SH", "industry_code": "L1_TECH", "industry_name": "科技",
         "level": 1, "in_date": "2020-01-01", "out_date": pd.NaT},
    ])
    new = pd.DataFrame([
        {"code": "600000.SH", "industry_code": "L1_BANK", "industry_name": "银行",
         "level": 1, "in_date": "2020-01-01", "out_date": "2026-12-01"},
        {"code": "600000.SH", "industry_code": "L1_FIN", "industry_name": "非银",
         "level": 1, "in_date": "2026-12-01", "out_date": pd.NaT},
    ])
    merged = DataCache._merge_membership_events(cached, new)
    bank_rows = merged[(merged["code"] == "600000.SH") & (merged["industry_code"] == "L1_BANK")]
    assert len(bank_rows) == 1, "同一入池记录闭合后不得残留旧 NaT 鬼行"
    assert str(bank_rows.iloc[0]["out_date"])[:10] == "2026-12-01"
    # 未出现在 new 的历史代码仍保留
    assert "600001.SH" in set(merged["code"])


def test_wide_table_historical_drift_emits_warning(tmp_path: Path, caplog):
    """宽表全量刷新时若历史重叠区段数值发生变化，必须打出历史变动告警。"""
    import logging

    dates = pd.DatetimeIndex(["2024-01-02", "2024-01-03"])
    step = {"n": 0}

    class _DriftDS(MockDataSource):
        def get_backward_factor(self, code_list) -> pd.DataFrame:
            step["n"] += 1
            val = 1.0 if step["n"] == 1 else 1.25
            return pd.DataFrame({c: [val, val] for c in code_list}, index=dates)

    cache = DataCache(_DriftDS(), cache_root=tmp_path)
    cache.get_backward_factor(["000001.SZ"])
    with caplog.at_level(logging.WARNING, logger="data.cache"):
        cache.get_backward_factor(["000001.SZ"])
    assert any("历史数据变动" in rec.message for rec in caplog.records)


def test_sparse_table_ttl_short_circuits_and_respects_force(tmp_path: Path):
    """稀疏事件表同日重跑命中 refreshed_on 冷却不回源；max_age_days=0 强制回源。"""
    calls = {"div": 0, "holder": 0}

    class _CountingSparseDS(MockDataSource):
        def get_dividend(self, code_list) -> pd.DataFrame:
            calls["div"] += 1
            return pd.DataFrame({"code": list(code_list), "cash": [0.5] * len(code_list)})

        def get_share_holder(self, code_list) -> pd.DataFrame:
            calls["holder"] += 1
            return pd.DataFrame({"code": list(code_list), "top10": [50.0] * len(code_list)})

    cache = DataCache(_CountingSparseDS(), cache_root=tmp_path)
    codes = ["000001.SZ", "000002.SZ"]

    df1 = cache.get_dividend(codes)
    df2 = cache.get_dividend(codes)
    assert len(df1) == 2 and len(df2) == 2
    assert calls["div"] == 1, "同日第二次调用应命中 TTL 冷却跳过回源"

    # max_age_days=0 强制回源
    cache.get_dividend(codes, max_age_days=0)
    assert calls["div"] == 2

    # 股东表 7 天冷却
    cache.get_share_holder(codes)
    cache.get_share_holder(codes)
    assert calls["holder"] == 1
    assert cache.is_fresh("share_holder", max_age_days=7)


def test_update_etf_fund_short_circuits_same_day(tmp_path: Path):
    """ETF 份额/IOPV 同日重跑跳过回源，force=True 强制重拉。"""
    from scripts.ingest.update_etf import update_fund

    calls = {"share": 0, "iopv": 0}

    class _FundDS(MockDataSource):
        def get_fund_share(self, code_list) -> pd.DataFrame:
            calls["share"] += 1
            idx = pd.MultiIndex.from_product(
                [pd.to_datetime(["2026-12-04"]), list(code_list)], names=["date", "code"]
            )
            return pd.DataFrame({"share": [1e8] * len(code_list)}, index=idx)

        def get_fund_iopv(self, code_list) -> pd.DataFrame:
            calls["iopv"] += 1
            idx = pd.MultiIndex.from_product(
                [pd.to_datetime(["2026-12-04"]), list(code_list)], names=["date", "code"]
            )
            return pd.DataFrame({"iopv": [1.05] * len(code_list)}, index=idx)

    ds = _FundDS()
    cache = DataCache(ds, cache_root=tmp_path)
    codes = ["510300.SH", "510500.SH"]

    update_fund(cache, ds, codes)
    assert calls == {"share": 1, "iopv": 1}

    # 第二次同日调用：跳过回源
    update_fund(cache, ds, codes)
    assert calls == {"share": 1, "iopv": 1}

    # force=True：强制重拉
    update_fund(cache, ds, codes, force=True)
    assert calls == {"share": 2, "iopv": 2}
