"""数据链运行期守卫：关键步骤闸门、分层失败语义、半拉日、状态表断更。

2026-12-05 合并：一条守卫对应一类破坏，不再按测试域散放（原 4 个文件）。
"""
from __future__ import annotations

import importlib
import pytest
from scripts.ingest.update_data import STEP_REPORTS, step, summarize_steps
import datetime as dt
import pandas as pd
from scripts.common.cli_common import complete_day_target
from data.status_guard import (
    DEFAULT_ERROR_DAYS,
    StatusFreshness,
    _normalize_date,
    check_status_freshness,
)


dc = importlib.import_module("scripts.pipelines.daily_close")

def _fake_steps(*specs):
    return tuple(dc.Step(k, k.upper(), f"noop.{k}", (), 1, critical=c) for k, c in specs)

def _run(monkeypatch, steps, rc_map):
    """用假的 STEPS / _run_step 跑一次 main，返回 (exit_code, 实际执行顺序)。"""
    calls: list[str] = []

    def fake_run(step, *, dry_run, log_path):  # noqa: ANN001
        calls.append(step.key)
        return rc_map.get(step.key, 0), 0.0

    monkeypatch.setattr(dc, "STEPS", steps)
    monkeypatch.setattr(dc, "_run_step", fake_run)
    # --dry-run：跳过日志清理（那会删真实 logs/ 下的旧文件）
    return dc.main(["--dry-run"]), calls

def test_critical_failure_stops_everything_downstream(monkeypatch):
    steps = _fake_steps(("a", True), ("b", False), ("c", False))
    rc, calls = _run(monkeypatch, steps, {"a": 1})
    assert calls == ["a"], "关键步骤失败后不应再执行任何后续步骤"
    assert rc == 1

def test_noncritical_failure_keeps_going_and_still_fails(monkeypatch):
    steps = _fake_steps(("a", False), ("b", False), ("c", True))
    rc, calls = _run(monkeypatch, steps, {"a": 1})
    assert calls == ["a", "b", "c"], "非关键失败不应阻断后续"
    assert rc == 1, "有失败就必须返回非零，否则 doctor 看不见"

def test_all_ok_returns_zero(monkeypatch):
    rc, calls = _run(monkeypatch, _fake_steps(("a", True), ("b", False)), {})
    assert calls == ["a", "b"]
    assert rc == 0

@pytest.mark.parametrize("key", ["update_data", "base_prep", "predict_daily", "signal_daily", "daily_rank"])
def test_data_and_rank_are_critical(key):
    flags = {s.key: s.critical for s in dc.STEPS}
    assert flags[key], f"{key} 是下游强依赖，必须标 critical"

def test_critical_flag_defaults_false():
    """默认非关键：只有真的强依赖产物才标，避免一次失败就整天不出。"""
    assert dc.Step("x", "X", "m", (), 1).critical is False


@pytest.fixture(autouse=True)
def _clean_reports():
    STEP_REPORTS.clear()
    yield
    STEP_REPORTS.clear()

def test_critical_failure_propagates_and_is_recorded():
    with pytest.raises(RuntimeError, match="boom"):
        with step("kline", "日K线"):
            raise RuntimeError("boom")
    assert len(STEP_REPORTS) == 1
    rep = STEP_REPORTS[0]
    assert rep.critical is True
    assert rep.status == "FAIL"
    assert rep.error == "boom"

def test_non_critical_failure_is_swallowed():
    with step("holders", "股东类", critical=False):
        raise ValueError("holder api down")
    rep = STEP_REPORTS[0]
    assert rep.status == "FAIL"
    assert rep.critical is False
    assert summarize_steps() == 1

def test_systemexit_in_critical_layer_aborts():
    """关键层沿用 SystemExit 中止（空日K 等场景），不能被当成可忽略错误。"""
    with pytest.raises(SystemExit):
        with step("codes", "成分股"):
            raise SystemExit("日历为空")
    assert STEP_REPORTS[0].status == "FAIL"

def test_skip_is_preserved():
    with step("minute", "分钟K线", critical=False) as rep:
        rep.status = "SKIP"
    assert STEP_REPORTS[0].status == "SKIP"
    assert summarize_steps() == 0

def test_summary_returns_zero_when_all_ok():
    with step("adj", "复权因子"):
        pass
    assert STEP_REPORTS[0].status == "OK"
    assert summarize_steps() == 0


def _cal(*days: str) -> list[int]:
    return [int(d.replace("-", "")) for d in days]

def test_complete_day_target_intraday_rolls_back():
    # target=今天、盘中（<17:00）→ 回退到上一交易日
    now = dt.datetime(2026, 9, 8, 10, 30)
    cal = _cal("2026-09-04", "2026-09-07", "2026-09-08")
    target, rolled = complete_day_target(cal, 20260908, now=now)
    assert rolled is True
    assert target == 20260907

def test_complete_day_target_after_cutoff_keeps_today():
    # 已过 17:00 → 当日数据视为完整，不回退
    now = dt.datetime(2026, 9, 8, 18, 30)
    cal = _cal("2026-09-04", "2026-09-07", "2026-09-08")
    target, rolled = complete_day_target(cal, 20260908, now=now)
    assert rolled is False
    assert target == 20260908

def test_complete_day_target_non_today_noop():
    # target 不是今天（周末跑、或日历未推进）→ 不干预
    now = dt.datetime(2026, 9, 8, 10, 30)
    cal = _cal("2026-09-04", "2026-09-07")
    target, rolled = complete_day_target(cal, 20260907, now=now)
    assert rolled is False
    assert target == 20260907

def test_complete_day_target_allow_intraday():
    now = dt.datetime(2026, 9, 8, 10, 30)
    cal = _cal("2026-09-07", "2026-09-08")
    target, rolled = complete_day_target(cal, 20260908, allow_intraday=True, now=now)
    assert rolled is False
    assert target == 20260908

def test_complete_day_target_target_none():
    now = dt.datetime(2026, 9, 8, 10, 30)
    cal = _cal("2026-09-07", "2026-09-08")
    target, rolled = complete_day_target(cal, None, now=now)
    assert rolled is True
    assert target == 20260907

class _FlakyStatusDS:
    """模拟 SDK 状态表：整清单单查抛错，分批（<=200）才成功。"""

    def __init__(self):
        self.max_batch_seen = 0
        self.calls = 0

    def get_history_stock_status(self, code_list, begin_date, end_date):
        self.calls += 1
        codes = list(code_list)
        self.max_batch_seen = max(self.max_batch_seen, len(codes))
        if len(codes) > 200:
            raise RuntimeError("SDK hang simulation")
        idx = pd.MultiIndex.from_product(
            [pd.to_datetime([str(begin_date)]), codes], names=["date", "code"])
        return pd.DataFrame({"is_st": [False] * len(codes)}, index=idx)

def test_status_fetch_batched(tmp_path):
    from data.cache import DataCache

    ds = _FlakyStatusDS()
    cache = DataCache(ds, cache_root=str(tmp_path))
    codes = [f"c{i:04d}" for i in range(550)]     # > 200 → 走分批
    df = cache.get_history_stock_status(codes, 20260104, 20260104)
    assert len(df) == 550
    assert ds.max_batch_seen <= 200
    # 落盘 + 水位
    assert (tmp_path / "history_stock_status.parquet").exists()
    assert cache._get_last_date("history_stock_status") == 20260104

def test_status_fetch_small_list_direct(tmp_path):
    from data.cache import DataCache

    ds = _FlakyStatusDS()
    cache = DataCache(ds, cache_root=str(tmp_path))
    codes = [f"c{i}" for i in range(50)]          # <= 200 → 直连（不分批）
    df = cache.get_history_stock_status(codes, 20260104, 20260104)
    assert len(df) == 50
    assert ds.max_batch_seen == 50


def _write_status(root, last_date: str, n_codes: int = 3) -> None:
    """写一个最小状态表（只有 is_st 一列，索引 (date, code)）。"""
    dates = pd.DatetimeIndex([pd.Timestamp(last_date)])
    codes = [f"{i:06d}.SZ" for i in range(n_codes)]
    idx = pd.MultiIndex.from_product([dates, codes], names=["date", "code"])
    df = pd.DataFrame({"is_st": False, "is_suspended": False}, index=idx)
    df.to_parquet(root / "history_stock_status.parquet")

def _write_calendar(root, days: list[str]) -> None:
    """写 int YYYYMMDD 日历——与生产 calendar.parquet 的真实 dtype 一致。"""
    cal = pd.DataFrame({"date": [int(d.replace("-", "")) for d in days]})
    cal.to_parquet(root / "calendar.parquet")

def test_normalize_date_does_not_fall_into_1970():
    """int 日期必须拼字符串解析，不能当纳秒时间戳（项目 PIT 铁律）。"""
    for raw in (20261110, "20261110", "2026-11-10", pd.Timestamp("2026-11-10")):
        got = _normalize_date(raw)
        assert got == pd.Timestamp("2026-11-10"), f"{raw!r} -> {got}"

def test_freshness_counts_trading_days_not_calendar_days(tmp_path):
    """10-22 → 10-26 跨一个周末，只缺 1 个交易日（10-23），不是 4 个自然日。"""
    _write_status(tmp_path, "2026-10-22")
    _write_calendar(tmp_path, [
        "2026-10-21", "2026-10-22", "2026-10-23",
        "2026-10-26", "2026-10-27", "2026-10-28", "2026-10-29", "2026-10-30",
    ])
    res = check_status_freshness("2026-10-26", cache_root=tmp_path)
    assert res.missing_days == 1
    assert res.severity == "ok", "缺 1 天在 warn_days=1 阈值内，不应告警"
    assert res.last_date == pd.Timestamp("2026-10-22")

def test_freshness_escalates_to_error_after_a_week(tmp_path):
    """缺超过 5 个交易日 → error（事故现场：10-22 → 11-02 缺 6 天）。"""
    _write_status(tmp_path, "2026-10-22")
    _write_calendar(tmp_path, [
        "2026-10-22", "2026-10-23", "2026-10-26", "2026-10-27", "2026-10-28",
        "2026-10-29", "2026-10-30", "2026-11-02", "2026-11-03",
    ])
    res = check_status_freshness("2026-11-02", cache_root=tmp_path)
    assert res.missing_days == 6
    assert res.severity == "error"
    assert res.is_stale
    assert not res, "is_stale 时 bool() 必须为 False"

def test_freshness_warn_band_between_thresholds(tmp_path):
    """缺 2~5 天 → warn：可用但需补拉。"""
    _write_status(tmp_path, "2026-10-22")
    _write_calendar(tmp_path, [
        "2026-10-22", "2026-10-23", "2026-10-26", "2026-10-27", "2026-10-28",
    ])
    res = check_status_freshness("2026-10-27", cache_root=tmp_path)
    assert res.missing_days == 2
    assert res.severity == "warn"

def test_freshness_ok_when_asof_is_last_day(tmp_path):
    _write_status(tmp_path, "2026-11-10")
    _write_calendar(tmp_path, ["2026-11-09", "2026-11-10"])
    res = check_status_freshness("2026-11-10", cache_root=tmp_path)
    assert res.missing_days == 0
    assert res.severity == "ok"

def test_missing_table_returns_unknown_not_exception(tmp_path):
    res = check_status_freshness("2026-11-02", cache_root=tmp_path)
    assert res.severity == "unknown"
    assert res.last_date is None
    assert not res.is_stale, "unknown 不等于断更，不应触发 strict 中止"

def test_corrupt_table_returns_unknown(tmp_path):
    (tmp_path / "history_stock_status.parquet").write_bytes(b"not a parquet")
    res = check_status_freshness("2026-11-02", cache_root=tmp_path)
    assert res.severity == "unknown"

def test_business_day_fallback_when_calendar_missing(tmp_path):
    """日历缺失时退化为工作日差：周末不误报，但仍能识别长断更。"""
    _write_status(tmp_path, "2026-10-22")
    res = check_status_freshness("2026-11-02", cache_root=tmp_path)
    # 10-23(五) + 10-26~30(5) + 11-02 不含端点 → 工作日 6 天
    assert res.missing_days == 6
    assert res.severity == "error"

def test_asof_none_only_checks_non_empty(tmp_path):
    """asof=None 只确认「表存在且非空」，不判新鲜度。"""
    _write_status(tmp_path, "2020-01-02")
    res = check_status_freshness(None, cache_root=tmp_path)
    assert res.severity == "ok"
    assert res.last_date == pd.Timestamp("2020-01-02")

def test_raise_on_error_is_opt_in(tmp_path):
    """默认不抛；显式 raise_on_error=True 才抛——守卫默认只诊断。"""
    _write_status(tmp_path, "2026-10-22")
    _write_calendar(tmp_path, ["2026-10-22"] + [
        f"2026-11-{d:02d}" for d in range(2, 12)
    ])
    res = check_status_freshness("2026-11-10", cache_root=tmp_path)
    assert res.is_stale, "前提：该日期应判为断更"
    with pytest.raises(RuntimeError, match="状态表断更"):
        check_status_freshness("2026-11-10", cache_root=tmp_path,
                              raise_on_error=True)

def test_dataclass_bool_semantics():
    """``if freshness:`` 只在 ok/unknown 为真，避免调用方写反。"""
    assert bool(StatusFreshness(severity="ok"))
    assert bool(StatusFreshness(severity="unknown"))
    assert not bool(StatusFreshness(severity="warn"))
    assert not bool(StatusFreshness(severity="error"))

def test_thresholds_are_ordered():
    assert 0 <= DEFAULT_ERROR_DAYS, "阈值必须非负"
    assert DEFAULT_ERROR_DAYS >= 1

def _write_status_partial(root, last_date: str, full_codes: int,
                          last_codes: int) -> None:
    """写一张「历次单日 100 只、最后一天只有 10 只」的表。

    这正是分批补拉被打断后的形态：日期推进到了最后一天，但绝大多数
    标的仍停留在旧日期。
    """
    import pandas as pd_  # noqa: F401

    hist_idx = pd.MultiIndex.from_product(
        [pd.DatetimeIndex([pd.Timestamp("2026-10-22")]),
         [f"{i:06d}.SZ" for i in range(full_codes)]],
        names=["date", "code"])
    last_idx = pd.MultiIndex.from_product(
        [pd.DatetimeIndex([pd.Timestamp(last_date)]),
         [f"{i:06d}.SZ" for i in range(last_codes)]],
        names=["date", "code"])
    df = pd.DataFrame(
        {"is_st": False, "is_suspended": False},
        index=hist_idx.append(last_idx))
    df.to_parquet(root / "history_stock_status.parquet")

def test_partial_backfill_with_new_last_date_is_not_ok(tmp_path):
    """最后一天日期很新，但只覆盖 10% 标的 ⇒ 必须 warn，不能报 ok。

    只判日期会给出假健康：600/5559 只更新到最新日，其余仍是旧状态，
    下游按 code 取最新行时，89% 的标的判据其实是陈旧的。
    """
    _write_status_partial(tmp_path, "2026-11-10", full_codes=100, last_codes=10)
    _write_calendar(tmp_path, ["2026-10-22", "2026-11-10"])
    res = check_status_freshness("2026-11-10", cache_root=tmp_path)
    assert res.severity == "warn", res.message
    assert "覆盖" in res.message
    assert res.detail["coverage_last_day"] == 10
    assert res.detail["coverage_peak"] == 100
    assert res.detail["coverage_ratio"] == pytest.approx(0.1)

def test_full_coverage_on_last_day_stays_ok(tmp_path):
    """覆盖率完整时不应被新判据误伤（防过度告警）。"""
    _write_status_partial(tmp_path, "2026-11-10", full_codes=100, last_codes=100)
    _write_calendar(tmp_path, ["2026-10-22", "2026-11-10"])
    res = check_status_freshness("2026-11-10", cache_root=tmp_path)
    assert res.severity == "ok", res.message
    assert res.detail["coverage_ratio"] == pytest.approx(1.0)

def test_coverage_check_does_not_mask_real_staleness(tmp_path):
    """覆盖率低但日期差距已达 error 时，严重度仍是 error（不能被降级成 warn）。"""
    _write_status_partial(tmp_path, "2026-10-23", full_codes=100, last_codes=100)
    _write_calendar(tmp_path, ["2026-10-23"] + [
        f"2026-11-{d:02d}" for d in range(2, 12)
    ])
    res = check_status_freshness("2026-11-10", cache_root=tmp_path)
    assert res.severity == "error", res.message

def test_coverage_ratio_is_configurable(tmp_path):
    """阈值可调：放宽到 5% 后，10% 覆盖率不再告警。"""
    _write_status_partial(tmp_path, "2026-11-10", full_codes=100, last_codes=10)
    _write_calendar(tmp_path, ["2026-10-22", "2026-11-10"])
    res = check_status_freshness("2026-11-10", cache_root=tmp_path,
                                 coverage_min_ratio=0.05)
    assert res.severity == "ok", res.message
