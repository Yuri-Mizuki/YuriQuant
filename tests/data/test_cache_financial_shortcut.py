"""``DataCache._get_financial`` 的水位短路（2026-11-20）。

财报接口没有增量参数（SDK 的 ``get_income(code_list)`` 收完代码就返回整段全历史），
没有短路时每次 ``update_data`` 都会把 5,830 只重拉一遍（约 36GB 流量）。这里锁住
三条行为：① 本地覆盖且未过期 → 不回源；② ``max_age_days=0`` → 强制回源；
③ 本地缺代码超过 5% 容差 → 回源。
"""
from __future__ import annotations

import pandas as pd

from data.cache import DataCache


class _FakeDataSource:
    """只实现 get_income，记录回源次数。"""

    def __init__(self) -> None:
        self.calls = 0

    def get_income(self, code_list, begin_date=None, end_date=None):
        self.calls += 1
        return pd.DataFrame({
            "code": list(code_list),
            "ann_date": pd.Timestamp("2025-10-31"),
            "report_period": pd.Timestamp("2025-09-30"),
            "revenue": 1.0,
        })


def _cache(tmp_path) -> tuple[DataCache, _FakeDataSource]:
    ds = _FakeDataSource()
    return DataCache(ds, cache_root=tmp_path), ds


def test_short_circuit_when_fresh_and_covered(tmp_path):
    cache, ds = _cache(tmp_path)
    codes = ["000001.SZ", "600000.SH"]

    first = cache.get_income(codes, max_age_days=7)
    assert ds.calls == 1 and len(first) == 2

    again = cache.get_income(["000001.SZ"], max_age_days=7)
    assert ds.calls == 1, "未过期且已覆盖，不应再回源"
    assert list(again["code"]) == ["000001.SZ"]
    assert cache._get_refreshed_on("income") != ""


def test_max_age_zero_forces_refetch(tmp_path):
    cache, ds = _cache(tmp_path)
    cache.get_income(["000001.SZ"], max_age_days=7)
    cache.get_income(["000001.SZ"], max_age_days=0)
    assert ds.calls == 2


def test_missing_codes_beyond_tolerance_refetch(tmp_path):
    cache, ds = _cache(tmp_path)
    cache.get_income(["000001.SZ"], max_age_days=7)
    # 请求 10 只、本地只有 1 只 → 缺 9 只远超 5% 容差，必须回源
    cache.get_income([f"00000{i}.SZ" for i in range(1, 11)], max_age_days=7)
    assert ds.calls == 2


def test_corrupt_sdk_h5_auto_removed_and_abort_recorded(tmp_path, monkeypatch):
    """检测到 HDF5 损坏自动删坏文件；连续熔断后写入 aborted_tables 而非静默吞掉。"""
    import time

    from config import Config

    sdk_root = tmp_path / "sdk_cache"
    h5_file = sdk_root / "infodata" / "share_holder" / "share_holder.h5"
    h5_file.parent.mkdir(parents=True)
    h5_file.write_bytes(b"corrupt-h5")

    monkeypatch.setattr(Config, "paths", classmethod(lambda cls: {"sdk_local_path": str(sdk_root)}))
    monkeypatch.setattr(time, "sleep", lambda _: None)

    class _AlwaysCorruptDS:
        def get_share_holder(self, codes):
            raise RuntimeError("HDF5 error: bad object header version number")

    cache = DataCache(_AlwaysCorruptDS(), cache_root=tmp_path / "pq")
    # 200 只代码 = 2 批（触发 _FINANCIAL_CIRCUIT_BREAK=2）
    codes = [f"{i:06d}.SZ" for i in range(200)]
    res = cache.get_share_holder(codes, max_age_days=0)
    assert res.empty
    assert not h5_file.exists(), "坏掉的 SDK .h5 缓存必须被自动删除以便重试自愈"
    assert "share_holder.parquet" in cache.aborted_tables
