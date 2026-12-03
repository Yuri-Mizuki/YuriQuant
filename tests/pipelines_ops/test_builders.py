"""Consolidated test suite."""
from __future__ import annotations


# ===========================================================================
# Builders Common (from test_build_common.py)
# ===========================================================================
"""cli_common 公共 CI/CD 骨架的单元测试。"""
import argparse

import numpy as np
import pandas as pd
import pytest

from scripts.common.cli_common import (
    add_build_args,
    make_data_context,
    print_no_save,
    register_panels,
    returns_from_daily,
)


def _daily() -> pd.DataFrame:
    idx = pd.date_range("2023-01-02", periods=5, freq="B")
    codes = ["000001.SH", "000002.SH"]
    rng = np.random.default_rng(0)
    frames = []
    for c in codes:
        px = 10 + rng.uniform(-0.5, 0.5, len(idx)).cumsum()
        frames.append(pd.DataFrame({
            "code": c, "date": idx, "open": px, "close": px,
            "high": px + 0.1, "low": px - 0.1, "volume": 100.0, "amount": 1000.0,
        }))
    return pd.concat(frames, ignore_index=True).set_index(["date", "code"])


def test_returns_from_daily_matches_manual():
    daily = _daily()
    ret = returns_from_daily(daily)
    d = daily.reset_index()
    close_w = d.pivot(index="date", columns="code", values="close").sort_index()
    expected = close_w.pct_change().shift(-1)
    pd.testing.assert_frame_equal(ret, expected)
    # 最后一行为 NaN（shift(-1) 越界）
    assert ret.iloc[-1].isna().all()


def test_add_build_args_and_make_data_context_mock():
    parser = argparse.ArgumentParser()
    add_build_args(parser)
    args = parser.parse_args(["--mock"])
    cache, uni, begin, end, dataset = make_data_context(args)
    # mock 默认区间与数据集
    assert begin == 20230103
    assert end == 20241231
    assert dataset == "mock"
    assert cache is not None and uni is not None


def test_make_data_context_offline_defaults():
    parser = argparse.ArgumentParser()
    add_build_args(parser)
    args = parser.parse_args(["--offline"])
    _, _, begin, end, dataset = make_data_context(args)
    assert begin == 20250101
    assert end == 20251231
    assert dataset == "all_a_2018_2026"


def test_make_data_context_override_dataset():
    parser = argparse.ArgumentParser()
    add_build_args(parser)
    args = parser.parse_args(["--mock", "--begin", "20240101", "--end", "20240301",
                              "--dataset", "my_ds"])
    _, _, begin, end, dataset = make_data_context(args)
    assert begin == 20240101 and end == 20240301 and dataset == "my_ds"


def test_register_panels_skips_empty_and_registers():
    idx = pd.date_range("2023-01-02", periods=5, freq="B")
    codes = ["A", "B"]
    good = pd.DataFrame(np.random.rand(5, 2), index=idx, columns=codes)
    empty = pd.DataFrame(np.nan, index=idx, columns=codes)
    panels = {"g": good, "e": empty}
    defs = {"g": "公式g", "e": "公式e"}

    registered = []
    class FakeLib:
        def register(self, **kw):
            registered.append(kw)
            return {"ic_mean": 0.05, "t_stat_nw": 2.0,
                    "best_sharpe": 1.0, "best_config": "x"}

    returns = pd.DataFrame(0.01, index=idx, columns=codes)
    rows = register_panels(FakeLib(), panels, defs, returns, source="test")
    # 只注册 g（e 无有效数据被跳过）
    assert len(registered) == 1
    assert registered[0]["name"] == "g"
    assert registered[0]["formula"] == "公式g"
    assert registered[0]["source"] == "test"
    assert registered[0]["kind"] == "raw"
    assert len(rows) == 1


def test_register_panels_defaults_to_library_returns():
    """不传 returns_panel ⇒ register 收到 None（走库标准收益，2026-11-19）。"""
    idx = pd.date_range("2023-01-02", periods=10, freq="B")
    codes = ["A", "B", "C"]
    a = pd.DataFrame(np.random.default_rng(1).normal(size=(10, 3)),
                     index=idx, columns=codes)
    seen = []

    class FakeLib:
        def register(self, **kw):
            seen.append(kw.get("returns_panel"))
            return {"ic_mean": 0.1, "t_stat_nw": 1.0, "best_sharpe": 0.5,
                    "best_config": "x"}

    register_panels(FakeLib(), {"a": a}, {"a": "fa"})
    assert seen == [None]


def test_register_panels_names_subset():
    idx = pd.date_range("2023-01-02", periods=5, freq="B")
    codes = ["A", "B"]  # 单列截面 std 恒为 0，会被"恒定值因子"守卫跳过
    panels = {"a": pd.DataFrame(np.random.rand(5, 2), index=idx, columns=codes),
              "b": pd.DataFrame(np.random.rand(5, 2), index=idx, columns=codes)}
    defs = {"a": "fa", "b": "fb"}
    registered = []
    class FakeLib:
        def register(self, **kw):
            registered.append(kw["name"])
            return {"ic_mean": 0.1, "t_stat_nw": 1.0,
                    "best_sharpe": 0.5, "best_config": "x"}
    returns = pd.DataFrame(0.01, index=idx, columns=codes)
    register_panels(FakeLib(), panels, defs, returns, "t", names=["b"])
    assert registered == ["b"]


def test_register_panels_on_fail_callback():
    idx = pd.date_range("2023-01-02", periods=5, freq="B")
    codes = ["A", "B"]
    panels = {"a": pd.DataFrame(np.random.rand(5, 2), index=idx, columns=codes)}
    defs = {"a": "fa"}
    calls = []
    class FakeLib:
        def register(self, **kw):
            raise RuntimeError("boom")
    returns = pd.DataFrame(0.01, index=idx, columns=codes)
    rows = register_panels(FakeLib(), panels, defs, returns, "t",
                           on_fail=lambda n, e: calls.append((n, str(e))))
    assert len(rows) == 0
    assert calls == [("a", "boom")]


def test_register_panels_batch_dup_skips_equivalent_and_unifies_family():
    """同批两两查重：镜像等价跳过，高相关归入同一族（2026-11-19 补）。"""
    rng = np.random.default_rng(0)
    idx = pd.date_range("2023-01-02", periods=30, freq="B")
    codes = [f"{i:02d}" for i in range(60)]
    a = pd.DataFrame(rng.normal(size=(30, 60)), index=idx, columns=codes)
    mirror = a * -3.0          # 镜像 ⇒ 秩空间等价
    noisy = a + pd.DataFrame(rng.normal(size=(30, 60)) * 0.3,
                             index=idx, columns=codes)   # ρ≈0.96、有增量
    registered, tags = [], []

    class FakeLib:
        def list_all(self):
            return pd.DataFrame({"name": [], "family": []})

        def register(self, **kw):
            registered.append(kw["name"])
            return {"ic_mean": 0.1, "t_stat_nw": 1.0, "best_sharpe": 0.5,
                    "best_config": "x", "family": kw.get("family", "")}

        def set_tag(self, name, **kw):
            tags.append((name, kw))

    returns = pd.DataFrame(0.01, index=idx, columns=codes)
    rows = register_panels(
        FakeLib(), {"a": a, "mirror": mirror, "noisy": noisy},
        {"a": "fa", "mirror": "fm", "noisy": "fn"}, returns, "t",
        families={"a": "波动率"})
    assert registered == ["a", "noisy"]          # mirror 与 a 等价，跳过
    assert [r["family"] for r in rows] == ["波动率", "波动率"]


def test_print_no_save(caplog):
    import logging
    idx = pd.date_range("2023-01-02", periods=5, freq="B")
    panels = {"a": pd.DataFrame(1.0, index=idx, columns=["A"]),
              "b": None}
    with caplog.at_level(logging.INFO):
        print_no_save(["a", "b"], panels)
    assert "未入库" in caplog.text


# ---------------------------------------------------------------------------
# 入库闸（factor.validation 的 I/O 编排层）
# ---------------------------------------------------------------------------
def _mk_panel(values, codes=200):
    idx = pd.date_range("2024-01-02", periods=values.shape[0], freq="B")
    return pd.DataFrame(values, index=idx,
                        columns=[f"{i:06d}.SZ" for i in range(codes)])


def test_gate_stats_rows_rejects_flat_and_logs(tmp_path):
    """截面恒常数的面板被拒，且明细落 factor_stats_{family}_rejected.jsonl。"""
    from scripts.builders.common import gate_stats_rows

    (tmp_path / "panels").mkdir()
    rng = np.random.default_rng(0)
    _mk_panel(rng.normal(size=(100, 200))).to_parquet(tmp_path / "panels" / "good.parquet")
    _mk_panel(np.ones((100, 200))).to_parquet(tmp_path / "panels" / "const.parquet")

    kept, rejected = gate_stats_rows(
        [{"name": "good"}, {"name": "const"}], tmp_path, "demo")

    assert [r["name"] for r in kept] == ["good"]
    assert [r["name"] for r in rejected] == ["const"]
    assert rejected[0]["reject_reason"] == "flat"
    log = (tmp_path / "factor_stats_demo_rejected.jsonl").read_text(encoding="utf-8")
    assert "const" in log and "flat" in log


def test_gate_stats_rows_passes_missing_panel(tmp_path):
    """面板文件缺失不在这里拦（由 select 阶段的完整性检查负责）。"""
    from scripts.builders.common import gate_stats_rows

    (tmp_path / "panels").mkdir()
    kept, rejected = gate_stats_rows([{"name": "absent"}], tmp_path, "demo")
    assert [r["name"] for r in kept] == ["absent"]
    assert rejected == []
    assert not (tmp_path / "factor_stats_demo_rejected.jsonl").exists()


# ---------------------------------------------------------------------------
# 中性化批处理：单点写盘失败不打断整批（Defender 占用 57MB parquet 的现场）
# ---------------------------------------------------------------------------
def _mk_neu_ds(tmp_path, names):
    """造一个最小数据集：registry.csv + panels/。"""
    (tmp_path / "panels").mkdir()
    rng = np.random.default_rng(0)
    for n in names:
        pd.DataFrame(rng.normal(size=(10, 30)),
                     index=pd.date_range("2024-01-02", periods=10, freq="B"),
                     columns=[f"{i:06d}.SZ" for i in range(30)]
                     ).to_parquet(tmp_path / "panels" / f"{n}.parquet")
    pd.DataFrame({"name": names, "coverage": [0.9] * len(names)}).to_csv(
        tmp_path / "registry.csv", index=False)


def test_run_neutralization_continues_after_single_write_failure(tmp_path, monkeypatch):
    """一个因子写盘失败（文件被占用）不能让另外 19 个白跑。"""
    from scripts.builders import common

    names = [f"f{i:02d}" for i in range(20)]
    _mk_neu_ds(tmp_path, names)

    def fake(task):
        if task[0] == "f07":
            raise PermissionError(13, "Permission denied")
        return task[0], 0.9

    monkeypatch.setattr(common, "neutralize_one", fake)
    n = common.run_neutralization(tmp_path, "panels_neu", workers=1, force=True)

    assert n == 19                                    # 其余全部完成
    lists = list(tmp_path.glob("*_failed_*.txt"))     # 失败清单落盘（深检不会告诉你少了谁）
    assert len(lists) == 1
    assert "f07" in lists[0].read_text(encoding="utf-8")


def test_run_neutralization_aborts_on_massive_failure(tmp_path, monkeypatch):
    """大面积失败 = 系统性故障（路径/权限/磁盘），必须中断而不是写半旧半新。"""
    from scripts.builders import common

    _mk_neu_ds(tmp_path, ["a", "b", "c"])

    def fake(task):
        raise PermissionError(13, "Permission denied")

    monkeypatch.setattr(common, "neutralize_one", fake)
    with pytest.raises(RuntimeError, match="失败率"):
        common.run_neutralization(tmp_path, "panels_neu", workers=1, force=True)


def test_run_neutralization_aborts_early_on_systemic_failure(tmp_path, monkeypatch):
    """前 20 个里失败 8 个（40%）⇒ 立刻中止，不等 932 个跑完。

    2026-11-05 现场：6 worker 并发时失败率 50%，但末端护栏要等整批结束才判，
    34 个之后进程被打断才停——不打断就是白烧 6 小时。写盘故障集中在批处理开头
    （并发/权限/杀软），前 20 个足以定性。
    """
    from scripts.builders import common

    names = [f"g{i:02d}" for i in range(30)]
    _mk_neu_ds(tmp_path, names)
    seen: list[str] = []

    def fake(task):
        seen.append(task[0])
        if len(seen) <= 8:
            raise PermissionError(13, "Permission denied")
        return task[0], 0.9

    monkeypatch.setattr(common, "neutralize_one", fake)
    with pytest.raises(RuntimeError, match="系统性写盘故障"):
        common.run_neutralization(tmp_path, "panels_neu", workers=1, force=True)
    assert len(seen) == common.EARLY_N        # 到第 20 个就停，不是跑满 30 个


def test_run_neutralization_tolerates_isolated_failures(tmp_path, monkeypatch):
    """25 个里 2 个失败（8%）⇒ 整批跑完，不误判为系统性故障。"""
    from scripts.builders import common

    names = [f"h{i:02d}" for i in range(25)]
    _mk_neu_ds(tmp_path, names)
    seen: list[str] = []

    def fake(task):
        seen.append(task[0])
        if len(seen) <= 2:
            raise PermissionError(13, "Permission denied")
        return task[0], 0.9

    monkeypatch.setattr(common, "neutralize_one", fake)
    n = common.run_neutralization(tmp_path, "panels_neu", workers=1, force=True)
    assert n == 23 and len(seen) == 25


# ===========================================================================
# Builder Bool Flags (from test_builder_bool_flags.py)
# ===========================================================================
"""布尔/水平量因子构建口径的回归测试（2026-11-05 假面板事故）。

三个用例对应三类「原始层就没有截面差异」的成因，详见
``reports/structural_fake_panels/``：

* ``is_st``：``.replace(0.0, np.nan)`` 把「非 ST」当缺失 ⇒ 面板只剩全 1
* ``express_reporting``：只 ffill 出「已披露 = 1」，其余留 NaN ⇒ 值域恒 {1}
* ``float_mktcap``：全族 ``clip(-1e4, 1e4)`` 把单位万元的市值整列削成常数
"""

import numpy as np
import pandas as pd

CAL = pd.date_range("2024-01-08", periods=5, freq="B")
CODES = ["000001.SZ", "000002.SZ"]


# ---------------------------------------------------------------------------
# is_st：布尔量的 0 必须保留
# ---------------------------------------------------------------------------
def test_is_st_keeps_zero():
    from scripts.builders.build_alla_status_factors import build_panels

    status = pd.DataFrame({
        "date": [CAL[0], CAL[0]],
        "code": CODES,
        "is_suspended": [False, False],
        "is_st": [True, False],          # 一只 ST、一只正常
        "pre_close": [10.0, 10.0],
        "high_limited": [11.0, 11.0],
    })
    out = build_panels(CAL, pd.Index(CODES), status=status)
    flag = out["is_st"]
    assert flag.notna().all().all(), "is_st 不应有 NaN：0（非 ST）是真值"
    assert set(np.unique(flag.to_numpy(dtype="float32"))) == {0.0, 1.0}
    assert flag.loc[CAL[0], "000001.SZ"] == 1.0
    assert flag.loc[CAL[0], "000002.SZ"] == 0.0


def test_is_st_is_limited_to_listed_domain():
    """上市前的样本不该被算成「已上市且非 ST」——域外必须是 NaN。"""
    from scripts.builders.build_alla_status_factors import build_panels

    status = pd.DataFrame({
        "date": [CAL[0], CAL[0]],
        "code": CODES,
        "is_suspended": [False, False],
        "is_st": [True, False],
        "pre_close": [10.0, 10.0],
        "high_limited": [11.0, 11.0],
    })
    close_raw = pd.DataFrame(10.0, index=CAL, columns=CODES)
    close_raw.loc[CAL[:2], "000002.SZ"] = np.nan     # 后 3 天才上市
    flag = build_panels(CAL, pd.Index(CODES), status=status,
                        close_raw=close_raw)["is_st"]
    assert pd.isna(flag.loc[CAL[0], "000002.SZ"])
    assert flag.loc[CAL[-1], "000002.SZ"] == 0.0
    assert flag.loc[CAL[0], "000001.SZ"] == 1.0


# ---------------------------------------------------------------------------
# express_reporting：域内未披露补 0，域外（上市前）保持 NaN
# ---------------------------------------------------------------------------
def test_express_reporting_fills_zero_within_listed_domain():
    from scripts.builders.build_alla_event_factors import _pit_express

    express = pd.DataFrame({
        "code": ["000001.SZ"],
        "ann_date": [pd.Timestamp(CAL[2])],
        "yoy_gr_net_profit_parent": [12.0],
        "yoy_gr_gross_rev": [8.0],
    })
    listed = pd.DataFrame(True, index=CAL, columns=CODES)
    listed.loc[CAL[:2], "000002.SZ"] = False          # 000002 后 3 天才上市

    flag = _pit_express(express, CAL, pd.Index(CODES),
                        listed=listed)["express_reporting"]

    # 000001：披露前 0、披露日及之后 1
    assert flag.loc[CAL[0], "000001.SZ"] == 0.0
    assert flag.loc[CAL[2], "000001.SZ"] == 1.0
    assert flag.loc[CAL[-1], "000001.SZ"] == 1.0
    # 000002：上市前 NaN，上市后未披露 = 0
    assert pd.isna(flag.loc[CAL[0], "000002.SZ"])
    assert flag.loc[CAL[-1], "000002.SZ"] == 0.0


def test_express_reporting_without_listed_mask_degrades_to_fill_zero():
    """兼容旧调用：不给 listed 时全域补 0（形状不变，只是上市前也变 0）。"""
    from scripts.builders.build_alla_event_factors import _pit_express

    express = pd.DataFrame({
        "code": ["000001.SZ"],
        "ann_date": [pd.Timestamp(CAL[2])],
        "yoy_gr_net_profit_parent": [12.0],
        "yoy_gr_gross_rev": [8.0],
    })
    flag = _pit_express(express, CAL, pd.Index(CODES))["express_reporting"]
    assert flag.notna().all().all()
    assert flag.loc[CAL[0], "000002.SZ"] == 0.0


# ---------------------------------------------------------------------------
# float_mktcap：水平量不能被比率裁剪界削平
# ---------------------------------------------------------------------------
#: ``float_mktcap`` 面板实测量级（2026-11-12 复核 ``panels/float_mktcap.parquet``）：
#: p50 = 4.48e5 万元（≈44.8 亿）、max = 3.27e8 万元（≈3270 亿）。**单位是万元**，
#: 与 ``CLIP_RATIO``（无量纲比率界）不同口径 —— 混用就是 2026-11-05 那次假面板。
_MKTCAP_WAN_P50 = 4.4e5
_MKTCAP_WAN_MAX = 3.3e8


def test_level_factor_clip_is_not_ratio_clip():
    from data.fundamental import (
        CLIP_LEVEL,
        CLIP_RATIO,
        LEVEL_FACTORS,
    )

    assert "float_mktcap" in LEVEL_FACTORS
    assert CLIP_LEVEL[0] >= 0.0, "市值不可能为负"
    # 单位万元：上界须覆盖全 A 单只流通市值实测最大值（3.27e8 万元），
    # 否则最大盘股被削到界上 —— 与 2026-11-05 假面板同一种失败形态，只是幅度小。
    assert CLIP_LEVEL[1] > _MKTCAP_WAN_MAX, (
        f"上界 {CLIP_LEVEL[1]:.3g} 万元须高于实测单只最大 {_MKTCAP_WAN_MAX:.3g} 万元"
        "（≈3270 亿元）"
    )
    assert CLIP_RATIO == 1e4
    # 修复前的 bug 形态：水平量套用比率界 ⇒ 整列被钉在上限
    assert CLIP_LEVEL[1] != CLIP_RATIO


def test_float_mktcap_survives_level_clip():
    """万元量级的市值面板（覆盖实测 p50≈4.4e5 ~ max≈3.3e8）经裁剪后原样保留。"""
    from data.fundamental import CLIP_LEVEL

    rng = np.random.default_rng(0)
    # 万元口径：1e4 万元（1 亿）~ 1e9 万元（1 万亿），横跨实测 p50 与 max
    cap = pd.DataFrame(
        10 ** rng.uniform(4, 9, size=(3, 500)),
        index=CAL[:3], columns=[f"{i:06d}.SZ" for i in range(500)],
    )
    assert cap.to_numpy().max() > _MKTCAP_WAN_MAX, "测试面板须覆盖到实测最大量级之上"
    clipped = cap.clip(*CLIP_LEVEL)
    assert (clipped.to_numpy() == cap.to_numpy()).all(), "正常量级不应被裁剪"
    assert np.median([np.unique(r).size for r in clipped.to_numpy()]) > 400


# ===========================================================================
# Builder Neutralize (from test_builder_neutralize.py)
# ===========================================================================
"""中性化 builder 去重后的行为回归（2026-10-19）。

两个 90% 重复的脚本（panels_neu / panels_neu_fundind）现共用
``scripts.builders.common.run_neutralization``；本文件用合成面板锁死：
① 标准口径产出文件 + stats jsonl；② fundind 的 industry_only 分支可运行。
"""

import json

import numpy as np
import pandas as pd

from scripts.builders import common


def _make_case(tmp_path):
    ds = tmp_path / "ds"
    (ds / "panels").mkdir(parents=True)
    base = tmp_path / "_base"
    base.mkdir()
    idx = pd.bdate_range("2024-01-02", periods=30)
    cols = [f"c{i:02d}" for i in range(20)]
    rng = np.random.default_rng(7)
    for name in ("f1", "f2"):
        p = pd.DataFrame(rng.normal(size=(30, 20)), index=idx, columns=cols)
        p.to_parquet(ds / "panels" / f"{name}.parquet")
    mc = pd.DataFrame(rng.uniform(1e9, 1e10, (30, 20)), index=idx, columns=cols)
    mc.to_parquet(base / "market_cap.parquet")
    ind = pd.DataFrame(
        np.tile(np.array(["银行", "医药", "电子", "机械"]), (30, 5)),
        index=idx, columns=cols)
    ind.to_parquet(base / "cov_industry.parquet")
    pd.DataFrame({"name": ["f1", "f2"], "coverage": [0.9, 0.9]}).to_csv(
        ds / "registry.csv", index=False)
    return ds, base


def test_run_neutralization_standard(tmp_path, monkeypatch):
    ds, base = _make_case(tmp_path)
    monkeypatch.setattr(common, "_NEU_BASE_DIR", base)
    n = common.run_neutralization(ds, "panels_neu", workers=1, force=True,
                                  set_name="neutralized", label="test")
    assert n == 2
    for name in ("f1", "f2"):
        p = pd.read_parquet(ds / "panels_neu" / f"{name}.parquet")
        assert p.shape == (30, 20)
        assert p.notna().any().any()
    rows = [json.loads(line) for line in
            (ds / "factor_stats_neutralized.jsonl").read_text(
                encoding="utf-8").splitlines() if line.strip()]
    assert {r["name"] for r in rows} == {"f1", "f2"}
    assert all(r["coverage"] > 0 for r in rows)


def test_run_neutralization_industry_only(tmp_path, monkeypatch):
    ds, base = _make_case(tmp_path)
    monkeypatch.setattr(common, "_NEU_BASE_DIR", base)
    n = common.run_neutralization(
        ds, "panels_neu_fundind", workers=1, force=True,
        set_name="fundind", label="test", industry_only=frozenset({"f1"}))
    assert n == 2
    p = pd.read_parquet(ds / "panels_neu_fundind" / "f1.parquet")
    assert p.notna().any().any()
