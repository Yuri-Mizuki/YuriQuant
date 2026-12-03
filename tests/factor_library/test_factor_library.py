"""Consolidated test suite."""
from __future__ import annotations


# ===========================================================================
# FactorLibrary Core (from test_factor_library.py)
# ===========================================================================
"""
因子库单元测试（mock 数据，不依赖 SDK）。
"""
import numpy as np
import pandas as pd

from factor.synthesis import CompositeInput, synthesize_ic_weighted
from research.factor_library import FactorLibrary, _coerce_date


def _mock_panel(n_days=200, n_codes=30, seed=1):
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2023-01-01", periods=n_days, freq="B")
    codes = [f"{600000 + i:06d}.SH" for i in range(n_codes)]
    # 一个有预测力的因子：滞后收益
    rets = pd.DataFrame(rng.normal(0, 0.02, (n_days, n_codes)), idx, codes)
    factor = rets.shift(1)  # 昨日收益预测今日收益 → 有正 IC
    returns = rets
    return factor, returns


def _tmp_lib(tmp_path):
    return FactorLibrary(root=tmp_path / "flib")


def test_register_and_query(tmp_path):
    lib = _tmp_lib(tmp_path)
    factor, returns = _mock_panel()
    row = lib.register("f1", factor, returns, kind="raw", formula="f1")
    assert lib.has("f1")
    assert row["name"] == "f1"
    assert "ic_mean" in row
    # 面板可读取
    p = lib.get_panel("f1")
    assert p.shape == factor.shape


def test_evaluate_period_slices(tmp_path):
    lib = _tmp_lib(tmp_path)
    factor, returns = _mock_panel()
    lib.register("f1", factor, returns)
    # 全期
    full = lib.evaluate_period("f1")
    assert full["n_days"] > 0
    # 时间段切片
    sub = lib.evaluate_period("f1", start="20230301", end="20230630")
    assert sub["metrics"]["n_days"] <= full["metrics"]["n_days"]
    # 日期过滤生效：子区间交易日数少于全期
    assert sub["start"] == "2023-03-01 00:00:00"


def test_compare_ranking(tmp_path):
    lib = _tmp_lib(tmp_path)
    fa, ra = _mock_panel(seed=1)
    fb, rb = _mock_panel(seed=2)
    lib.register("fa", fa, ra)
    lib.register("fb", fb, rb)
    df = lib.compare(metric="sharpe")
    assert len(df) == 2
    # 列存在且按排序列（best_sharpe，compare 文档口径）降序
    assert "sharpe_ls_M" in df.columns
    assert "best_sharpe" in df.columns
    assert df["best_sharpe"].is_monotonic_decreasing


def test_composite_with_lineage(tmp_path):
    lib = _tmp_lib(tmp_path)
    fa, ra = _mock_panel(seed=1)
    fb, rb = _mock_panel(seed=2)
    lib.register("fa", fa, ra)
    lib.register("fb", fb, rb)
    comp = synthesize_ic_weighted([
        CompositeInput("fa", fa, ic=0.05),
        CompositeInput("fb", fb, ic=0.04),
    ])
    lib.register("composite_ic_weighted", comp, ra, kind="composite",
                 parents=["fa", "fb"], source="synthesis:ic_weighted")
    assert lib.has("composite_ic_weighted")
    assert lib.lineage("composite_ic_weighted") == ["fa", "fb"]
    comps = lib.list_composites()
    assert len(comps) == 1


def test_load_library_features_for_iteration(tmp_path):
    lib = _tmp_lib(tmp_path)
    fa, ra = _mock_panel(seed=1)
    lib.register("fa", fa, ra)
    feats = lib.load_library_features()
    assert "fa" in feats
    assert feats["fa"].shape == fa.shape


def test_delete(tmp_path):
    lib = _tmp_lib(tmp_path)
    fa, ra = _mock_panel(seed=1)
    lib.register("fa", fa, ra)
    assert lib.delete("fa")
    assert not lib.has("fa")
    assert not lib.delete("fa")  # 已删


def test_coerce_date():
    assert _coerce_date(20230301) == pd.Timestamp("2023-03-01")
    assert _coerce_date("2023-03-01") == pd.Timestamp("2023-03-01")
    assert _coerce_date(None) is None


def test_dataset_isolation(tmp_path):
    """按数据集分库根：不同 dataset 落到不同子目录，互不串扰，且默认库独立。"""
    base = tmp_path / "flib"
    lib_a = FactorLibrary(root=base, dataset="set_a")
    lib_b = FactorLibrary(root=base, dataset="set_b")
    fa, ra = _mock_panel(seed=1)
    fb, rb = _mock_panel(seed=2)
    lib_a.register("fa", fa, ra)
    lib_b.register("fb", fb, rb)
    # 互不串扰
    assert lib_a.has("fa") and not lib_a.has("fb")
    assert lib_b.has("fb") and not lib_b.has("fa")
    # 落到不同子目录
    assert (base / "set_a" / "registry.csv").exists()
    assert (base / "set_b" / "registry.csv").exists()
    # list_datasets 可见两者
    datasets = FactorLibrary.list_datasets(root=base)
    assert "set_a" in datasets and "set_b" in datasets
    # 默认（无 dataset）库独立、不含任一因子
    lib_default = FactorLibrary(root=base)
    assert len(lib_default.list_all()) == 0


def _write_ic_panels(lib, panels):
    """把 ic_h{h} 面板写到库根，模拟 builder 的 IC 融合产物。"""
    for h, df in panels.items():
        df.to_parquet(lib.root / f"ic_h{h}.parquet")


def test_ic_summary_reads_precomputed_panels(tmp_path):
    """ic_summary 直读库内 ic_h*.parquet，数值与手算一致（不重算 IC）。"""
    lib = _tmp_lib(tmp_path)
    idx = pd.date_range("2023-01-02", periods=10, freq="B")
    panels = {
        1: pd.DataFrame({"a": [0.1] * 10, "b": [-0.1] * 10}, idx),
        5: pd.DataFrame({"a": [0.2, 0.4] * 5, "b": [0.1, -0.3] * 5}, idx),
        10: pd.DataFrame({"a": [0.3] * 10, "b": [0.0] * 10}, idx),
        20: pd.DataFrame({"a": [0.5] * 10, "b": [0.2] * 10}, idx),
    }
    _write_ic_panels(lib, panels)

    s = lib.ic_summary()
    assert list(s.index) == ["a", "b"]
    # 均值逐位等于手算
    assert s.loc["a", "ic_h5"] == 0.30000000000000004 or abs(s.loc["a", "ic_h5"] - 0.3) < 1e-12
    assert abs(s.loc["b", "ic_h5"] - (-0.1)) < 1e-12
    # 正占比：b 在 h5 上 5/10 为正
    assert abs(s.loc["b", "pos_h5"] - 0.5) < 1e-12
    # 有效天数
    assert s.loc["a", "n_h20"] == 10
    # IR = mean / std
    assert abs(s.loc["a", "ir_h5"] - s.loc["a", "ic_h5"] / panels[5]["a"].std()) < 1e-12


def test_ic_matrix_window_and_names(tmp_path):
    """ic_matrix 支持窗口切片与列对齐（缺列补 NaN，不丢列）。"""
    lib = _tmp_lib(tmp_path)
    idx = pd.date_range("2023-01-02", periods=6, freq="B")
    _write_ic_panels(lib, {5: pd.DataFrame({"a": range(6)}, idx, dtype=float)})

    m = lib.ic_matrix(5)
    assert m.shape == (6, 1)
    m2 = lib.ic_matrix(5, names=["a", "ghost"])
    assert list(m2.columns) == ["a", "ghost"]
    assert m2["ghost"].isna().all()          # 缺列补 NaN，不 KeyError

    s = lib.ic_summary(window=("2023-01-03", "2023-01-04"))
    assert s.loc["a", "n_h5"] == 2           # 窗口内只有 2 个交易日


def test_ic_matrix_rejects_unknown_horizon(tmp_path):
    """非库内预计算的 horizon 必须显式报错，不得静默返回空表。"""
    import pytest

    lib = _tmp_lib(tmp_path)
    _write_ic_panels(lib, {5: pd.DataFrame({"a": [0.1]}, pd.date_range("2023-01-02", periods=1))})
    with pytest.raises(KeyError, match="ic_h3"):
        lib.ic_matrix(3)
    # 库内已登记的期限缺文件时返回 None + warning（不是崩）
    assert lib.ic_matrix(20) is None


# ===========================================================================
# FactorLibrary Compat (from test_factor_library_compat.py)
# ===========================================================================
"""两条入库通道的库 API 兼容性测试（2026-09-12）。

因子库有两条入库通道：

- ``FactorLibrary.register()``：写全字段 + ``panel_path``（``panels/<md5>.parquet``）
  + ``eval_path``（``evals/<md5>.parquet``）。
- ``scripts/builders/common.py: merge_outputs()``：直写 registry.csv，只写
  ``name/set/label/coverage/ic_mean_h*``，面板落 ``panels/<name>.parquet``，
  **从不写 panel_path**。

此前库 API 直接 ``Path(hit.iloc[0]["panel_path"])``，在扁平行上拿到 NaN →
``Path(nan)`` 抛 ``TypeError``，导致 912 个批量因子在 ``get_panel`` /
``load_library_features`` / ``load_significant_features`` / ``monitor`` /
``select_diverse`` / ``delete`` 上整片不可用。因为库里同时有 26 个正规行
（能跑），所以表现为"部分可用"，长期没被发现。

本文件把"两条通道的面板都能读到、缺数据不抛异常、预检不静默跳过"钉死。
全部用 mock 数据落 tmp_path，不依赖 SDK 与真实因子库。
"""
import numpy as np
import pandas as pd

from research.factor_library import FactorLibrary

_NAMES = ("evt_insider", "mf_lhb_net_buy")


def _compat_mock_panel(n_days=120, n_codes=35, seed=0):
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2023-01-01", periods=n_days, freq="B")
    codes = [f"{600000 + i:06d}.SH" for i in range(n_codes)]
    return pd.DataFrame(rng.normal(0, 0.02, (n_days, n_codes)), idx, codes)


def _builder_style_lib(tmp_path, names=_NAMES):
    """造一个 ``merge_outputs()`` 口径的库：registry 只有 builder 列 + 原名面板。

    刻意不写 ``panel_path`` / ``eval_path`` / ``source`` / ``significant``
    这些列——完全复刻全A 批量入库后的 registry 形态。
    """
    lib = FactorLibrary(root=tmp_path / "flib")
    panels = {}
    for i, n in enumerate(names):
        p = _compat_mock_panel(seed=100 + i)
        panels[n] = p
        p.to_parquet(lib.panels_dir / f"{n}.parquet")
    reg = pd.DataFrame({
        "name": list(names),
        "set": ["evt", "moneyflow"][:len(names)],
        "label": ["内部人交易", "龙虎榜净买入"][:len(names)],
        "coverage": [0.9, 0.8][:len(names)],
    })
    reg.to_csv(lib.root / "registry.csv", index=False, encoding="utf-8-sig")
    return lib, panels


def _rewrite_registry(lib, **cols):
    reg = pd.read_csv(lib.root / "registry.csv")
    for k, v in cols.items():
        reg[k] = v
    reg.to_csv(lib.root / "registry.csv", index=False, encoding="utf-8-sig")


# ---- 面板路径解析 ----

def test_get_panel_falls_back_to_name_parquet(tmp_path):
    """扁平行（panel_path 列根本不存在）也能取到面板，不再抛 TypeError。"""
    lib, panels = _builder_style_lib(tmp_path)
    got = lib.get_panel("evt_insider")
    assert got is not None
    assert got.shape == panels["evt_insider"].shape
    assert lib.get_panel("不存在") is None


def test_get_panel_tolerates_nan_panel_path(tmp_path):
    """panel_path 列已存在但值为 NaN（混合库的典型形态）时也走回退。"""
    lib, _ = _builder_style_lib(tmp_path)
    _rewrite_registry(lib, panel_path=np.nan, eval_path=np.nan, source="")
    assert lib.get_panel("mf_lhb_net_buy") is not None


def test_stale_panel_path_falls_back(tmp_path):
    """panel_path 指向已不存在的文件时，回退原名面板。"""
    lib, _ = _builder_style_lib(tmp_path, names=("evt_insider",))
    _rewrite_registry(lib, panel_path="E:/nonexistent/deadbeef.parquet")
    assert lib.get_panel("evt_insider") is not None


def test_load_library_features_covers_builder_rows(tmp_path):
    lib, panels = _builder_style_lib(tmp_path)
    feats = lib.load_library_features()
    assert set(feats) == set(panels)


# ---- 显著因子加载（历史上整库抛异常的那条路径） ----

def test_load_significant_features_does_not_scan_whole_library(tmp_path):
    """混合库上不再抛异常，且只解析显著因子自己的面板。

    IC 用"同日收益"构造（mock 目的就是逼出 significant=True），
    注册后与两个扁平行共存，验证不会为它们付读盘成本。
    """
    lib, _ = _builder_style_lib(tmp_path)
    rets = _compat_mock_panel(seed=7)
    noisy = rets + np.random.default_rng(9).normal(0, 1e-4, rets.shape)
    row = lib.register("sig_ok", noisy, rets, source="test:unit")
    assert bool(row["significant"]) is True
    feats = lib.load_significant_features(exclude_model=True)
    assert set(feats) == {"sig_ok"}
    assert set(lib.load_significant_features(correction="fdr")) == {"sig_ok"}


def test_missing_significant_column_is_tolerated(tmp_path):
    """纯批量库（连 significant / source 列都没有）不 KeyError，返回空特征集。"""
    lib, _ = _builder_style_lib(tmp_path)
    assert "significant" not in pd.read_csv(lib.root / "registry.csv").columns
    assert lib.load_significant_features(exclude_model=True) == {}
    assert lib.load_significant_features(correction="fdr") == {}


# ---- 冗余预检：覆盖面必须显式，不得静默跳过 ----

def test_dup_check_excludes_builder_rows_by_default(tmp_path):
    """默认不比批量入库因子 → 无可比对象时 dup_corr_max 为空（而不是静默假装比过）。"""
    lib, panels = _builder_style_lib(tmp_path, names=("evt_insider",))
    dup = panels["evt_insider"]
    row = lib.register("copy", dup, dup, check_dup=True, reject_dup=False)
    assert row["dup_corr_max"] == ""


def test_dup_include_builder_rows_expands_pool(tmp_path):
    """显式开启后批量入库因子参与比较——此前它们被静默跳过且 dup_checked 写 True。"""
    lib, panels = _builder_style_lib(tmp_path, names=("evt_insider",))
    dup = panels["evt_insider"]
    row = lib.register("copy", dup, dup, check_dup=True, reject_dup=False,
                       dup_include_builder_rows=True)
    assert float(row["dup_corr_max"]) > 0.99
    assert row["dup_top"] == "evt_insider"


# ---- 标签回填（source 此前无任何回填入口） ----

def test_set_tag_writes_source(tmp_path):
    lib, _ = _builder_style_lib(tmp_path, names=("evt_insider",))
    assert lib.set_tag("evt_insider", source="build_alla_event_factors:20180701-20260716",
                       family="事件", maturity="experimental")
    r = lib.list_all()
    hit = r[r["name"] == "evt_insider"].iloc[0]
    assert hit["source"] == "build_alla_event_factors:20180701-20260716"
    assert hit["family"] == "事件"
    assert not lib.set_tag("不存在", source="x")


# ---- monitor / delete 对缺 eval 的行 ----

def test_monitor_tolerates_missing_evals(tmp_path):
    """扁平行没有 eval：monitor 返回空表而不是抛异常。"""
    lib, _ = _builder_style_lib(tmp_path)
    assert lib.monitor().empty


def test_delete_tolerates_builder_rows(tmp_path):
    """delete() 对扁平行不再 Path(nan) 抛异常，并真的删掉原名面板。"""
    lib, _ = _builder_style_lib(tmp_path, names=("evt_insider",))
    assert lib.delete("evt_insider") is True
    assert not (lib.panels_dir / "evt_insider.parquet").exists()
    assert not lib.has("evt_insider")


# ===========================================================================
# FactorLibrary Mgmt (from test_factor_library_mgmt.py)
# ===========================================================================
"""
因子库管理增强测试（2026-08-10）：
标签体系、入库冗余预检（相关性 + 正交残差 IC）、生命周期监控、分市场状态检验。
mock 数据，不依赖 SDK。
"""
import numpy as np
import pandas as pd
import pytest

from research.factor_library import FactorLibrary


def _mgmt_mock_panel(n_days=200, n_codes=30, seed=1):
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2023-01-01", periods=n_days, freq="B")
    codes = [f"{600000 + i:06d}.SH" for i in range(n_codes)]
    rets = pd.DataFrame(rng.normal(0, 0.02, (n_days, n_codes)), idx, codes)
    factor = rets.shift(1)  # 昨日收益预测今日收益 → 正 IC
    return factor, rets


def _mgmt_tmp_lib(tmp_path):
    return FactorLibrary(root=tmp_path / "flib")


def test_register_with_tags_and_dup_check(tmp_path):
    """入库自动查重：等价被拒、高相关但有增量放行。

    2026-11-12 起 ``check_dup`` 与 ``reject_dup`` **默认 True**（旧默认 False
    导致全库 ``dup_checked`` 0 行、门禁永远红）。判据也从 ρ 换成秩空间残差：
    这里 ``f2`` 是 ``factor*0.9+1e-6 噪声``，秩空间**精确等价** ⇒ 必拒。
    """
    lib = _mgmt_tmp_lib(tmp_path)
    factor, returns = _mgmt_mock_panel()
    # 注册带标签的因子
    row = lib.register("f1", factor, returns, kind="raw", formula="f1",
                       family="反转", frequency="日频", maturity="oos_verified",
                       note="mock 测试因子")
    assert row["family"] == "反转"
    assert row["maturity"] == "oos_verified"

    # ① 秩空间等价（同信号加微噪声，单调变换）⇒ 默认就被拒
    f2 = factor * 0.9 + np.random.default_rng(2).normal(0, 1e-6, factor.shape)
    f2 = pd.DataFrame(f2, index=factor.index, columns=factor.columns)
    with pytest.raises(ValueError, match="秩空间等价"):
        lib.register("f2_dup", f2, returns)
    # 显式关掉拒绝时才入库，且 dup 列写清结论
    row2 = lib.register("f2_dup", f2, returns, check_dup=True, reject_dup=False)
    assert row2["dup_checked"] is True or row2["dup_checked"] == "True"
    assert float(row2["dup_corr_max"]) > 0.7
    assert row2["dup_top"] == "f1"
    assert row2["dup_verdict"] == "等价(秩空间退化)"

    # ② 独立因子通过预检
    f_ind = pd.DataFrame(np.random.default_rng(3).normal(0, 1, factor.shape),
                         index=factor.index, columns=factor.columns)
    row3 = lib.register("f_ind", f_ind, returns, check_dup=True)
    assert float(row3["dup_corr_max"]) < 0.7


def test_high_corr_with_increment_is_not_rejected(tmp_path):
    """🔑 ρ 很高但秩空间有残差 ⇒ **不得**拒绝。这是 91 个误退的入库版同型错。"""
    lib = _mgmt_tmp_lib(tmp_path)
    factor, returns = _mgmt_mock_panel()
    lib.register("base", factor, returns)
    rng = np.random.default_rng(11)
    # 保留 base 的主要结构，但加入可观的重尾噪声 ⇒ 秩空间不再是单调变换
    noisy = factor + 3.0 * pd.DataFrame(
        rng.normal(size=factor.shape), index=factor.index, columns=factor.columns)
    row = lib.register("noisy", noisy, returns, check_dup=True, reject_dup=True)
    assert row["dup_checked"] is True or row["dup_checked"] == "True"
    # 判据是秩空间，不是 ρ：结论应为「有独立增量」而非「等价」
    assert row["dup_verdict"] != "等价(秩空间退化)"


def test_residual_ic_reports_incremental_info(tmp_path):
    """完全相同的因子：dup_corr_max≈1 且判为等价（残差无增量）。"""
    lib = _mgmt_tmp_lib(tmp_path)
    factor, returns = _mgmt_mock_panel()
    lib.register("f1", factor, returns)
    f2 = factor.copy()
    # 默认 reject_dup 已开 ⇒ 精确重复会被拒，这里显式放行以检查写入的列
    row = lib.register("f2_exact_dup", f2, returns, check_dup=True, reject_dup=False)
    assert float(row["dup_corr_max"]) > 0.99
    assert row["dup_verdict"] == "等价(秩空间退化)"


def test_set_tag(tmp_path):
    lib = _mgmt_tmp_lib(tmp_path)
    factor, returns = _mgmt_mock_panel()
    lib.register("f1", factor, returns)
    assert lib.set_tag("f1", family="动量", maturity="active", note="升级为 active")
    hit = lib.list_all()
    r = hit[hit["name"] == "f1"].iloc[0]
    assert r["family"] == "动量" and r["maturity"] == "active"
    assert not lib.set_tag("不存在", family="x")


def test_list_filter_by_tag(tmp_path):
    lib = _mgmt_tmp_lib(tmp_path)
    factor, returns = _mgmt_mock_panel()
    lib.register("f1", factor, returns, family="反转")
    lib.register("f2", factor * -1, returns, family="动量", maturity="retired")
    assert len(lib.list_all(family="反转")) == 1
    assert len(lib.list_all(maturity="retired")) == 1
    assert len(lib.list_all(family="反转", maturity="retired")) == 0


def test_monitor_status(tmp_path):
    lib = _mgmt_tmp_lib(tmp_path)
    factor, returns = _mgmt_mock_panel()
    lib.register("f1", factor, returns)
    df = lib.monitor(window=40)
    assert not df.empty
    assert {"name", "status", "ic_mean_full", "ic_mean_recent", "ic_drift"} <= set(df.columns)
    assert df["status"].isin(["normal", "warning"]).all()


def test_regime_analysis(tmp_path):
    lib = _mgmt_tmp_lib(tmp_path)
    factor, returns = _mgmt_mock_panel()
    lib.register("f1", factor, returns)
    market = returns.mean(axis=1)
    out = lib.regime_analysis("f1", market_returns=market)
    assert set(out.keys()) == {"熊/弱市", "震荡市", "牛/强市"}
    for v in out.values():
        assert v["n_days"] > 0
        assert "ic_mean" in v and "ir" in v
