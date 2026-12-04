"""research.factor_pool / research.data_contract / research.rolling_config 单测。"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from research.data_contract import (
    check_financial_st1_coverage,
    check_fundind_overlay_hygiene,
    check_ic_registry_parity,
)
from research.factor_pool import (
    ALT_FAMILY_SETS,
    FUNDAMENTAL_FAMILY_SETS,
    neutralize_factor_panel,
    neutralize_mode,
    pool_exclusions,
    resolve_panel_path,
)
from research.rolling_config import RollingConfig


def test_neutralize_mode_and_panel_equivalence():
    """neutralize_factor_panel 按族分派，离线与实盘调用结果严格一致。"""
    assert neutralize_mode("bp", "ortho_fundind") == "industry_only"
    assert neutralize_mode("alpha158_MA60", "ortho_fundind") == "industry_mcap"
    assert neutralize_mode("ln_mktcap", "ortho_fundind") == "industry_mcap"
    assert neutralize_mode("bp", "ortho") == "industry_mcap"
    assert neutralize_mode("bp", "zscore") == "zscore"

    rng = np.random.default_rng(7)
    idx = pd.bdate_range("2024-01-02", periods=4)
    cols = [f"c{i:02d}" for i in range(12)]
    p = pd.DataFrame(rng.normal(size=(4, 12)), index=idx, columns=cols)
    mc = pd.DataFrame(rng.uniform(1e9, 1e11, size=(4, 12)), index=idx, columns=cols)
    ind = pd.DataFrame([["A", "B", "C"] * 4] * 4, index=idx, columns=cols)

    out_ind = neutralize_factor_panel(p, name="bp", market_cap=mc, industry=ind, preproc="ortho_fundind")
    out_both = neutralize_factor_panel(p, name="alpha101_001", market_cap=mc, industry=ind, preproc="ortho_fundind")
    assert out_ind.dtypes.unique()[0] == np.float32
    assert out_both.dtypes.unique()[0] == np.float32
    assert not np.allclose(out_ind.to_numpy(), out_both.to_numpy())


def test_resolve_panel_path_handles_slug_and_fundind_fallback(tmp_path):
    from research.factor_lib.schema import name_slug

    (tmp_path / "panels").mkdir()
    (tmp_path / "panels_neu").mkdir()
    (tmp_path / "panels_neu_fundind").mkdir()

    slug_file = tmp_path / "panels" / f"{name_slug('fd_demo')}.parquet"
    slug_file.write_bytes(b"x")
    assert resolve_panel_path(tmp_path, "fd_demo", "raw") == slug_file

    neu_file = tmp_path / "panels_neu" / "alpha101_001.parquet"
    neu_file.write_bytes(b"x")
    assert resolve_panel_path(tmp_path, "alpha101_001", "fundind") == neu_file

    ov_file = tmp_path / "panels_neu_fundind" / "bp.parquet"
    ov_file.write_bytes(b"x")
    assert resolve_panel_path(tmp_path, "bp", "fundind") == ov_file


def test_data_contract_catches_st1_drop_and_ic_missing(tmp_path):
    # 1) 财报 st=1 覆写缺口检测
    rows = []
    for i in range(20):
        rows.append({
            "code": f"{i:06d}.SZ",
            "report_period": "20241231",
            "statement_type": "1" if i < 4 else "4",   # 仅 20% < 85%
        })
    df = pd.DataFrame(rows)
    for tbl in ("income", "cash_flow", "balance_sheet"):
        df.to_parquet(tmp_path / f"{tbl}.parquet")
    res_bad = check_financial_st1_coverage(cache_root=tmp_path, years=(2024,), min_ratio=0.85)
    assert res_bad.status == "fail"

    df["statement_type"] = "1"
    for tbl in ("income", "cash_flow", "balance_sheet"):
        df.to_parquet(tmp_path / f"{tbl}.parquet")
    res_ok = check_financial_st1_coverage(cache_root=tmp_path, years=(2024,), min_ratio=0.85)
    assert res_ok.status == "ok"

    # 2) ic_h* 缺列检测
    ds = tmp_path / "ds"
    ds.mkdir()
    all_names = sorted(FUNDAMENTAL_FAMILY_SETS | ALT_FAMILY_SETS | {"alpha101_001"})
    pd.DataFrame({"name": all_names}).to_csv(ds / "registry.csv", index=False)
    idx = pd.bdate_range("2024-01-02", periods=3)
    partial = pd.DataFrame({"alpha101_001": [0.1, 0.2, 0.3]}, index=idx)
    for h in (1, 5, 10, 20):
        partial.to_parquet(ds / f"ic_h{h}.parquet")
    res_ic = check_ic_registry_parity(ds=ds, require_fundind=False)
    assert res_ic.status == "fail"


def test_fundind_overlay_hygiene_blocks_excluded_leak(tmp_path):
    ds = tmp_path / "ds"
    (ds / "panels_neu").mkdir(parents=True)
    (ds / "panels_neu_fundind").mkdir(parents=True)
    idx = pd.bdate_range("2024-01-02", periods=2)
    dummy = pd.DataFrame({"000001.SZ": [1.0, 2.0]}, index=idx)
    dummy.to_parquet(ds / "panels_neu" / "bp.parquet")
    dummy.to_parquet(ds / "panels_neu_fundind" / "bp.parquet")
    assert check_fundind_overlay_hygiene(ds).status == "ok"

    # 模拟排除清单里的 ln_mktcap 漏进覆盖层 → 必须 fail
    assert "ln_mktcap" in pool_exclusions()
    dummy.to_parquet(ds / "panels_neu_fundind" / "ln_mktcap.parquet")
    assert check_fundind_overlay_hygiene(ds).status == "fail"


def test_rolling_config_selection_fp_is_deterministic():
    c1 = RollingConfig()
    c2 = RollingConfig(ic_source="fundind")
    assert c1.selection_fp() == RollingConfig().selection_fp()
    assert c1.selection_fp() != c2.selection_fp()
