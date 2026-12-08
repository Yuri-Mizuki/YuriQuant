"""截面池排除清单（``config/factor_pool.yaml``）的守护测试。

为什么值得单独测
----------------
排除清单是**静默生效**的：名字写错一个字符，那个因子就照旧进池，
而症状（假面板）只在跑完几小时回测后才看得见。所以这里锁三件事：

1. 文件能被解析，且没有重复项；
2. 每个被排除的名字**真的存在于 registry.csv**（防止拼写漂移）；
3. `pool_exclusions` 的缓存与合并语义正确。
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from research import factor_pool as fp
from scripts.pipelines import rolling_grid_alla as rga

ROOT = Path(__file__).resolve().parents[2]
REGISTRY = Path("E:/data/factor_library/all_a_2018_2026/registry.csv")


@pytest.fixture(autouse=True)
def _clear_cache():
    """每个用例前后清池缓存，避免互相污染。"""
    fp.clear_pool_exclusions_cache()
    yield
    fp.clear_pool_exclusions_cache()


def test_pool_file_exists():
    assert (ROOT / "config" / "factor_pool.yaml").exists()


def test_pool_entries_are_unique_and_nonempty():
    names = rga.pool_exclusions()
    assert len(names) == 10, f"预期 10 个永久排除因子（8 结构无效 + limit_pos + ln_mktcap），实得 {len(names)}：{sorted(names)}"
    assert all(n.strip() == n and n for n in names)


def test_every_pool_name_exists_in_registry_or_rejected():
    """拼错一个名字 = 排除静默失效。registry 不在本机时跳过（不误报红）。

    🚨 允许「不在 registry 但被入库闸拒过」：两者是不同机制、不同时点——
    入库闸在写 registry 之前拦（统计判据），排除清单在 select 之前拦（设计判定）。
    `alt_macro_*` 下次重建会被闸门拒收、从 registry 消失，但清单里仍要留着：
    一旦某个数据态重建时 registry 复用了旧快照，清单是最后一道防线。
    """
    if not REGISTRY.exists():
        pytest.skip("registry.csv 不在本机")
    reg = set(pd.read_csv(REGISTRY, usecols=["name"])["name"])
    rej = set()
    for p in REGISTRY.parent.glob("factor_stats_*_rejected.jsonl"):
        for line in p.read_text(encoding="utf-8").splitlines():
            try:
                rej.add(json.loads(line)["name"])
            except (ValueError, KeyError):
                continue
    missing = sorted(rga.pool_exclusions() - reg - rej)
    assert not missing, f"排除清单里有不认识的名字（拼错？）：{missing}"


def test_pool_matches_known_structural_fakes():
    """名单必须与审查结论一致（6 广播 + 2 常数 + limit_pos + ln_mktcap）。"""
    expect = {
        "alt_macro_chn_surprise_str_5d", "alt_macro_surprise_neg_cnt_1d",
        "alt_macro_surprise_pos_cnt_1d", "alt_macro_surprise_str_5d",
        "alt_macro_surprise_net_20d", "alt_macro_imp3_cnt_20d",
        "alpha360_CLOSE0", "alpha360_VOLUME0",
        "limit_pos", "ln_mktcap",
    }
    assert rga.pool_exclusions() == expect
    assert "float_ratio" not in rga.pool_exclusions()


def test_pool_excludes_interaction_term_not_in_list():
    """反例：宏观 × 个股波动是真截面因子，**不能**被一起扫掉。"""
    assert "alt_macro_surprise_str5_x_vol20" not in rga.pool_exclusions()


def test_pool_is_cached():
    first = rga.pool_exclusions()
    assert rga.pool_exclusions() is first


def test_utr_panel_neutralizes_market_cap_residual():
    """utr_panel 必须对 log(市值) 取残差而非返回拟合值。

    构造与 log(市值) 正交的换手率差异：若退化为拟合值，两组换手率截然不同的
    股票在相同市值下得分会完全相同；正确取残差时 UTR 必须显著区分换手稳定性。
    """
    import numpy as np
    import pandas as pd

    from factor.factor_dict_factors import utr_panel

    rng = np.random.default_rng(11)
    idx = pd.bdate_range("2024-01-02", periods=30)
    cols = [f"{i:06d}.SZ" for i in range(60)]
    cap = pd.DataFrame(
        np.tile(np.exp(np.linspace(21.0, 25.0, len(cols))), (len(idx), 1)),
        index=idx, columns=cols,
    )
    # 偶数列低波动低换手、奇数列高波动高换手，与单调递增的 log(市值) 完全正交
    base = np.full((len(idx), len(cols)), 0.02)
    base[:, 0::2] += rng.normal(0.0, 0.001, size=(len(idx), 30))
    base[:, 1::2] += 0.05 + rng.normal(0.0, 0.02, size=(len(idx), 30))
    turnover = pd.DataFrame(np.clip(base, 1e-4, None), index=idx, columns=cols)

    utr = utr_panel(turnover, cap, window=20)
    last = utr.iloc[-1].dropna()
    assert len(last) == len(cols)
    # 若误返回 X @ beta，偶奇相邻列得分几乎无差（≈0）；正确取残差时偶奇两组得分显著分离
    assert abs(last.iloc[0::2].mean() - last.iloc[1::2].mean()) > 0.25
