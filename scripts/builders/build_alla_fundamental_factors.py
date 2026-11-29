"""全A财务报表基本面因子面板（B族）→ 并入 all_a_2018_2026 数据集。

背景（2026-09-03）：A族（股东结构行为）已就位并入 all_a_2018_2026，但完整
"基本面族"还缺财务报表维度（价值/质量/成长/规模/杠杆/周转，以及分红类）。
本脚本在全A尺度（含退市，财务四表已回补到 5810 主清单本地 parquet）
构建 B族因子，并 append 进 registry.csv 与 ic_h{1,5,10,20}.parquet，使滚动实验
select 阶段能把它们纳入特征候选池（量价之外的价值/质量/成长信息维度）。

因子清单（财务口径与 build_fundamental_factors 严格一致，PIT 到日频）：
  规模      : ln_mktcap / float_mktcap / float_ratio
  价值      : ep_ttm / bp / sp_ttm / pcf_ttm / pcf / fcf_yield / netcf_yield / peg
  分红      : div_yield / div_yield_ttm / div_payout_ratio
  质量      : roe_ttm / roa_ttm / gross_margin / net_margin / accruals / roic_ttm
               / fin_exp_ratio_ttm / asset_turnover_ttm / inv_turnover_ttm / recv_turnover_ttm
  成长      : rev_growth_yoy / np_growth_yoy / np_growth_sq_yoy / np_growth_sq_qoq
               / rev_growth_sq_yoy / rev_growth_sq_qoq / oppro_growth_sq_yoy
               / oppro_growth_sq_qoq / np_ded_growth_ttm_yoy / cfo_growth_ttm_yoy
  杠杆      : leverage
（与 A族股东结构不重叠；股东户数/十大股东因子由 A族 build_alla_holder_factors 承担）

口径：
- 财务长表加 TTM / 同比 / 单季列；用 build_pit_panel(ann_date 前向填充) 展开到交易日；
- 市值 = 期末总股本(TOT_SHARE) × 未复权收盘价（与 build_fundamental_factors 一致）；
- 面板 date×code float32，从 2016-07-01 起与现有 ic_h 索引对齐；
- IC 用次日/未来 1/5/10/20 日 Spearman（与量价 calc_ic_series 同口径），抽稀取列。

用法:
    python -m scripts.builders.build_alla_fundamental_factors            # 单机
    python -m scripts.builders.build_alla_fundamental_factors --resume   # 断点续跑
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from data.atomic_io import write_parquet_atomic  # noqa: E402
from data.fundamental import (  # noqa: E402
    CLIP_LEVEL,
    CLIP_RATIO,
    DATASET,
    LEVEL_FACTORS,
    build_fundamental_panels,
    load_panels,
)
from scripts.builders import common  # noqa: E402
from scripts.builders.common import HORIZONS, IC_CODE_STRIDE  # noqa: E402
from scripts.common.cli_common import setup_logging  # noqa: E402

log = setup_logging("build_alla_fundam")


# ---------------------------------------------------------------------------
# 主流程 & 合并
# ---------------------------------------------------------------------------
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()

    from config import Config
    from stats.ic import calc_ic_series

    lib_root = Path(str(Config.get()["factor_library"]["root"]))
    ds_dir = lib_root / DATASET
    panels_dir = ds_dir / "panels"
    panels_dir.mkdir(parents=True, exist_ok=True)
    stats_path = ds_dir / "factor_stats_fundamental.jsonl"
    done = {json.loads(line)["name"] for line in
            stats_path.read_text(encoding="utf-8").splitlines() if line.strip()} \
        if args.resume and stats_path.exists() else set()

    close_adj, close_raw, income, balance, cashflow, equity, dividend = load_panels()
    codes = close_adj.columns
    cal_idx = close_adj.index
    fwd = {h: close_adj.pct_change(h, fill_method=None).shift(-h) for h in HORIZONS}
    ic_codes = close_adj.columns[::IC_CODE_STRIDE]

    labels = {
        "ln_mktcap": "对数市值", "float_mktcap": "流通市值", "float_ratio": "流通比例",
        "ep_ttm": "盈利收益率EP", "bp": "账面市值比", "sp_ttm": "营收市值比",
        "pcf_ttm": "市现率TTM", "pcf": "市现率", "fcf_yield": "自由现金流率",
        "netcf_yield": "净现金流率", "peg": "PEG", "div_yield": "股息率",
        "div_yield_ttm": "股息率TTM", "div_payout_ratio": "股利支付率",
        "roe_ttm": "ROE", "roa_ttm": "ROA", "gross_margin": "毛利率",
        "net_margin": "净利率", "accruals": "应计利润", "roic_ttm": "ROIC",
        "fin_exp_ratio_ttm": "财务费用率", "asset_turnover_ttm": "资产周转率",
        "inv_turnover_ttm": "存货周转率", "recv_turnover_ttm": "应收周转率",
        "leverage": "财务杠杆", "rev_growth_yoy": "营收同比", "np_growth_yoy": "净利同比",
        "np_growth_sq_yoy": "净利单季同比", "np_growth_sq_qoq": "净利单季环比",
        "rev_growth_sq_yoy": "营收单季同比", "rev_growth_sq_qoq": "营收单季环比",
        "oppro_growth_sq_yoy": "营业利润单季同比", "oppro_growth_sq_qoq": "营业利润单季环比",
        "np_ded_growth_ttm_yoy": "扣非净利增速TTM同比",
        "cfo_growth_ttm_yoy": "经营现金流增速TTM同比",
    }

    panels = build_fundamental_panels(close_raw, cal_idx, codes, income, balance,
                                      cashflow, equity, dividend)

    t0 = time.time()
    for i, name in enumerate(sorted(panels), 1):
        if name in done:
            continue
        p = panels[name].fillna(np.nan).astype(np.float32)
        p = p.replace([np.inf, -np.inf], np.nan)
        # 水平量走物理边界裁剪，比率走 ±CLIP_RATIO——混用会把水平量削成常数
        lo, hi = CLIP_LEVEL if name in LEVEL_FACTORS else (-CLIP_RATIO, CLIP_RATIO)
        p = p.clip(lo, hi)
        write_parquet_atomic(p, panels_dir / f"{name}.parquet")

        cov = float(p.notna().mean().mean())
        ic = {h: calc_ic_series(p[ic_codes], fwd[h]).astype(np.float32) for h in HORIZONS}
        row = {"name": name, "set": "fundamental",
               "label": labels.get(name, name), "coverage": cov,
               **{f"ic_mean_h{h}": float(ic[h].mean()) for h in HORIZONS}}
        with stats_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
        log.info("[%d/%d] %s cov=%.2f ic_h1=%+.4f | %.0fs", i, len(panels),
                 name, cov, row["ic_mean_h1"], time.time() - t0)

    common.merge_outputs(ds_dir, 'fundamental', skip_existing=False, empty_log='无基本面因子统计产出')
    log.info("B族财务报表基本面因子构建完成 %.0fs", time.time() - t0)


if __name__ == "__main__":
    main()
