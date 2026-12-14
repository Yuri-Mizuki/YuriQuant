"""议价能力因子族（bargain）——招商《波特五力的投资全解析》第二章口径。

来源：招商证券 任瞳/刘凯，2026-03-10，《基于波特五力的投资全解析——基本面量化
系列研究之五》第 8-11 页。「购买者议价能力」维度下的营运资本结构因子。

只取**主表可算**的部分（附注类：前五大客户/供应商集中度、组合计提坏账准备、
技术类无形资产、员工学历、政府补助一律不做——本项目无附注数据源，且独立复现
显示五项齐全的股票日均仅剩 ~200 只，样本不足以支撑截面因子）。

产出 5 个面板：
  ① recv_ratio     应收账款占比 = (应收票据+应收账款)/单季营收          方向：反向
  ② recv_stab      应收账款占比稳定性 = -std(过去12个报告期占比)        方向：正向
  ③ pay_stab       应付账款占比稳定性 = -std(过去12个报告期应付/单季成本) 方向：正向
  ④ cash_content   利润现金含量 = CFO_TTM/经营性利润_TTM（分母<=0 剔除） 方向：正向
  ⑤ cash_stab      利润现金含量稳定性 = -std(过去12个报告期现金含量)     方向：正向

口径细节（与报告对齐 + 本项目落地差异）：
- 营收/成本取**单季**（利润表为年初至今累计值，见 data.fundamental.add_single_quarter）；
  资产负债表科目为期末余额，直接用。
- 稳定性严格取 12 个报告期（「过去三年各对应报告期」），min_periods=12，
  且额外要求窗口内报告期连续 11 个季度（防中间跳期把 std 算稀）。
- 「经营性利润 = 营业利润 + 财务费用 - 投资收益 - 公允价值变动收益」，本项目
  income 缓存**无公允价值变动收益列**，只减前三项；该项占比小，口径差记录在此。
- 应收合计 = ACC_RECEIVABLE（缺失回退同口径 ACCT_RECEIVABLE）+ NOTES_RECEIVABLE
  （缺失填 0）。已核对：ACC/ACCT 两者 corr(log)=0.985、中位比 0.987 属重复列；
  NOTES_RECEIVABLE 中位仅为应收账款的 4.7%，是**分项**不是合计，相加不重复。
- 现金含量按报告自身披露的经验修正：分子分母都用 TTM，分母<=0 的个股剔除。

用法:
    python -m scripts.builders.build_alla_bargain_factors            # 单机
    python -m scripts.builders.build_alla_bargain_factors --resume
    python -m scripts.builders.build_alla_bargain_factors --only recv_stab
"""
from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from data.atomic_io import write_parquet_atomic  # noqa: E402
from scripts.common.cli_common import setup_logging  # noqa: E402

log = setup_logging("build_alla_bargain")
from scripts.builders import common  # noqa: E402
from scripts.builders.common import HORIZONS, IC_CODE_STRIDE  # noqa: E402

DATASET = "all_a_2018_2026"

#: 稳定性回看期数（12 个报告期 = 过去三年）
STAB_WINDOW = 12

from data.fundamental import (  # noqa: E402
    add_single_quarter,
    add_ttm_yoy,
    load_panels,
)
from scripts.builders.build_alla_constructed_factors import pit, safe  # noqa: E402


def _pit32(df, cal_idx, codes, field):
    """PIT 展开 + float32（本 builder 面板多，峰值内存敏感）。"""
    return pit(df, cal_idx, codes, field).astype(np.float32)


def _stab(d: pd.DataFrame, col: str, out: str) -> pd.DataFrame:
    """负标准差稳定性因子：过去 STAB_WINDOW 个报告期的 std×(-1)。

    要求窗口内 12 个报告期**连续**（季度序号跨度正好 11），防跳期把 std 算稀。
    """
    d = d.dropna(subset=["report_period", col]).copy()
    d = d.sort_values(["code", "report_period"])
    d["_qord"] = (d["report_period"].dt.year * 4
                  + (d["report_period"].dt.month - 1) // 3)
    g = d.groupby("code", group_keys=False)
    std = g[col].transform(lambda s: s.rolling(STAB_WINDOW,
                                               min_periods=STAB_WINDOW).std())
    span = g["_qord"].transform(lambda s: s - s.shift(STAB_WINDOW - 1))
    d[out] = np.where(span == (STAB_WINDOW - 1), -std, np.nan)
    return d.drop(columns=["_qord"])


def build_panels(inc, bal, cfo, codes, cal_idx):
    panels: dict[str, pd.DataFrame] = {}

    # ---- 利润表：单季营收/成本 + TTM 链 ----
    inc = add_single_quarter(inc, "OPERA_REV", "REV_SQ")
    inc = add_single_quarter(inc, "LESS_OPERA_COST", "COST_SQ")
    inc = add_ttm_yoy(inc, "OPERA_PROFIT", "OPR_PROFIT_TTM", None)
    inc = add_ttm_yoy(inc, "LESS_FIN_EXP", "FIN_EXP_TTM", None)
    inc = add_ttm_yoy(inc, "PLUS_NET_INV_INC", "INV_INC_TTM", None)
    # 经营性利润 TTM = 营业利润 + 财务费用 - 投资收益（- 公允价值变动，本项目缺字段）
    inc["OPR_P_TTM"] = (inc["OPR_PROFIT_TTM"].fillna(0.0)
                        + inc["FIN_EXP_TTM"].fillna(0.0)
                        - inc["INV_INC_TTM"].fillna(0.0))

    inc_k = inc[["code", "ann_date", "report_period", "REV_SQ", "COST_SQ",
                 "OPR_P_TTM"]].dropna(subset=["report_period"])
    inc_k = inc_k.drop_duplicates(subset=["code", "report_period"], keep="last")

    # ---- 资产表：应收/应付合计（分项相加，票据缺失填 0） ----
    bal = bal.copy()
    acc = bal["ACC_RECEIVABLE"].where(
        bal["ACC_RECEIVABLE"].notna(), bal["ACCT_RECEIVABLE"])
    notes_r = (bal["NOTES_RECEIVABLE"].fillna(0.0)
               if "NOTES_RECEIVABLE" in bal.columns else 0.0)
    notes_p = (bal["NOTES_PAYABLE"].fillna(0.0)
               if "NOTES_PAYABLE" in bal.columns else 0.0)
    bal["_RECV"] = acc + notes_r
    bal["_PAY"] = bal["ACCT_PAYABLE"] + notes_p
    bal_k = bal[["code", "ann_date", "report_period", "_RECV", "_PAY"]].dropna(
        subset=["report_period"])
    bal_k = bal_k.drop_duplicates(subset=["code", "report_period"], keep="last")
    bal_k = bal_k.rename(columns={"ann_date": "_ann_bal"})

    # ---- 现金流量表：CFO TTM ----
    cfo = add_ttm_yoy(cfo, "NET_CASH_FLOWS_OPERA_ACT", "CFO_TTM", None)
    cfo_k = cfo[["code", "ann_date", "report_period", "CFO_TTM"]].dropna(
        subset=["report_period"])
    cfo_k = cfo_k.drop_duplicates(subset=["code", "report_period"], keep="last")
    cfo_k = cfo_k.rename(columns={"ann_date": "_ann_cfo"})

    # ---- 按 (code, report_period) 合并；ann_date 取三者较晚者（保守防前视） ----
    m = inc_k.merge(bal_k, on=["code", "report_period"], how="left")
    m = m.merge(cfo_k, on=["code", "report_period"], how="left")
    m["ann_date"] = m[["ann_date", "_ann_bal", "_ann_cfo"]].max(axis=1)
    m = m.drop(columns=["_ann_bal", "_ann_cfo"])

    # ---- ①② 应收账款占比 + 稳定性 ----
    m["RECV_RATIO"] = safe(m["_RECV"], m["REV_SQ"].where(m["REV_SQ"] > 0))
    # 逐期占比极值（营收趋零时爆表）先截断，再进 std
    m["RECV_RATIO"] = m["RECV_RATIO"].clip(-5.0, 20.0)
    panels["recv_ratio"] = _pit32(m, cal_idx, codes, "RECV_RATIO")
    m = _stab(m, "RECV_RATIO", "RECV_STAB")
    panels["recv_stab"] = _pit32(m, cal_idx, codes, "RECV_STAB")

    # ---- ③ 应付账款占比稳定性 ----
    m["PAY_RATIO"] = safe(m["_PAY"], m["COST_SQ"].where(m["COST_SQ"] > 0))
    m["PAY_RATIO"] = m["PAY_RATIO"].clip(-5.0, 20.0)
    m = _stab(m, "PAY_RATIO", "PAY_STAB")
    panels["pay_stab"] = _pit32(m, cal_idx, codes, "PAY_STAB")

    # ---- ④⑤ 利润现金含量 + 稳定性（分母<=0 剔除） ----
    m["CASH_CONTENT"] = safe(m["CFO_TTM"],
                             m["OPR_P_TTM"].where(m["OPR_P_TTM"] > 0))
    m["CASH_CONTENT"] = m["CASH_CONTENT"].clip(-10.0, 10.0)
    panels["cash_content"] = _pit32(m, cal_idx, codes, "CASH_CONTENT")
    m = _stab(m, "CASH_CONTENT", "CASH_STAB")
    panels["cash_stab"] = _pit32(m, cal_idx, codes, "CASH_STAB")

    return panels


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--only", nargs="+", default=None, help="只构建指定因子")
    args = ap.parse_args()

    from config import Config
    from stats.ic import calc_ic_series

    lib_root = Path(str(Config.get()["factor_library"]["root"]))
    ds_dir = lib_root / DATASET
    panels_dir = ds_dir / "panels"
    panels_dir.mkdir(parents=True, exist_ok=True)
    stats_path = ds_dir / "factor_stats_bargain.jsonl"
    done = {json.loads(ln)["name"] for ln in
            stats_path.read_text(encoding="utf-8").splitlines() if ln.strip()} \
        if args.resume and stats_path.exists() else set()

    close_adj, close_raw, income, balance, cashflow, equity, dividend = \
        load_panels()
    del equity, dividend
    # 瘦身：income 107 列 / balance 176 列，只留本族用到的
    income = income[["code", "ann_date", "report_period", "OPERA_REV",
                     "LESS_OPERA_COST", "OPERA_PROFIT", "LESS_FIN_EXP",
                     "PLUS_NET_INV_INC"]].reset_index(drop=True)
    balance = balance[["code", "ann_date", "report_period", "ACC_RECEIVABLE",
                       "ACCT_RECEIVABLE", "NOTES_RECEIVABLE", "ACCT_PAYABLE",
                       "NOTES_PAYABLE"]].reset_index(drop=True)
    cashflow = cashflow[["code", "ann_date", "report_period",
                         "NET_CASH_FLOWS_OPERA_ACT"]].reset_index(drop=True)
    gc.collect()

    fwd = {h: close_adj.pct_change(h, fill_method=None).shift(-h)
           for h in HORIZONS}
    ic_codes = close_adj.columns[::IC_CODE_STRIDE]

    names_all = ["recv_ratio", "recv_stab", "pay_stab", "cash_content",
                 "cash_stab"]
    if args.only:
        names_all = [n for n in names_all if n in set(args.only)]
    labels = {
        "recv_ratio": "应收账款占比(应收票据+应收账款)/单季营收(反向)",
        "recv_stab": "应收账款占比稳定性-过去12期std(正向)",
        "pay_stab": "应付账款占比稳定性-过去12期std(正向)",
        "cash_content": "利润现金含量=CFO_TTM/经营性利润TTM(正向)",
        "cash_stab": "利润现金含量稳定性-过去12期std(正向)",
    }

    panels = build_panels(income, balance, cashflow, close_adj.columns,
                          close_adj.index)
    t0 = time.time()
    for i, name in enumerate([n for n in names_all if n in panels], 1):
        if name in done:
            continue
        p = panels[name].fillna(np.nan).astype(np.float32)
        p = p.replace([np.inf, -np.inf], np.nan).clip(*common.CLIP["WIDE"])
        write_parquet_atomic(p, panels_dir / f"{name}.parquet")
        cov = float(p.notna().mean().mean())
        ic = {h: calc_ic_series(p[ic_codes], fwd[h]).astype(np.float32)
              for h in HORIZONS}
        row = {"name": name, "set": "fundamental",
               "label": labels.get(name, name), "coverage": cov,
               **{f"ic_mean_h{h}": float(ic[h].mean()) for h in HORIZONS}}
        with stats_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
        log.info("[%d/%d] %s cov=%.3f ic_h1=%+.4f ic_h20=%+.4f | %.0fs",
                 i, len(names_all), name, cov, row["ic_mean_h1"],
                 row["ic_mean_h20"], time.time() - t0)

    common.merge_outputs(ds_dir, 'bargain', skip_existing=True,
                         empty_log='无 bargain 因子统计产出')
    log.info("议价能力因子族完成 %.0fs", time.time() - t0)


if __name__ == "__main__":
    main()
