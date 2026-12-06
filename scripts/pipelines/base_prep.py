"""基础面板重建（生产步骤）：复权价 / 市值 / 风格协变量 / 可交易掩码 / 基准。

产物落 ``reports/alla_rolling/_base``（**数据不是报告**：该目录是指向
``<factor_library>/all_a_2018_2026/base`` 的 junction，``evaluation.caliber``、
``monitoring``、若干 builder 直接读它）。读侧路径真源即
:data:`research.alla_common.BASE_DIR`，本模块复用同一常量、不另立字面量。

产物清单
--------
* ``open_adj`` / ``vwap_adj`` / ``close_adj`` / ``close_raw`` —— 后复权 OHLC 与原始收盘
* ``market_cap`` —— 未复权 close × 总股本（市场真实口径）
* ``industry`` / ``cov_*`` —— 申万一级与风格协变量（中性化用）
* ``tradable_mask`` / ``buyable_mask`` / ``sellable_mask`` —— ``execution_lag=1`` 口径
* ``tradable_mask_same_day`` / ``buyable_mask_same_day`` / ``sellable_mask_same_day``
  —— ``execution_lag=0`` 口径
* ``bench_index`` / ``bench_eqw`` —— 上证指数与全A等权

掩码恒生成**两份**，各自绑定一种成交口径，不提供取样日开关：
``lag=1`` 那份 ``mask[T]`` = T 与 T+1 都可交易，只用于选股 / 标签过滤（对称
掩码会把卖不出的票也剔掉）；方向掩码供回测引擎在**成交日那一行**做「不可买
不加仓 / 不可卖不减仓」的单边约束（不可交易 ≠ 目标权重 0，见
``data/tradability.py`` 的执行口径铁律）。混用取样日会引入未来状态或漏剔。

归属
----
2026-12-06 从 ``rolling_grid_alla.stage_prep`` 抽出：盘后日更曾经直接调
``rolling_grid_alla --stage prep``，让生产链绑在一个 1800 行的实验脚本上
（改实验脚本可能静默改坏生产面板）。现方向相反——实验脚本 ``--stage prep``
委托本模块，生产链只依赖本文件（``data/`` + ``config/`` + ``factor/``，加一个
路径常量 ``research.alla_common.BASE_DIR``，该模块本就是出榜脚本的公共件）。
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pandas as pd

from config import Config
from data.atomic_io import write_parquet_atomic
from data.cache import DataCache
from data.cache_helpers import load_index_returns
from data.industry import IndustryClassification
from data.market_cap import build_shares_panel
from data.offline import OfflineQuietDataSource
from data.tradability import build_tradable_masks
from factor.preprocessing import build_style_covariates
from research.alla_common import BASE_DIR
from scripts.common.cli_common import setup_logging

log = setup_logging("base_prep")

#: 面板起点（因子面板预热后）；基准与行情都从此之后截取。
PANEL_BEGIN = 20160701


def _warn_duplicate_base(base: Path) -> None:
    """prep 前检查：其他臂的 ``_base`` 是否与本臂完全相同（只读，永不阻断）。

    本函数产物与 ``--preproc`` / ``--ablation`` 无关，因此各实验臂的 ``_base/``
    内容字节级相同、纯属重复（实测四臂 14 文件 md5 全等）。历史教训：删臂时
    主产物删干净了，``_base/`` 却因每次 prep 都重建而长期潜伏（``mixed`` /
    ``nofund`` 各残留 446MB）。这里只做提示，不自动删除——删除仍由人工确认。

    代价：md5 一遍约 446MB × N 臂，数秒级；仅在 prep 时发生，可接受。
    """
    import hashlib

    def _digest(fp: Path) -> str:
        h = hashlib.md5()
        with open(fp, "rb") as fh:
            while True:
                b = fh.read(1 << 20)
                if not b:
                    break
                h.update(b)
        return h.hexdigest()

    reports = base.parent.parent
    if not reports.is_dir():
        return
    # 只比对一个有代表性的中等大小文件，避免全量 md5 拖慢 prep
    probe = "tradable_mask.parquet"
    mine = base / probe
    if not mine.exists():
        return  # 本臂首建，无重复可言
    my_sum = _digest(mine)

    dups: list[str] = []
    mine_resolved = base.resolve()
    for arm_dir in sorted(p for p in reports.iterdir() if p.is_dir()):
        other = arm_dir / "_base"
        # 用 resolve() 比较，避免相对/绝对、`..`、大小写等写法差异导致自比较失效
        if other.resolve() == mine_resolved or not (other / probe).exists():
            continue
        if _digest(other / probe) == my_sum:
            dups.append(arm_dir.name)

    if dups:
        log.warning(
            "⚠️ %s/_base 与以下臂的 _base 内容相同（纯重复，可安全删除以省 %s 每份）：%s。"
            " 结论：prep 产物与 --preproc 无关，各臂 _base 必然一致；"
            "已归档的臂可在确认无引用后删除其 _base/。",
            base.parent.name, "约 446MB", ", ".join(dups),
        )


def build_base_panels(begin: int = PANEL_BEGIN) -> Path:
    """构建 ``_base`` 全部面板，返回落盘目录。

    Args:
        begin: 面板起始日（``YYYYMMDD``）；默认 20160701（因子面板预热后）。
    """
    t0 = time.time()
    base = Path(BASE_DIR)
    _warn_duplicate_base(base)
    base.mkdir(parents=True, exist_ok=True)
    cache_root = Path(str(Config.cache()["root"]))

    daily = pd.read_parquet(cache_root / "daily_all_a.parquet")
    daily.index = daily.index.set_levels(
        daily.index.levels[0].normalize(), level=0)
    daily = daily[daily.index.get_level_values(0) >= pd.Timestamp(str(begin))]
    d = daily.reset_index()
    d["date"] = d["date"].dt.normalize()

    def _panel(col):
        return d.pivot(index="date", columns="code", values=col).sort_index()

    o, hi, lo, c = _panel("open"), _panel("high"), _panel("low"), _panel("close")
    v = _panel("volume")
    raw_close = c.copy()

    amt = _panel("amount")
    bf = pd.read_parquet(cache_root / "backward_factor.parquet")
    bf = bf[[x for x in c.columns if x in bf.columns]]
    f = bf.reindex(index=c.index, columns=c.columns).ffill()
    for pnl in (o, hi, lo, c):
        pnl[:] = pnl.values * f.values
    # 次日执行价模式的执行价面板：开盘价 / 当日 VWAP（amount/volume × 后复权）
    vwap_adj = ((amt / v.replace(0, np.nan)) * f).astype(np.float32)
    vwap_adj = vwap_adj.replace([np.inf, -np.inf], np.nan)
    write_parquet_atomic(o.astype(np.float32), base / "open_adj.parquet")
    write_parquet_atomic(vwap_adj, base / "vwap_adj.parquet")
    log.info("复权面板: %d 日 × %d 股（%s ~ %s）", len(c), c.shape[1],
             c.index[0].date(), c.index[-1].date())
    write_parquet_atomic(c.astype(np.float32), base / "close_adj.parquet")
    write_parquet_atomic(raw_close.astype(np.float32), base / "close_raw.parquet")

    # 市值（未复权 close × 总股本，市场真实口径）
    eq = pd.read_parquet(cache_root / "equity_structure.parquet")
    shares = build_shares_panel(eq, c.index, c.columns)
    mktcap = (shares * raw_close).astype(np.float32)
    write_parquet_atomic(mktcap, base / "market_cap.parquet")
    log.info("市值面板完成（覆盖 %.2f）", float(mktcap.notna().mean().mean()))

    # 风格协变量（中性化用）
    cache = DataCache(OfflineQuietDataSource())
    industry = IndustryClassification(cache, level=1).get_industry_panel(
        list(c.columns), c.index)
    write_parquet_atomic(industry, base / "industry.parquet")
    cov = build_style_covariates(
        {"close": c, "volume": v, "tot_share": shares},
        market_cap_panel=mktcap, industry_panel=industry)
    for k, pnl in cov.items():
        if k == "industry":
            write_parquet_atomic(pnl, base / f"cov_{k}.parquet")   # 字符串行业代码，原样保存
        else:
            write_parquet_atomic(pnl.astype(np.float32), base / f"cov_{k}.parquet")
    log.info("风格协变量: %s", list(cov))

    # 可执行性掩码（涨跌停封板/停牌/ST；状态表 2019 起，2018 视为可交易）
    # 两份、各自绑定成交口径：lag=1 给 T+1 成交（open/vwap），lag=0 给 T 日成交。
    # 每份同时落**方向掩码**（buyable/sellable）——回测引擎按方向冻结持仓，
    # 对称掩码只用于选股/标签过滤（见 data/tradability.py 的执行口径铁律）。
    b1, s1 = build_tradable_masks(c, bwd=f, cache_root=str(cache_root),
                                  execution_lag=1)
    mask = b1 & s1
    write_parquet_atomic(mask, base / "tradable_mask.parquet")
    write_parquet_atomic(b1, base / "buyable_mask.parquet")
    write_parquet_atomic(s1, base / "sellable_mask.parquet")
    b0, s0 = build_tradable_masks(c, bwd=f, cache_root=str(cache_root),
                                  execution_lag=0)
    write_parquet_atomic(b0 & s0, base / "tradable_mask_same_day.parquet")
    write_parquet_atomic(b0, base / "buyable_mask_same_day.parquet")
    write_parquet_atomic(s0, base / "sellable_mask_same_day.parquet")
    log.info("可执行掩码: T+1 口径不可交易占比 %.4f", float((~mask).mean().mean()))

    # 基准：上证指数 + 全A等权
    bench_index = Config.benchmarks()["all_a"]
    idx_ret = load_index_returns(bench_index, begin=int(str(begin)[:8]), real=True)
    if idx_ret is None:
        raise RuntimeError("上证指数基准不可用（index_daily 缓存缺失）")
    write_parquet_atomic(idx_ret.to_frame("ret"), base / "bench_index.parquet")
    eqw = c.pct_change(fill_method=None).mean(axis=1)
    write_parquet_atomic(eqw.to_frame("ret"), base / "bench_eqw.parquet")
    log.info("基准: 指数 %d 日 / 等权 %d 日（%s ~ %s）", len(idx_ret), len(eqw),
             idx_ret.index[0].date(), eqw.index[-1].date())
    log.info("prep 完成 %.0fs", time.time() - t0)
    return base


def main() -> None:
    import argparse

    ap = argparse.ArgumentParser(description="基础面板重建（复权价/掩码/基准）")
    ap.add_argument("--begin", type=int, default=PANEL_BEGIN,
                    help=f"面板起始日 YYYYMMDD（默认 {PANEL_BEGIN}）")
    args = ap.parse_args()
    build_base_panels(begin=args.begin)


if __name__ == "__main__":
    main()
