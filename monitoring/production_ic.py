"""生产口径每日 IC / 风格暴露监控（全A · dingban 定版口径 · fundind 预处理）。

问题
----
``monitoring/`` 现有链路监控的是因子库数据集（``hs300_2022_2025``），其行情源
``daily_hs300.parquet`` 自 2026-08-21 起停更；而生产在跑的是**全A**口径
（``scripts/pipelines/alla_daily_rank.py``）。两条链路互不相干 —— 生产模型
实际上**没有任何按日推进的 IC 记录**，无法区分「单日噪音」与「持续退化」。

本模块把生产口径接到一条按日推进的时间序列上，且历史段与每日段**共用同一段
指标代码**，可直接拼成一条序列：

- 历史种子（**2026-10-17 起**）：``reports/monitoring/
  seed_dingban_h1020slow.parquet`` —— 生产口径复合信号（fundind 快 h1020
  等权 ⊕ 慢信号 s0.5）由 ``scripts/reporting/build_monitor_seed.py`` **现场
  构造**（快信号 = ``wrank_avg`` 加权重构、慢信号 = ``build_slow_panel``
  trailing 24 月 ICIR，与 ``cheap_lever_revalidate_920`` 同口径；日后切
  v1w2-cheap 时以 ``--h1-weight 0.125`` 重建），配
  ``reports/alla_rolling_ortho920fundind/_base/`` 的复权价与风格协变量。
  历史口径沿革：882 ens_h1h5（10-10 前）→ dingban defv 榜（10-10~10-16，
  存在 882→dingban 断点）→ dingban 种子（10-17 起，全序列同口径重算）。
- 每日增量：``reports/alla_daily_defv/ranking_<ds>.csv``（当日出榜打分）
  + 本地行情缓存。

产物
----
``reports/monitoring/production_ic_daily.csv``（按 ``predict_date`` 幂等覆盖）。
``source`` 列动态划分：``predict_date <= hist pred 面板末日`` → ``backtest``，
否则 → ``live``（不再硬编码日期，口径切换日变动会自动跟随）。

口径
----
- 收益：后复权 close 的 T→T+1 收益（信号 T 日收盘产生、T+1 收盘计收益）。
- ``ic_raw`` = 每日截面 Spearman(score, 次日收益)。
- ``ic_neutral`` = 先用 :func:`factor.preprocessing.neutralize` 对当日 score 做
  五风格中性化（size/industry/mom/vol/turn）取残差，再算 Spearman。
- ``style_exposure_ratio`` = ``1 − ic_neutral / ic_raw``（raw IC 被风格解释的比例）。
- ``signal_mktcap_spearman`` = 逐日截面 Spearman(score, size)。信号-市值漂移
  监控（国泰海通多粒度 DL 复盘 → 方案 D①）：多粒度因子 2026 失效的病根即此
  漂移（研报口径 corr 与市值 −0.3 且逐年偏移）。本项目因子层已全正交，但 gbdt
  非线性组合可能重新长出市值暴露，故须逐年监控。注意：``cov["size"]`` 是 raw
  市值面板（log 只在 neutralize 内部做），与 882 口径一次性诊断
  （中性化面板）存在系统差——
  raw 口径语义更直接，红牌判据看**逐年恶化趋势**而非绝对值对齐。
- ``z_*`` = 组合持仓在对应风格上的横截面 z 均值（事前可算，不需未来收益）。

注意
----
历史段种子 = **生产口径复合信号**（``seed_dingban_h1020slow.parquet``：fundind 快
h1020 等权 ⊕ 慢信号 s0.5，由 ``build_monitor_seed.py`` 现场构造），实时段 = 每日链
实时打分（defv 榜）——**信号口径已对齐**（2026-10-17 起），882→dingban 的口径断点
不再存在于新序列。剩余差异仅是「回测面板 vs 实时 ``load_tail`` 特征路径」，IC 水平
仍可能有系统差，``source`` 列已把两段分开，跨段汇总（如 ``summarize`` 全期均值）
解读时须注明。换机或面板变更后须先重跑 ``build_monitor_seed.py`` 再跑本模块；
复现旧断点序列（882 ortho 历史段）：``--hist-dir reports/alla_rolling_ortho
--hist-pred ""``。
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

log = logging.getLogger("monitoring.production_ic")

#: 历史种子文件名的**回退**（``pred_path`` 为空时使用）：882 ortho 回测 OOS
#: 预测面板（h1+h5 秩平均、horizon=1）。默认种子 = 现场构造的生产口径复合信号
#: （``pred_path``），见 :func:`run_production_ic`。
PRED_STEM = "ens_h1h5__h1"
#: 组合名义分位（与出榜链 frac 一致：Top 10%）
TOP_FRAC = 0.10
#: 监控同时输出的 forward horizon（交易日）。只保留与调仓频率有对应关系的档位：
#: h=1 是日频衰减探针；h=10 是「两周持有期」口径（rev6 起 breadth 周频 W，10D 仍用于
#: 看两周尺度的信号衰减）；h=20 对齐月频（``yqcore-focus-k15/k8`` M）。
#: h=5 无对应策略，不产出、不展示。
HORIZONS = (1, 10, 20)
#: 主展示口径（10 个交易日 = 两周持有期）
PRIMARY_H = 10
#: 风格协变量键（与 ``_base/cov_*.parquet`` 对齐）
STYLE_KEYS = ("size", "mom", "vol", "turn")
INDUSTRY_KEY = "industry"
#: 参与 IC 计算的最少股票数——单一真源在 stats.ic（保留本名兼容旧调用）
from stats.ic import MIN_IC_SAMPLES as MIN_SAMPLES  # noqa: E402


# ---------------------------------------------------------------------------
# 基础工具
# ---------------------------------------------------------------------------
def daily_rank_ic(score: pd.DataFrame, ret: pd.DataFrame) -> pd.Series:
    """逐日截面 Spearman IC（转调 :func:`stats.ic.calc_ic_series`，唯一实现）。

    仅在两边都有值的 (date, code) 上计算；当天有效样本 < ``MIN_SAMPLES`` 记 NaN。
    2026-10-19 审计：此前本模块自实现一份 Spearman（与 stats.ic 语义等价但
    min_samples=30 vs 5），现统一走 stats 层，只保留监控侧门槛参数。
    """
    from stats.ic import calc_ic_series

    return calc_ic_series(score, ret, min_samples=MIN_SAMPLES)


def _zscore_cs(df: pd.DataFrame) -> pd.DataFrame:
    """横截面 rank 后标准化（对极值稳健；与 09-18 复盘脚本同口径）。"""
    r = df.rank(axis=1, pct=True)
    mu = r.mean(axis=1)
    sd = r.std(axis=1, ddof=0).replace(0, np.nan)
    return r.sub(mu, axis=0).div(sd, axis=0)


def _monotonicity(score: pd.DataFrame, ret: pd.DataFrame,
                  n_quantiles: int = 10) -> pd.Series:
    """分位单调性：各分位次日均收益 与 分位序号 的横截面逐日 Spearman。"""
    out: dict[pd.Timestamp, float] = {}
    for d in score.index:
        s = score.loc[d]
        r = ret.loc[d] if d in ret.index else None
        if r is None:
            continue
        sub = pd.concat([s.rename("s"), r.rename("r")], axis=1).dropna()
        if len(sub) < MIN_SAMPLES * 2:
            continue
        try:
            q = pd.qcut(sub["s"].rank(method="first"), n_quantiles,
                        labels=False, duplicates="drop")
        except ValueError:
            continue
        means = sub.groupby(q)["r"].mean()
        if len(means) < 3:
            continue
        out[d] = float(pd.Series(means.index).corr(
            pd.Series(means.values), method="spearman"))
    return pd.Series(out, dtype=float).sort_index()


def _neutralize_style(score: pd.DataFrame, cov: dict[str, pd.DataFrame],
                      keys: tuple[str, ...]) -> pd.DataFrame:
    """按给定风格键对 score 做逐日截面中性化（取残差）。

    复用 :func:`factor.preprocessing.neutralize`（与历史网格同一实现），
    ``size`` 走 ``market_cap_panel``（内部取 log），``industry`` 走哑变量，
    其余连续协变量走 ``extra_covariates``。
    """
    from factor.preprocessing import neutralize

    if not keys:
        return score
    extra = {k: cov[k] for k in keys
             if k in cov and k not in ("size", INDUSTRY_KEY)}
    return neutralize(
        score,
        market_cap_panel=cov.get("size") if "size" in keys else None,
        industry_panel=cov.get(INDUSTRY_KEY) if INDUSTRY_KEY in keys else None,
        extra_covariates=extra or None,
    )


def _combine(*panels: pd.DataFrame | None) -> pd.DataFrame:
    """纵向拼接若干面板，后出现者覆盖先出现者，但 **NaN 不覆盖有效值**。

    实盘段面板从 ``live_begin`` 起算，``mom``/``vol``/``turn`` 的 20 日滚动窗口
    在头 20 行必然是 NaN。若让这些 NaN 直接覆盖历史段的同名日期，风格暴露曲线
    会断开一段（实测 2026-06-01~06-29），中性化也会因缺协变量而失真。
    """
    keep = [p for p in panels if p is not None and not p.empty]
    if not keep:
        return pd.DataFrame()
    keys = sorted({k for p in keep for k in p.columns})
    out = keep[-1].reindex(columns=keys)
    for prev in reversed(keep[:-1]):
        out = out.combine_first(prev.reindex(columns=keys))
    return out.sort_index()


# ---------------------------------------------------------------------------
# 数据装配
# ---------------------------------------------------------------------------
def load_live_base(cache_root: str | Path, begin: str = "20260601") -> dict:
    """从本地缓存重建 ``begin`` 起的复权价与风格协变量面板（对齐 base_prep）。

    与 ``scripts/pipelines/base_prep.build_base_panels`` 同公式、同数据源，
    因此与 ``_base/cov_*.parquet`` 在重叠区间应当逐值一致（调用方做校验）。
    """
    from data.cache import DataCache
    from data.industry import IndustryClassification
    from data.offline import OfflineQuietDataSource
    from factor.preprocessing import build_style_covariates

    root = Path(cache_root)
    daily = pd.read_parquet(root / "daily_all_a.parquet")
    daily.index = daily.index.set_levels(daily.index.levels[0].normalize(), level=0)
    daily = daily[daily.index.get_level_values(0) >= pd.Timestamp(begin)]
    d = daily.reset_index()
    d["date"] = d["date"].dt.normalize()

    def _panel(col: str) -> pd.DataFrame:
        return d.pivot(index="date", columns="code", values=col).sort_index()

    o, hi, lo, c = _panel("open"), _panel("high"), _panel("low"), _panel("close")
    v, amt = _panel("volume"), _panel("amount")
    raw_close = c.copy()

    bf = pd.read_parquet(root / "backward_factor.parquet")
    bf = bf[[x for x in c.columns if x in bf.columns]]
    f = bf.reindex(index=c.index, columns=c.columns).ffill()
    for pnl in (o, hi, lo, c):
        pnl[:] = pnl.values * f.values
    vwap = ((amt / v.replace(0, np.nan)) * f).astype(np.float32)
    vwap = vwap.replace([np.inf, -np.inf], np.nan)

    eq = pd.read_parquet(root / "equity_structure.parquet")
    shares = _shares_panel(eq, c.index, c.columns)
    mktcap = (shares * raw_close).astype(np.float32)

    cache = DataCache(OfflineQuietDataSource())
    industry = IndustryClassification(cache, level=1).get_industry_panel(
        list(c.columns), c.index)

    cov = build_style_covariates(
        {"close": c, "volume": v, "tot_share": shares},
        market_cap_panel=mktcap, industry_panel=industry)
    px = {"open": o, "high": hi, "low": lo, "close": c, "volume": v,
          "amount": amt, "vwap": vwap, "close_raw": raw_close}
    return {"close_adj": c, "cov": cov, "px": px, "bwd": f}


def _shares_panel(eq: pd.DataFrame, index: pd.Index,
                  columns: pd.Index) -> pd.DataFrame:
    """日频总股本面板（万股 → 股），转调 ``data.market_cap.build_shares_panel``。

    同公式即 ``_base/cov_size`` 的来源，重叠区间校验 max|Δ|=0 已证等价。
    """
    from data.market_cap import build_shares_panel

    return build_shares_panel(eq, index, columns, share_field="tot_share")


def load_hist_base(hist_dir: str | Path,
                   pred_stem: str = PRED_STEM,
                   pred_path: str | Path | None = None) -> dict:
    """读回测 OOS 预测面板与 ``_base`` 复权价 / 风格协变量。

    ``pred_path``（显式面板文件）优先于 ``hist_dir/pred/{pred_stem}.parquet``
    ——生产口径的监控种子是**现场构造**的复合信号
    （快信号加权重构 ⊕ 慢信号，``scripts/reporting/build_monitor_seed.py``
    产出），不是任何 rolling_grid 产出的落盘文件（caliber 教训：
    ``ens_h1020__h1.parquet`` 是永远不会生成的文件名）。
    """
    d = Path(hist_dir)
    pred_p = Path(pred_path) if pred_path else d / "pred" / f"{pred_stem}.parquet"
    close_p = d / "_base" / "close_adj.parquet"
    if not pred_p.exists() or not close_p.exists():
        raise FileNotFoundError(
            f"回测基线缺失：{pred_p} 或 {close_p}（先跑 scripts.pipelines.base_prep"
            f" 并确认历史打分面板路径 --hist-pred）")
    pred = pd.read_parquet(pred_p)
    close = pd.read_parquet(close_p)
    cov: dict[str, pd.DataFrame] = {}
    for k in (*STYLE_KEYS, INDUSTRY_KEY):
        p = d / "_base" / f"cov_{k}.parquet"
        if p.exists():
            cov[k] = pd.read_parquet(p)
    return {"pred": pred, "close_adj": close, "cov": cov}


def collect_daily_scores(rank_dir: str | Path,
                         exclude_suffixes: tuple[str, ...] = ("_prestatusfix",),
                         ) -> dict[str, pd.DataFrame]:
    """收集每日出榜产物里的打分截面：``{YYYYMMDD: score Series}``。"""
    d = Path(rank_dir)
    out: dict[str, pd.DataFrame] = {}
    for p in sorted(d.glob("ranking_*.csv")):
        ds = p.stem.replace("ranking_", "")
        if not ds.isdigit():
            continue
        if any(ds.endswith(sfx) for sfx in exclude_suffixes):
            continue
        try:
            df = pd.read_csv(p, index_col=0)
        except Exception as e:  # noqa: BLE001
            log.warning("榜单读取失败，跳过 %s: %s", p.name, str(e)[:80])
            continue
        if "score" not in df.columns:
            log.warning("榜单无 score 列，跳过 %s", p.name)
            continue
        ts = pd.to_datetime(ds, format="%Y%m%d")
        out[ds] = df["score"].rename(ts).to_frame().T
    return out


def collect_daily_holdings(
    rank_dir: str | Path,
    exclude_suffixes: tuple[str, ...] = (),
) -> pd.DataFrame:
    """收集每日出榜的**实际持仓**（``ranking_*.csv`` 的 ``buffer_hold`` 列）。

    2026-10-19 审计：监控原先把「全池 Top10%」当生产组合，而实际持仓是
    buffer(entry/exit) 缓冲带（2026-10-16: 520 vs 769）。有该列时优先用它算
    top_excess / z_*；无列（旧产物）回退到 Top10%。
    """
    d = Path(rank_dir)
    rows: dict[pd.Timestamp, pd.Series] = {}
    for p in sorted(d.glob("ranking_*.csv")):
        ds = p.stem.replace("ranking_", "")
        if not ds.isdigit() or any(ds.endswith(sfx) for sfx in exclude_suffixes):
            continue
        try:
            df = pd.read_csv(p, index_col=0)
        except Exception:  # noqa: BLE001
            continue
        if "buffer_hold" not in df.columns:
            continue
        ts = pd.to_datetime(ds, format="%Y%m%d")
        rows[ts] = df["buffer_hold"].fillna(False).astype(bool)
    return pd.DataFrame(rows).T if rows else pd.DataFrame()


# ---------------------------------------------------------------------------
# 主流程
# ---------------------------------------------------------------------------
def run_production_ic(
    rank_dir: str | Path | None = None,
    hist_dir: str | Path = "reports/alla_rolling",
    cache_root: str | Path | None = None,
    out_path: str | Path | None = None,
    live_begin: str = "20260601",
    check_overlap: bool = True,
    pred_stem: str = PRED_STEM,
    pred_path: str | Path | None = "reports/alla_rolling_p2_online/pred/p2_defv__h1.parquet",
    hist_end: str | pd.Timestamp | None = None,
) -> pd.DataFrame:
    """跑一轮生产口径 IC/暴露监控，返回并落盘逐日指标表。

    Args:
        rank_dir: 每日出榜产物目录（``ranking_<ds>.csv``）。默认
            ``reports/alla_daily_defv``（定版 dingban；v1w2-cheap 切换 2026-10-17
            搁置——复验环境分歧，见 ``reports/cheap_lever_scan/README.md``）。
        hist_dir: 回测基线目录（``_base/`` 复权价 + 风格协变量）。读 fundind 运行目录；
            ``source`` 列分界 = 历史种子面板末日（默认即 ``pred_path`` 面板末日）。
        cache_root: 行情缓存根（默认 ``Config.cache()["root"]``）。
        out_path: 输出 CSV（默认 ``reports/monitoring/production_ic_daily.csv``）。
        live_begin: 实时区间的面板起点（需留出风格协变量滚动窗口的预热期）。
        check_overlap: 重叠区间校验实时重建的协变量与 ``_base`` 是否一致。
        pred_stem: 历史段打分面板文件名后缀（``pred_path`` 缺省时使用）。
        pred_path: 历史段打分面板**显式路径**。默认 = dingban 复合信号种子
            （``build_monitor_seed.py --h1-weight 0.25`` 现场构造，h1020⊕s0.5）
            ⇒ 换种子后整条历史 IC 序列按生产口径重算，与实时段（defv 榜）
            同口径，**2026-10-10 的 882→dingban 断点不再存在于新序列**
            （旧断点序列以 ``--hist-dir reports/alla_rolling_ortho --pred-path ""
            `` 指回 882 面板可复现）。
    """
    from config import Config

    cache_root = Path(cache_root or str(Config.cache()["root"]))
    hist = load_hist_base(hist_dir, pred_stem=pred_stem, pred_path=pred_path)
    live = load_live_base(cache_root, begin=live_begin)

    # 行情面板：历史段 + 实时段（实时覆盖重叠）
    close = _combine(hist["close_adj"], live["close_adj"])
    cov: dict[str, pd.DataFrame] = {}
    for k in set(hist["cov"]) | set(live["cov"]):
        cov[k] = _combine(hist["cov"].get(k), live["cov"].get(k))

    if check_overlap:
        report_overlap(hist["cov"], live["cov"], close.index)

    # 打分面板：单一真源面板（默认 p2_defv__h1.parquet，由 signal_daily 每日续写）；
    # 若显式传入 rank_dir，兼容叠加历史日榜 CSV。
    score = hist["pred"].copy()
    has_rank_dir = bool(rank_dir) and Path(rank_dir).exists()
    if has_rank_dir:
        daily = collect_daily_scores(rank_dir)
        if daily:
            score = _combine(score, *daily.values())
    score = score.reindex(columns=close.columns)
    log.info("打分面板 %d 日 × %d 股（%s ~ %s）", len(score), score.shape[1],
             score.index[0].date(), score.index[-1].date())

    # source 分界：有显式 hist_end 时按其划分；走单面板模式（无 rank_dir）时默认按
    # 定版回测末日 2026-11-30 划分回测段与实盘段；走 rank_dir 兼容模式时按 hist 面板末日划分。
    if hist_end is not None:
        cutoff = pd.Timestamp(hist_end)
    elif has_rank_dir:
        cutoff = hist["pred"].index.max()
    else:
        cutoff = pd.Timestamp("2026-11-30")
    holdings = collect_daily_holdings(rank_dir) if has_rank_dir else pd.DataFrame()
    if len(holdings):
        log.info("实际持仓面板 %d 日（buffer_hold；优先于 Top10%% 纸面组合）",
                 len(holdings))
    return compute_metrics(score, close, cov, out_path=out_path, hist_end=cutoff,
                           holdings=holdings if len(holdings) else None)


def report_overlap(hist_cov: dict[str, pd.DataFrame],
                   live_cov: dict[str, pd.DataFrame],
                   close_index: pd.Index) -> None:
    """校验实时重建的协变量在重叠区间是否复现 ``_base``（口径一致性证据）。"""
    for k, h in hist_cov.items():
        lv = live_cov.get(k)
        if lv is None or k == INDUSTRY_KEY:
            continue
        common = h.index.intersection(lv.index)
        if not len(common):
            continue
        cols = h.columns.intersection(lv.columns)
        d = (h.loc[common, cols] - lv.loc[common, cols]).abs()
        denom = h.loc[common, cols].abs().median().median()
        rel = float(d.max().max()) / float(denom) if denom == denom and denom else np.nan
        log.info("协变量重叠校验 cov_%s: n=%d 日  max|Δ|=%.3e 相对中位=%.4f",
                 k, len(common), float(d.max().max()), rel)


def compute_metrics(score: pd.DataFrame, close: pd.DataFrame,
                    cov: dict[str, pd.DataFrame],
                    out_path: str | Path | None = None,
                    hist_end: str | pd.Timestamp | None = None,
                    holdings: pd.DataFrame | None = None) -> pd.DataFrame:
    """由打分面板 / 复权价 / 风格协变量算逐日 IC 与暴露，落盘并返回。

    Args:
        hist_end: 历史段（backtest）与实时段（live）的分界日——
            ``predict_date <= hist_end`` 标 ``backtest``，否则 ``live``。
            调用方（:func:`run_production_ic`）传 hist pred 面板末日；
            传 ``None`` 时全部标 ``live``（无历史段概念的场景，如测试）。
        holdings: 可选 date×code bool 面板（生产 buffer 持仓）。给定时
            ``top_excess`` / ``z_*`` 用实际持仓；缺列/缺日的截面回退 Top10%。
    """
    # 停牌/退市边缘可能让 pct_change 产出 ±inf；不清洗会污染组合均值
    # （实测 2026-09-16 截面 top_excess 曾出现 -inf）。
    # 多 horizon 逐档算完即释放，避免同时驻留 4 份 2000×5800 面板。
    keys_all = tuple(k for k in (*STYLE_KEYS, INDUSTRY_KEY) if k in cov)
    resid = _neutralize_style(score, cov, keys_all)
    ic_raw_by_h: dict[int, pd.Series] = {}
    ic_neu_by_h: dict[int, pd.Series] = {}
    fwd: pd.DataFrame | None = None
    for h in HORIZONS:
        f = (close.shift(-h) / close - 1).replace([np.inf, -np.inf], np.nan)
        ic_raw_by_h[h] = daily_rank_ic(score, f)
        ic_neu_by_h[h] = daily_rank_ic(resid, f)
        if h == 1:
            fwd = f
        else:
            del f
    assert fwd is not None
    ic_raw = ic_raw_by_h[1]
    ic_neu = ic_neu_by_h[1]
    ic_ind = daily_rank_ic(_neutralize_style(score, cov, (INDUSTRY_KEY,)), fwd)
    mono = _monotonicity(score, fwd)

    # 信号-市值漂移（方案 D①）：逐日 Spearman(score, raw 市值)。
    # daily_rank_ic 对两个已 rank 面板即逐日截面 Spearman（秩变换后 Pearson）。
    if "size" in cov:
        drift = daily_rank_ic(score, cov["size"])
    else:
        drift = pd.Series(dtype=float)
        log.warning("缺 cov['size']，signal_mktcap_spearman 列将全 NaN")

    # 组合口径：Top 10% 等权（与出榜链 frac 一致），事后 + 事前指标
    zs = {k: _zscore_cs(cov[k]) for k in STYLE_KEYS if k in cov}
    rows = []
    for d in score.index:
        s = score.loc[d].dropna()
        if len(s) < MIN_SAMPLES:
            continue
        k = max(int(len(s) * TOP_FRAC), 1)
        top = s.nlargest(k).index
        hold_src = "top10"
        if holdings is not None and d in holdings.index:
            hrow = holdings.loc[d].dropna()
            hcodes = hrow[hrow.astype(bool)].index
            if len(hcodes):
                top = hcodes
                hold_src = "buffer"
        r = fwd.loc[d].dropna() if d in fwd.index else pd.Series(dtype=float)
        _r = r.reindex(s.index).dropna()
        row: dict[str, Any] = {
            "predict_date": d,
            "next_date": next_trading_day(d, close.index),
            "n_scored": int(len(s)),
            "n_eval": int(len(_r)),
            "n_hold": int(len(top)),
            "holdings_source": hold_src,
            "ic_raw": ic_raw.get(d, np.nan),
            "ic_neutral": ic_neu.get(d, np.nan),
            "ic_ind_neutral": ic_ind.get(d, np.nan),
            "monotonicity": mono.get(d, np.nan),
            "signal_mktcap_spearman": drift.get(d, np.nan),
            "top_ret": float(_r.reindex(top).mean()) if len(_r) else np.nan,
            "univ_ret": float(_r.mean()) if len(_r) else np.nan,
        }
        for h in HORIZONS:
            if h == 1:
                continue
            row[f"ic_raw_h{h}"] = ic_raw_by_h[h].get(d, np.nan)
            row[f"ic_neutral_h{h}"] = ic_neu_by_h[h].get(d, np.nan)
        row["top_excess"] = (
            row["top_ret"] - row["univ_ret"] if row["top_ret"] == row["top_ret"] else np.nan)
        if row["ic_raw"] == row["ic_raw"] and abs(row["ic_raw"]) > 1e-9 \
                and row["ic_neutral"] == row["ic_neutral"]:
            row["style_exposure_ratio"] = 1.0 - row["ic_neutral"] / row["ic_raw"]
        else:
            row["style_exposure_ratio"] = np.nan
        for kk, zd in zs.items():
            row[f"z_{kk}"] = float(zd.loc[d].reindex(top).mean()) if d in zd.index else np.nan
        rows.append(row)

    out = pd.DataFrame(rows)
    if out.empty:
        log.warning("无可用截面，未产出")
        return out
    out = out.sort_values("predict_date").reset_index(drop=True)
    # source 动态划分（联动件④）：分界 = hist pred 面板末日，不再硬编码日期。
    # 硬编码 "2026-09-12" 是 legacy 榜切换残留，与 defv 首榜（2026-10-08）不符。
    if hist_end is not None:
        he = pd.Timestamp(hist_end)
        out["source"] = np.where(out["predict_date"] <= he, "backtest", "live")
    else:
        out["source"] = "live"
    if out_path:
        p = Path(out_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        out.to_csv(p, index=False, encoding="utf-8-sig")
        log.info("已落盘 %s（%d 日）", p, len(out))
    return out


def next_trading_day(d: pd.Timestamp, calendar: pd.Index) -> pd.Timestamp | None:
    """面板日历里 ``d`` 的下一交易日（无则 None）。"""
    later = calendar[calendar > d]
    return later[0] if len(later) else None


def summarize(df: pd.DataFrame, window: int = 60) -> dict:
    """把逐日 IC 折成「近期 vs 全期」摘要（复用 stats.monitor 口径）。"""
    from stats.monitor import monitor_ic_series

    if df.empty:
        return {}
    out: dict[str, Any] = {"n_days": int(df["ic_raw"].notna().sum())}
    for col in ("ic_raw", "ic_neutral"):
        s = df.set_index("predict_date")[col].dropna()
        base = monitor_ic_series(s, window=window)
        out[f"{col}_full"] = base["ic_mean_full"]
        out[f"{col}_recent"] = base["ic_mean_recent"]
        out[f"{col}_t_nw"] = base["ic_t_nw_recent"]
    # 多 horizon：h=1 沿用上面无后缀的键名，其余加 _h{h} 后缀。
    # 主展示口径（PRIMARY_H）与月频口径（20）都要有，前端才不用二选一。
    for h in HORIZONS:
        if h == 1:
            continue
        for stem in ("ic_raw", "ic_neutral"):
            col = f"{stem}_h{h}"
            if col not in df.columns:
                continue
            s = df.set_index("predict_date")[col].dropna()
            if not len(s):
                continue
            b = monitor_ic_series(s, window=window)
            out[f"{stem}_h{h}_full"] = b["ic_mean_full"]
            out[f"{stem}_h{h}_recent"] = b["ic_mean_recent"]
    ex = df["top_excess"].dropna()
    if len(ex):
        out["top_excess_recent"] = float(ex.tail(window).mean())
        out["top_excess_full"] = float(ex.mean())
    # 信号-市值漂移摘要：全期 vs 近窗均值 + 逐年序列（红牌判据 = 逐年恶化趋势）
    if "signal_mktcap_spearman" in df.columns:
        dr = df.set_index("predict_date")["signal_mktcap_spearman"].dropna()
        if len(dr):
            out["mktcap_drift_full"] = float(dr.mean())
            out["mktcap_drift_recent"] = float(dr.tail(window).mean())
            out["mktcap_drift_yearly"] = {
                int(y): round(float(v), 4)
                for y, v in dr.groupby(dr.index.year).mean().items()}
    return out


def _safe_num(v: Any, digits: int = 4) -> float | None:
    if v is None:
        return None
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return None if (np.isnan(f) or np.isinf(f)) else round(f, digits)


def evaluate_production_alerts(df: pd.DataFrame, window: int = 60) -> list[dict[str, str]]:
    """对生产实盘 IC / 风格漂移生成红黄告警（供前端 Ops 页直接展示）。"""
    if df.empty:
        return [{"rule": "no_data", "level": "warning", "message": "暂无生产 IC 监控记录"}]
    s = summarize(df, window=window)
    alerts: list[dict[str, str]] = []

    ic_full = s.get("ic_raw_full")
    ic_rec = s.get("ic_raw_recent")
    neu_full = s.get("ic_neutral_full")
    neu_rec = s.get("ic_neutral_recent")

    if ic_full is not None and ic_rec is not None and not np.isnan(ic_full) and not np.isnan(ic_rec):
        if ic_full > 0.005 and ic_rec < 0:
            if neu_rec is not None and not np.isnan(neu_rec) and neu_rec > 0.005:
                alerts.append({
                    "rule": "style_rotation",
                    "level": "warning",
                    "message": (
                        f"近{window}日 raw IC 转负 ({ic_rec:+.4f})，但五风格中性化 IC 仍为正 "
                        f"({neu_rec:+.4f}) ⇒ 偏向风格逆风，非纯 alpha 失效"
                    ),
                })
            else:
                alerts.append({
                    "rule": "ic_decay",
                    "level": "critical",
                    "message": f"近{window}日生产 raw IC 转负 ({ic_rec:+.4f} vs 全期 {ic_full:+.4f})，信号显著退化",
                })
        elif ic_full > 0.005 and ic_rec < 0.5 * ic_full:
            alerts.append({
                "rule": "ic_decay",
                "level": "warning",
                "message": (
                    f"近{window}日生产 raw IC 保留率 {ic_rec / ic_full:.0%}"
                    f" ({ic_rec:+.4f} / {ic_full:+.4f})，低于 50% 预警线"
                ),
            })

    if neu_full is not None and neu_rec is not None and not np.isnan(neu_full) and not np.isnan(neu_rec):
        if neu_full > 0.005 and neu_rec < 0:
            alerts.append({
                "rule": "neutral_ic_decay",
                "level": "critical",
                "message": f"近{window}日中性化 IC 转负 ({neu_rec:+.4f} vs 全期 {neu_full:+.4f})，纯 alpha 衰减",
            })

    dr_full = s.get("mktcap_drift_full")
    dr_rec = s.get("mktcap_drift_recent")
    if dr_full is not None and dr_rec is not None and not np.isnan(dr_full) and not np.isnan(dr_rec):
        if dr_rec < -0.25 or (dr_rec - dr_full) < -0.15:
            alerts.append({
                "rule": "mktcap_drift",
                "level": "warning",
                "message": (
                    f"近{window}日信号-市值 Spearman={dr_rec:+.3f}（全期 {dr_full:+.3f}），"
                    "小微盘暴露显著加深"
                ),
            })

    ex_rec = s.get("top_excess_recent")
    if ex_rec is not None and not np.isnan(ex_rec) and ex_rec < 0:
        alerts.append({
            "rule": "top_excess_negative",
            "level": "warning",
            "message": f"近{window}日日均组合超额为负 ({ex_rec * 100:+.2f}%/日)",
        })
    return alerts


def build_production_ic_payload(
    df: pd.DataFrame,
    window: int = 60,
    curve_days: int = 360,
    recent_rows: int = 20,
) -> dict[str, Any]:
    """把 ``production_ic_daily.csv`` 打包为前端可直接绘图的紧凑 JSON 载荷。"""
    if df.empty:
        return {"available": False, "status": "warning", "alerts": evaluate_production_alerts(df, window)}

    d = df.copy()
    d["predict_date"] = pd.to_datetime(d["predict_date"])
    d = d.sort_values("predict_date").reset_index(drop=True)
    s = summarize(d, window=window)
    alerts = evaluate_production_alerts(d, window=window)
    status = (
        "critical" if any(a["level"] == "critical" for a in alerts)
        else ("warning" if alerts else "normal")
    )

    # 滚动 20d / 60d 曲线（仅保留近 curve_days 个交易日，轻量渲染）
    d["ic_raw_ma20"] = d["ic_raw"].rolling(20, min_periods=5).mean()
    d["ic_raw_ma60"] = d["ic_raw"].rolling(60, min_periods=15).mean()
    d["ic_neu_ma20"] = d["ic_neutral"].rolling(20, min_periods=5).mean()
    d["ic_neu_ma60"] = d["ic_neutral"].rolling(60, min_periods=15).mean()
    d["drift_ma20"] = d["signal_mktcap_spearman"].rolling(20, min_periods=5).mean()
    for k in STYLE_KEYS:
        col = f"z_{k}"
        if col in d.columns:
            d[f"{col}_ma20"] = d[col].rolling(20, min_periods=5).mean()

    tail_curve = d.tail(curve_days)
    dates = [ts.strftime("%Y-%m-%d") for ts in tail_curve["predict_date"]]
    series: dict[str, Any] = {
        "dates": dates,
        "ic_raw_ma20": [_safe_num(v) for v in tail_curve["ic_raw_ma20"]],
        "ic_raw_ma60": [_safe_num(v) for v in tail_curve["ic_raw_ma60"]],
        "ic_neu_ma20": [_safe_num(v) for v in tail_curve["ic_neu_ma20"]],
        "ic_neu_ma60": [_safe_num(v) for v in tail_curve["ic_neu_ma60"]],
        "mktcap_drift_ma20": [_safe_num(v) for v in tail_curve["drift_ma20"]],
    }
    for k in STYLE_KEYS:
        c = f"z_{k}_ma20"
        if c in tail_curve.columns:
            series[f"z_{k}"] = [_safe_num(v, 3) for v in tail_curve[c]]

    # 多 horizon 滚动均值：20 日看拐点、60 日看趋势，两条都画。
    # 先在「有效值序列」上滚动再回贴：h=10/20 末端有 10/20 个 NaN，直接在
    # 全序列上 rolling 会让窗口只剩 5~10 个点也算出均值，画出一段假的右延尾。
    for h in HORIZONS:
        col = "ic_raw" if h == 1 else f"ic_raw_h{h}"
        if col not in d.columns:
            continue
        valid = d[col].dropna()
        d[f"ic_h{h}_ma20"] = valid.rolling(20, min_periods=5).mean().reindex(d.index)
        d[f"ic_h{h}_ma60"] = valid.rolling(60, min_periods=15).mean().reindex(d.index)
        tail = d.tail(curve_days)
        series[f"ic_h{h}_ma20"] = [_safe_num(v) for v in tail[f"ic_h{h}_ma20"]]
        series[f"ic_h{h}_ma60"] = [_safe_num(v) for v in tail[f"ic_h{h}_ma60"]]
        # h=10/20 的 forward 需要未来 10/20 个交易日 ⇒ 曲线天然右端滞后，
        # 前端必须标出各自的有效末日，否则会被误读成「数据断了」。
        valid = d.loc[d[col].notna(), "predict_date"]
        series[f"ic_h{h}_last_date"] = (
            valid.iloc[-1].strftime("%Y-%m-%d") if len(valid) else None)
    series["horizons"] = list(HORIZONS)

    # 最近 N 个截面明细（倒序）
    recent = []
    for _, r in d.tail(recent_rows).iloc[::-1].iterrows():
        recent.append({
            "date": r["predict_date"].strftime("%Y-%m-%d"),
            "source": str(r.get("source", "")),
            "n_hold": int(r["n_hold"]) if pd.notna(r.get("n_hold")) else None,
            "ic_raw": _safe_num(r.get("ic_raw")),
            "ic_neutral": _safe_num(r.get("ic_neutral")),
            "ic_raw_h10": _safe_num(r.get("ic_raw_h10")),
            "ic_raw_h20": _safe_num(r.get("ic_raw_h20")),
            "mktcap_spearman": _safe_num(r.get("signal_mktcap_spearman"), 3),
            "top_excess": _safe_num(r.get("top_excess")),
            "z_size": _safe_num(r.get("z_size"), 3),
            "z_mom": _safe_num(r.get("z_mom"), 3),
            "z_vol": _safe_num(r.get("z_vol"), 3),
            "z_turn": _safe_num(r.get("z_turn"), 3),
        })

    last = d.iloc[-1]
    n_live = int((d["source"] == "live").sum()) if "source" in d.columns else len(d)
    kpis: dict[str, Any] = {
        "ic_raw_full": _safe_num(s.get("ic_raw_full")),
        "ic_raw_recent": _safe_num(s.get("ic_raw_recent")),
        "ic_raw_t_nw": _safe_num(s.get("ic_raw_t_nw"), 2),
        "ic_neutral_full": _safe_num(s.get("ic_neutral_full")),
        "ic_neutral_recent": _safe_num(s.get("ic_neutral_recent")),
        "top_excess_full": _safe_num(s.get("top_excess_full")),
        "top_excess_recent": _safe_num(s.get("top_excess_recent")),
        "mktcap_drift_full": _safe_num(s.get("mktcap_drift_full"), 3),
        "mktcap_drift_recent": _safe_num(s.get("mktcap_drift_recent"), 3),
        "primary_h": PRIMARY_H,
    }
    for h in HORIZONS:
        if h == 1:
            continue
        for stem in ("ic_raw", "ic_neutral"):
            for part in ("full", "recent"):
                kpis[f"{stem}_h{h}_{part}"] = _safe_num(s.get(f"{stem}_h{h}_{part}"))
    return {
        "available": True,
        "status": status,
        "window": window,
        "latest_date": last["predict_date"].strftime("%Y-%m-%d"),
        "latest_source": str(last.get("source", "")),
        "n_days_total": int(len(d)),
        "n_days_eval": int(s.get("n_days", 0)),
        "n_days_live": n_live,
        "kpis": kpis,
        "mktcap_drift_yearly": s.get("mktcap_drift_yearly", {}),
        "alerts": alerts,
        "series": series,
        "recent": recent,
    }
