"""因子库查询、显著性筛选、区间评估、对比与多样性选样（自 research/factor_library.py 拆分）。"""
from __future__ import annotations

import logging
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from backtest.engine import BacktestResult
from backtest.metrics import PERIODS_PER_YEAR, calc_all_metrics
from research.factor_analysis import calc_ic_series, calc_ir
from research.factor_lib.schema import CANONICAL_CONFIGS, IC_HORIZONS, coerce_date, family_key
from research.factor_lib.stats import window_stats

log = logging.getLogger("factor_library")


class FactorAnalyticsMixin:
    """FactorLibrary 的查询、分析、监控与选样能力。"""

    def ic_matrix(self, horizon: int, *, names=None) -> pd.DataFrame | None:
        """读库内预计算的**逐日截面 Rank IC** 面板（date × factor），不重算。

        这是"库里本来就有"的那份东西：builder 入库时顺手融合好的
        ``ic_h{1,5,10,20}.parquet``。全库四个 horizon 读盘合计约 0.34 s，
        而按同口径从 ``panels_neu`` 重算是分钟级。

        Parameters
        ----------
        horizon : IC 的前瞻期数（交易日）。取 :data:`IC_HORIZONS` 里的值，
            非库内预计算的期限会抛 ``KeyError``（不静默返回空表）。
        names : 只取指定因子列；缺列的因子**补 NaN 列**（不丢列、不报错），
            便于直接与 registry 名单对齐。

        Returns
        -------
        面板；该 horizon 文件不存在时返回 ``None``。

        Notes
        -----
        引用数字时必须写明口径：库版 = ``IC_CODE_STRIDE=3`` 抽稀 + 库内 close_adj；
        与 :meth:`evaluate` 现算的 IC 有 ~3.5% 复权价差，两者不可互换。
        """
        if int(horizon) not in IC_HORIZONS:
            raise KeyError(
                f"ic_h{horizon}.parquet 不是库内预计算的期限，可用 {IC_HORIZONS}；"
                "其他期限请用 factor_analysis / stats.ic 现算")
        p = self.root / f"ic_h{int(horizon)}.parquet"
        if not p.exists():
            log.warning("缺 %s（该数据集未建多周期 IC）", p)
            return None
        df = pd.read_parquet(p)
        if names is not None:
            missing = [n for n in names if n not in df.columns]
            if missing:
                df = df.reindex(columns=[*df.columns, *missing])
            df = df[list(dict.fromkeys(names))]
        return df

    def ic_summary(self, horizons: tuple[int, ...] | None = None, *,
                   window: tuple[str, str] | None = None) -> pd.DataFrame:
        """逐因子 × horizon 的 IC 均值 / IR / 正占比 / 有效天数（秒级）。

        「周频 IC 是什么水平」这类问题**一行答完**，不必逐因子重算：

        >>> lib = FactorLibrary(dataset="all_a_2018_2026")
        >>> lib.ic_summary().sort_values("ic_h5", ascending=False).head()

        Parameters
        ----------
        horizons : 默认全取 :data:`IC_HORIZONS`。
        window : ``(start, end)`` 日期切片（含端点，字符串或 Timestamp）。
            默认用面板全段——**跨数据态引用时务必显式给窗口**。

        Returns
        -------
        DataFrame，index = 因子名，列：``ic_h{h}`` / ``ir_h{h}``（IC 均值 ÷ IC 标准差）
        / ``pos_h{h}``（IC 为正的交易日占比）/ ``n_h{h}``（有效天数）。
        """
        hs = tuple(horizons or IC_HORIZONS)
        mats = {}
        for h in hs:
            m = self.ic_matrix(h)
            if m is None:
                continue
            if window is not None:
                m = m.loc[window[0]:window[1]]
            mats[h] = m
        if not mats:
            raise RuntimeError(f"{self.root} 下没有任何 ic_h*.parquet，库未建多周期 IC")

        out = {}
        for h, m in mats.items():
            mean, std = m.mean(), m.std()
            out[f"ic_h{h}"] = mean
            out[f"ir_h{h}"] = mean / std.replace(0.0, np.nan)
            out[f"pos_h{h}"] = (m > 0).sum() / m.notna().sum().replace(0, np.nan)
            out[f"n_h{h}"] = m.notna().sum()
        return pd.DataFrame(out)

    def load_library_features(self, kind: str | None = None) -> dict:
        """返回 {name: panel}，作为下一轮挖掘的特征集（迭代用）。

        面板解析走 :meth:`_resolve_panel_path`，``register()`` 与
        ``merge_outputs()`` 两条通道入库的因子都可见。个别因子缺面板文件时
        跳过并记 warning（而非整库抛异常）。
        """
        reg = self.list_all(kind=kind)
        out: dict = {}
        missing: list[str] = []
        for _, r in reg.iterrows():
            p = self._resolve_panel_path(r)
            if p is None:
                missing.append(str(r["name"]))
                continue
            out[str(r["name"])] = pd.read_parquet(p)
        if missing:
            log.warning("load_library_features: %d/%d 个因子无面板文件，已跳过（示例: %s）",
                        len(missing), len(reg), ", ".join(missing[:5]))
        return out

    def significance_table(self, q: float = 0.05, exclude_model: bool = True) -> pd.DataFrame:
        """在**整库这个检验族**上做 BH-FDR 多重检验校正，返回逐因子判定表。

        与 registry 里 ``significant`` 列的分工（**族不同，答案本就不同**）：

        - ``significant`` 列 = **单因子原始** NW 显著性（|t_nw| > 2，双侧 α≈0.05），
          刻意不校正——``register()`` 一次只登记一个因子，调用内不存在"检验族"。
        - 本方法 = 把库里已登记的全部因子当作**一个族**做 BH-FDR，回答的是另一个
          问题："把整库当成一个筛选池时，哪些因子值得信？"

        两者都保留、都显式，不用一个去冒充另一个（真源同为 ``stats.significance``）。

        Args:
            q: 目标 FDR 水平（默认 0.05）。
            exclude_model: 排除 model:* 来源（与 ``load_significant_features`` 一致）。
        Returns:
            DataFrame[name, source, t_stat_nw, p_value_nw, raw_significant,
                      fdr_significant]，按 ``p_value_nw`` 升序；无可用 t 的行不参与族。
        """
        from stats.significance import benjamini_hochberg, t_pvalue

        reg = self.list_all()
        if reg.empty:
            return pd.DataFrame(columns=["name", "source", "t_stat_nw", "p_value_nw",
                                         "raw_significant", "fdr_significant"])

        def _col(name, default):
            return reg[name] if name in reg.columns else pd.Series([default] * len(reg),
                                                                   index=reg.index)

        if exclude_model:
            reg = reg[~_col("source", "").fillna("").str.startswith("model:")]
        d = pd.DataFrame({"name": reg["name"].values,
                          "source": _col("source", "").values})
        d["t_stat_nw"] = pd.to_numeric(_col("t_stat_nw", np.nan), errors="coerce").values
        d["raw_significant"] = _col("significant", False).fillna(False).astype(bool).values
        p = pd.to_numeric(_col("p_value_nw", np.nan), errors="coerce").values.astype(float)

        # 旧行（本列引入前入库）没有 p 值：用 t 与 n_dates-1（IC 观测数的上界代理）
        # 补算，并明确记录近似范围——不静默编数。
        miss = ~np.isfinite(p) & np.isfinite(d["t_stat_nw"].values)
        if miss.any():
            if "n_dates" in reg.columns:
                nd = pd.to_numeric(reg["n_dates"], errors="coerce").fillna(250).values
            else:                                # 极旧库缺列：退回 250（≈一年交易日）
                nd = np.full(len(reg), 250.0)
            p[miss] = np.asarray(t_pvalue(d["t_stat_nw"].values[miss],
                                          df=np.maximum(nd[miss] - 1, 1)), dtype=float)
            log.warning("significance_table: %d 行缺 p_value_nw，已用 t 与 n_dates-1 近似补算"
                        "（重跑 register 可获得精确值）", int(miss.sum()))
        d["p_value_nw"] = p
        d["fdr_significant"] = benjamini_hochberg(p, q) if len(d) else np.array([], bool)
        return d.sort_values("p_value_nw", na_position="last").reset_index(drop=True)

    def load_significant_features(self, exclude_model: bool = True,
                                  correction: str = "raw", q: float = 0.05) -> dict:
        """加载 significant 因子面板（2026-08-31 从 e2e_common 下沉）。

        Args:
            exclude_model: 排除 model:* 来源（模型预测回写因子，面板通常滞后，
                且与预测/回测工作流自身循环引用）。默认 True——这是 e2e
                预测日能到数据末端的关键（model:* 面板截至 2025-12-31）。
            correction: 显著性口径。
                - ``"raw"``（默认，行为与历史一致）：用 registry 的 ``significant``
                  列（单因子原始 NW 显著性，未做多重检验校正）。
                - ``"fdr"``：把**整库**当作一个族做 BH-FDR（见
                  ``significance_table``），只留 q 水平下仍显著的因子。
                切换口径会改变喂给下游的因子池，进而改变回测数字——要做横向
                比较时两端口径须一致，别一半 raw 一半 fdr。
            q: ``correction="fdr"`` 时的目标 FDR 水平。
        """
        reg = self.list_all()

        def _col(name, default):
            return reg[name] if name in reg.columns else pd.Series([default] * len(reg),
                                                                   index=reg.index)

        # 列缺失是合法的历史形态：批量入库（merge_outputs()）的库可能压根没有
        # significant / source 列，退回默认值（不显著 / 无来源），而不是 KeyError。
        sig = _col("significant", False).fillna(False).astype(bool)
        if correction == "fdr":
            tbl = self.significance_table(q=q, exclude_model=exclude_model)
            keep = set(tbl.loc[tbl["fdr_significant"], "name"])
            mask = reg["name"].isin(keep)
            log.info("因子库: %d 个因子, raw significant %d 个, BH-FDR(q=%.2f) %d 个",
                     len(reg), int(sig.sum()), q, len(keep))
        elif correction == "raw":
            mask = sig.copy()
            if exclude_model:
                mask &= ~_col("source", "").fillna("").astype(str).str.startswith("model:")
        else:
            raise ValueError(f"未知 correction: {correction}（可选 'raw' | 'fdr'）")
        sig_names = set(reg[mask]["name"])
        if correction == "raw":
            log.info("因子库: %d 个因子, significant %d 个（排除 model:* 后 %d）",
                     len(reg), int(sig.sum()), len(sig_names))

        # 只解析显著因子自己的面板——不无条件遍历整库：既不为 900+ 个用不到的
        # 因子付读盘成本，也不会因个别因子面板缺失把整库拖崩。
        # 历史教训（2026-09-12）：原先写 `self.load_library_features()` 后过滤，
        # 等价于遍历全部 938 行，扁平行 panel_path 为 NaN 时整库抛 TypeError。
        feats: dict = {}
        missing: list[str] = []
        for _, r in reg[mask].iterrows():
            p = self._resolve_panel_path(r)
            if p is None:
                missing.append(str(r["name"]))
                continue
            feats[str(r["name"])] = pd.read_parquet(p)
        if missing:
            log.warning("load_significant_features: %d 个显著因子无面板文件，已跳过（示例: %s）",
                        len(missing), ", ".join(missing[:5]))
        if feats:
            sample = next(iter(feats.values()))
            log.info("加载面板 %d 个, 日期范围 %s ~ %s",
                     len(feats), sample.index[0].date(), sample.index[-1].date())
        return feats

    # ---- 时间段回测查看 ----
    def evaluate_period(self, name: str, start=None, end=None, config: str = "ls_M") -> dict:
        """切片查看某因子在 [start, end] 的回测绩效（秒级，不重算）。

        Returns:
            dict: 含 metrics、ic 统计量、子区间 series、可直接喂报告的 BacktestResult。
        """
        eval_df = self._load_eval(name)
        if eval_df is None:
            raise KeyError(f"因子不存在: {name}")
        if config not in [c.key for c in CANONICAL_CONFIGS]:
            raise ValueError(f"未知 config: {config}，可选 {[c.key for c in CANONICAL_CONFIGS]}")
        s, e = coerce_date(start), coerce_date(end)
        sub = eval_df.loc[s:e]

        dret = sub[f"dret_{config}"].dropna()
        ic_sub = sub["ic"].dropna()
        metrics = calc_all_metrics(dret)
        ic_mean = float(ic_sub.mean()) if len(ic_sub) else float("nan")
        ic_std = float(ic_sub.std()) if len(ic_sub) else float("nan")
        ic_win = float((ic_sub > 0).mean()) if len(ic_sub) else float("nan")
        ic_ir = calc_ir(ic_sub) if len(ic_sub) >= 2 else 0.0

        bt = BacktestResult(
            daily_returns=dret,
            weights_history=pd.DataFrame(index=dret.index),
            equity_curve=(1 + dret).cumprod(),
            turnover_series=pd.Series(dtype=float),
            cost_series=pd.Series(dtype=float),
            config={"strategy": config, "period": f"{s} ~ {e}"},
        )
        return {
            "name": name, "config": config,
            "start": str(s) if s is not None else None,
            "end": str(e) if e is not None else None,
            "metrics": metrics,
            "ic_mean": ic_mean, "ic_std": ic_std, "ic_win_rate": ic_win, "ic_ir": ic_ir,
            "n_days": len(dret),
            "ic_series": ic_sub,
            "equity_curve": bt.equity_curve,
            "daily_returns": dret,
            "backtest_result": bt,
        }

    def reconstruct_backtest(self, name: str, config: str = "ls_M") -> BacktestResult:
        """从存储的序列重建完整 BacktestResult（用于报告/绘图）。"""
        eval_df = self._load_eval(name)
        if eval_df is None:
            raise KeyError(f"因子不存在: {name}")
        dret = eval_df[f"dret_{config}"].dropna()
        return BacktestResult(
            daily_returns=dret,
            weights_history=pd.DataFrame(index=dret.index),
            equity_curve=eval_df[f"equity_{config}"].reindex(dret.index),
            turnover_series=pd.Series(dtype=float),
            cost_series=pd.Series(dtype=float),
            config={"strategy": config},
        )

    # ---- 统一对比 ----
    def compare(
        self,
        metric: str = "ir",
        config: str | None = None,
        ascending: bool = False,
        kind: str | None = None,
        topn: int | None = None,
    ) -> pd.DataFrame:
        """所有因子按统一指标排序，方便挑好因子。

        默认按 **IR（ic_ir，业界统一主轴）** 排序；IR 尺度无关、跨因子可比。
        metric 也支持 ic_mean / sharpe / annual_return / max_drawdown / calmar /
        avg_turnover 等（sharpe/return/calmar/sortino 默认取 best_<metric>）。

        Args:
            metric: 排序指标。
            config: 指定配置列（如 "ls_M"）；为 None 对 sharpe 等用 best_<metric>。
            kind: 仅比较某类（raw/composite）。
            topn: 仅返回前 N 行。
        """
        reg = self.list_all(kind=kind).copy()
        if reg.empty:
            return reg
        # IC 类指标无 config 后缀（单一口径，不随回测配置变，2026-08-05 修复：
        # 原实现把 ic_mean 也拼成 ic_mean_ls_M 导致 KeyError）
        _IC_COLS = {"ic_mean", "ic_std", "ic_ir", "t_stat", "t_stat_nw", "p_value_nw",
                    "ic_win_rate", "ic_decay5", "autocorr", "significant",
                    "monotonicity", "pfs"}
        if metric in ("ir", "ic_ir"):
            col = "ic_ir"
        elif metric in _IC_COLS:
            col = metric
            if col not in reg.columns:
                raise ValueError(f"列不存在: {col}")
        elif config is not None:
            col = f"{metric}_{config}"
            if col not in reg.columns:
                raise ValueError(f"列不存在: {col}")
        elif metric in ("sharpe", "annual_return", "calmar", "sortino"):
            col = f"best_{metric}" if f"best_{metric}" in reg.columns else f"{metric}_{CANONICAL_CONFIGS[0].key}"
        else:
            col = f"{metric}_{CANONICAL_CONFIGS[0].key}"
        reg = reg.sort_values(col, ascending=ascending).reset_index(drop=True)
        reg["_sort_col"] = col
        if topn is not None:
            reg = reg.head(topn)
        return reg

    def monitor(self, window: int = 60) -> pd.DataFrame:
        """库内因子生命周期监控：全期 vs 近期 IC 漂移（复用 evals 已存 IC 序列）。

        Returns:
            DataFrame(name/maturity/ic_mean_full/ic_mean_recent/ic_drift/
                      ic_ir_recent/ic_t_nw_recent/status)，warning 排前。
        """
        from stats.monitor import monitor_ic_series
        reg = self._load_registry()
        rows = []
        n_no_eval = 0
        n_bad = 0
        for _, r in reg.iterrows():
            p = self._resolve_eval_path(r)
            if p is None:
                n_no_eval += 1
                continue
            try:
                ic = pd.read_parquet(p)["ic"].dropna()
            except Exception:
                n_bad += 1
                continue
            if len(ic) < 20:
                n_bad += 1
                continue
            m = monitor_ic_series(ic, window=window)
            rows.append({
                "name": r["name"],
                "kind": r.get("kind", ""),
                "maturity": str(r.get("maturity", "")),
                "family": str(r.get("family", "")),
                "ic_mean_full": m["ic_mean_full"],
                "ic_mean_recent": m["ic_mean_recent"],
                "ic_drift": m["ic_drift"],
                "ic_ir_recent": m["ic_ir_recent"],
                "ic_t_nw_recent": m["ic_t_nw_recent"],
                "n_days": m["n_days"],
                "status": m["status"],
            })
        if n_no_eval or n_bad:
            log.warning("monitor: 覆盖 %d/%d 个因子（跳过 %d 个无 eval 数据——未走 register "
                        "入库的批量因子；%d 个 IC 样本不足或不可读）",
                        len(rows), len(reg), n_no_eval, n_bad)
        if not rows:
            return pd.DataFrame()
        return (pd.DataFrame(rows)
                .sort_values(["status", "ic_mean_recent"], ascending=[False, False])
                .reset_index(drop=True))

    # ---- 分市场状态检验（八维检验之一） ----
    def regime_analysis(self, name: str, market_returns: pd.Series | None = None,
                        n_tiles: int = 3) -> dict:
        """按市场状态（牛/熊/震荡，按市场收益分位）分段看因子 IC。

        Args:
            name: 因子名。
            market_returns: 市场日收益 Series（默认从日线缓存读等权市场）。
            n_tiles: 分段数（3=熊/震荡/牛）。
        Returns:
            dict: {段名: {ic_mean, ir, win_rate, n_days, market_ann}}。
        """
        eval_df = self._load_eval(name)
        if eval_df is None:
            raise KeyError(f"因子不存在: {name}")
        ic = eval_df["ic"].dropna()
        if len(ic) < 30:
            raise ValueError(f"IC 样本过少（{len(ic)} < 30），无法分市场状态")
        if market_returns is None:
            market_returns = self._default_market_returns(ic.index)
        if market_returns is None or market_returns.empty:
            raise RuntimeError("无法获取市场收益（需要日线缓存或显式传入 market_returns）")
        mr = market_returns.reindex(ic.index).dropna()
        ic = ic.reindex(mr.index).dropna()
        mr = mr.reindex(ic.index)
        if len(ic) < 30:
            raise ValueError("市场收益与 IC 对齐后样本过少")
        seg = pd.cut(mr.rank(pct=True), bins=n_tiles,
                     labels=["熊/弱市", "震荡市", "牛/强市"] if n_tiles == 3 else None)
        out = {}
        for label in seg.cat.categories:
            mask = (seg == label)
            s = ic[mask]
            m = mr[mask]
            out[str(label)] = {
                "ic_mean": float(s.mean()),
                "ir": float(calc_ir(s)) if len(s) >= 2 else 0.0,
                "win_rate": float((s > 0).mean()),
                "n_days": int(len(s)),
                "market_ann": float((1 + m.mean()) ** PERIODS_PER_YEAR - 1),
            }
        return out

    def _default_market_returns(self, dates: pd.Index) -> pd.Series | None:
        """从日线缓存构造等权市场日收益（次期口径，与 IC 对齐）。"""
        try:
            from data.cache import DataCache
            from data.cache_helpers import returns_from_cache
            from data.offline import OfflineDataSource
            cache = DataCache(OfflineDataSource())
            begin = int(str(dates.min().date()).replace("-", ""))
            end = int(str(dates.max().date()).replace("-", ""))
            returns = returns_from_cache(cache, begin, end)
            return returns.mean(axis=1)
        except Exception:
            return None

    # ---- 集合级多样性筛选（DPP，研报系列之二十四 §3.1） ----
    def select_diverse(self, names: list[str] | None = None, k: int | None = None,
                       method: str = "cross", sigma: float = 0.2,
                       quality_col: str | None = "ic_mean",
                       min_overlap_dates: int = 30,
                       min_overlap_codes: int = 10) -> dict:
        """对库内因子做 DPP 集合级多样性筛选（log-det 最大化，去冗余）。

        对比现有两两去重（check_dup / select_low_corr）：DPP 是集合级全局判据，
        不会因三角相关结构（A~B、B~C 高相关，A~C 独立）连锁误杀；结果与顺序无关。

        Args:
            names: 候选因子名（None=库内全部）；可按 source/family 预过滤后传入。
            k: 目标入选数（None=ceil(0.7 × n_pool)，对齐研报 800/1134≈0.7）。
            method: 相关口径，"cross"（逐日截面相关均值）或 "flat"（flatten）。
            sigma: 相似度核带宽（小→对高相关惩罚强，默认 0.2）。
            quality_col: registry 质量列（默认 ic_mean → 质量=|IC| 归一化）；
                         None=纯多样性（对齐研报 DPP 口径）。
            min_overlap_dates / min_overlap_codes: 面板公共样本下限。

        Returns:
            dict: selected(list[str]) / k / n_pool / 各 summary 指标（含质量保留率）。
        """
        from research.dpp_selection import corr_matrix, dpp_select
        reg = self._load_registry()
        if names is None:
            names = list(reg["name"])
        name_set = set(names)
        panels: dict[str, pd.DataFrame] = {}
        meta: dict[str, dict] = {}
        for _, r in reg[reg["name"].isin(name_set)].iterrows():
            p = self._resolve_panel_path(r)
            if p is None:
                continue
            try:
                df = pd.read_parquet(p)
            except Exception:
                continue
            if df.empty:
                continue
            panels[r["name"]] = df
            meta[r["name"]] = dict(r)
        if not panels:
            raise RuntimeError("无可用因子面板（请先入库）")
        corr = corr_matrix(panels, method=method,
                           min_overlap_dates=min_overlap_dates,
                           min_overlap_codes=min_overlap_codes)
        quality = None
        if quality_col is not None:
            ic = pd.Series({n: meta.get(n, {}).get(quality_col, float("nan"))
                            for n in corr.index}, dtype=float)
            ic = ic.fillna(0.0)
            from research.dpp_selection import quality_from_ic
            quality = quality_from_ic(ic)
        if k is None:
            k = int(np.ceil(0.7 * len(corr)))
        res = dpp_select(corr, k=k, quality=quality, sigma=sigma)
        # 质量保留率（入选子集 vs 候选池的 |IC| 均值）
        def _mean_abs(col: str) -> float:
            vals = [meta.get(n, {}).get(col) for n in res["selected"]]
            pool = [meta.get(n, {}).get(col) for n in corr.index]
            v = pd.Series(vals, dtype=float).abs().dropna()
            p = pd.Series(pool, dtype=float).abs().dropna()
            return float(v.mean()) if len(v) else float("nan"), \
                   float(p.mean()) if len(p) else float("nan")
        if quality_col is not None and quality_col in reg.columns:
            sel_m, pool_m = _mean_abs(quality_col)
            res["quality_mean_selected"] = sel_m
            res["quality_mean_pool"] = pool_m
        log.info("DPP 筛选: 池 %d → %d 因子, max|corr| %.3f→%.3f, mean|corr| %.3f→%.3f",
                 res["n_pool"], res["k"], res["max_abs_corr_pool"],
                 res["max_abs_corr_selected"], res["mean_abs_corr_pool"],
                 res["mean_abs_corr_selected"])
        return res
