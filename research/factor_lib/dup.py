"""因子库冗余索引、快速预检与残差 IC（自 research/factor_library.py 拆分）。"""
from __future__ import annotations

import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd

from research.factor_lib.schema import name_slug
from research.factor_lib.stats import row_rank_zscore

log = logging.getLogger("factor_library")

#: 冗余索引进程级缓存（由 research.factor_library._DUP_INDEX_CACHE 共享同一对象）
DUP_INDEX_CACHE: dict[str, dict] = {}


class FactorDupMixin:
    """FactorLibrary 的冗余预检与残差 IC 能力。"""

    def dup_index(self) -> dict | None:
        """加载 ``dup_audit.py`` 预计算的全库冗余索引；不可用返回 None。

        索引三件套（都落在库目录下，随库走，不属于代码仓库）：
        ``dup_matrix.npz``（相关矩阵 + 因子名）· ``dup_signatures.npy``（采样签名，
        ``(K,F,C) float32``，memmap 打开）· ``dup_meta.json``（对齐日历与股票池）。

        有了它，冗余预检从「逐候选读全库 58 MB 面板、965 个约 167 分钟」变成
        「一次矩阵乘、秒级」——因为"因子 i 与 j 有多像"是只与库内容有关的静态
        事实，不该每来一个新因子重算一遍。
        """
        if not self.dataset:
            # 老调用路径：FactorLibrary() 不指定数据集时没有库目录，索引自然不存在
            return None
        base = Path(self.base_root) / self.dataset
        npz_f = base / "dup_matrix.npz"
        sig_f = base / "dup_signatures.npy"
        meta_f = base / "dup_meta.json"
        if not (npz_f.exists() and sig_f.exists() and meta_f.exists()):
            return None
        key = str(base)
        hit = DUP_INDEX_CACHE.get(key)
        if hit is not None:
            return hit
        try:
            meta = json.loads(meta_f.read_text(encoding="utf-8"))
            z = np.load(npz_f)
            names = [str(n) for n in z["names"]]
            sig = np.load(sig_f, mmap_mode="r")
            codes = list(meta["codes"])
            if sig.shape[1:] != (len(names), len(codes)):
                log.warning("冗余索引形状不匹配：signature %s vs %d 因子 × %d 股票，"
                            "回退逐面板比对", sig.shape, len(names), len(codes))
                return None
            norms_f = base / "dup_norms.npy"
            norms = np.load(norms_f) if norms_f.exists() else None
            # 缓存校验：索引扩过因子后旧 norms 会短一截，直接广播会炸
            # （2026-11-22 实测 1067 签名 vs 965 norms）。长度不符即重算。
            if norms is None or len(norms) != len(names):
                norms = np.zeros(len(names), dtype=np.float64)
                for k in range(sig.shape[0]):
                    norms += (sig[k].astype(np.float64) ** 2).sum(axis=1)
                np.save(norms_f, norms)
            idx = {"sig": sig, "names": names, "norms": norms, "corr": z["corr"],
                   "dates": pd.DatetimeIndex(meta["dates"]), "codes": codes,
                   "built_at": meta.get("built_at", "?")}
            # 名单新鲜度断言（2026-11-22）：索引是**当时**库的快照，入库/退登记
            # 后就失真——近邻集合不完整时 precheck 仍"能跑"，但查重结论偏松。
            # 覆盖不足九成即大声告警（不硬失败：宁可有旧索引也不静默裸跑）。
            try:
                reg_n = len(pd.read_csv(self._registry_path, usecols=["name"]))
            except Exception:  # noqa: BLE001
                reg_n = None
            if reg_n is not None and len(names) < 0.9 * reg_n:
                log.warning(
                    "冗余索引过期：快照 %d 因子 vs 当前 registry %d 行"
                    "（覆盖 %.0f%%，构建于 %s）⇒ 近邻集合不完整，请重跑 "
                    "`python -m scripts.factors.dup_audit --dataset %s`",
                    len(names), reg_n, 100 * len(names) / reg_n,
                    idx["built_at"], self.dataset)
            DUP_INDEX_CACHE[key] = idx
            log.info("冗余索引已加载：%d 因子 × %d 采样日 × %d 股票（构建于 %s）",
                     len(names), sig.shape[0], len(codes), idx["built_at"])
            return idx
        except Exception as e:  # noqa: BLE001
            log.warning("冗余索引不可用（回退逐面板比对）：%s: %s", type(e).__name__, e)
            return None

    def precheck_dup(self, panel, name: str = "", topk: int = 5) -> dict:
        """**登记前**冗余预检：最像哪几个、ρ 多大、对最近邻还有没有正交增量。

        与 :meth:`_dup_check_fast` 的分工：后者是入库路径上的"够用就走"
        （只取 top1、直接写 registry）；本方法只读、给 top-k 与判定，供人工
        在**入库之前**决定这个因子该不该进库。

        口径与局限（引用时必须带上）：

        - ρ 是**逐日截面秩相关**在抽样日历上的均值，只反映"因子值像不像"；
        - 判重看 ``|ρ|``（反向完全重复的因子同样是重复，如 ``SUMP`` vs ``SUMD``
          ρ=−1.000）；``top`` 里保留符号，便于识别反向关系；
        - ``resid_ic`` / ``resid_t`` 是对**最近邻**做逐日截面回归后的残差 IC，
          ``|t| ≥ 2`` 才算"仍有独立增量"——只看 ρ 会误杀这类因子
          （2026-11-12 实测 ``VSUMN30`` vs ``VSUMD30`` ρ=1.000 但残差 t=25.4）；
        - 索引只覆盖建立索引时的库快照（``index_built_at``）；库重建过而索引
          没重建时，近邻集合会过期，结论不可用于长期存档。

        Returns:
            dict: ``available`` / ``reason``（不可用时）· ``top``（近邻列表）·
            ``top_corr`` · ``top_name`` · ``resid_ic`` · ``resid_t`` ·
            ``verdict``（独立 / 近重复但有增量 / 近重复无增量 / 重复）·
            ``index_built_at``。
        """
        idx = self.dup_index()
        if idx is None:
            return {"available": False,
                    "reason": "冗余索引不存在（先跑 scripts.factors.dup_audit）"}
        dates, codes = idx["dates"], idx["codes"]
        arr = panel.reindex(index=dates, columns=codes).to_numpy(dtype=np.float64)
        if arr.size == 0 or np.isfinite(arr).mean() < 0.05:
            return {"available": False, "reason": "与索引日历/股票池几乎不重叠"}
        zq = row_rank_zscore(arr)
        sig = idx["sig"]
        num = np.zeros(len(idx["names"]), dtype=np.float64)
        for k in range(len(dates)):
            zk = zq[k]
            if zk.any():
                num += sig[k].astype(np.float32) @ zk
        snew = float((zq.astype(np.float64) ** 2).sum())
        if snew <= 0:
            return {"available": False, "reason": "样本全同值，无截面变异"}
        corr = np.clip(num / np.sqrt(np.clip(idx["norms"] * snew, 1e-12, None)), -1.0, 1.0)
        # 排除自身：对**已在库**的因子做预检时，它自己就是 ρ=1.0 的最近邻
        abs_corr = np.abs(corr)
        if name:
            abs_corr = abs_corr.copy()
            abs_corr[np.asarray(idx["names"]) == name] = -1.0
        order = np.argsort(-abs_corr)[:max(1, int(topk))]
        top = [{"name": str(idx["names"][j]), "corr": round(float(corr[j]), 4)}
               for j in order]
        top_corr, top_name = abs(top[0]["corr"]), top[0]["name"]
        # 残差回归是唯一的重活（全样本逐日截面 OLS，实测 8~13 s/因子）。
        # 只在"疑似重复"时才值得算——ρ 不到触发线的不存在"等价"问题。
        from research.dup_criteria import (
            classify, classify_independent, explain, should_check)

        if should_check(top_corr):
            opp = self.get_panel(top_name)
            if opp is not None:
                from research.dup_criteria import rank_resid_stats

                st = rank_resid_stats(panel, {top_name: opp},
                                      self.default_returns_panel())
                v = classify(st)
            else:
                # 没有独立面板（批量入库的 builder 行）⇒ 用索引里已有的签名兜底。
                # 不兜底就等于「库内最主要的那部分最近邻一律放行」——等价检查静默失效。
                from research.dup_criteria import rank_resid_stats_from_sig

                j = [str(n) for n in idx["names"]].index(top_name)
                st = rank_resid_stats_from_sig(
                    zq, np.asarray(idx["sig"][:, j, :], dtype=np.float32))
                v = classify(st)
                if not v.tested:
                    # 兜底也没测成 ⇒ 「无法检验」，**不能**当「不相似」
                    v = classify({"rel_std": float("nan"), "n_span": 0})
        else:
            v = classify_independent(top_corr)
        return {
            "available": True, "top": top,
            "top_corr": round(float(top_corr), 4), "top_name": top_name,
            "verdict": v.level, "verdict_detail": v.reason,
            "rel_std": round(float(v.rel_std), 6) if np.isfinite(v.rel_std) else None,
            "resid_ic": round(float(v.resid_ic), 4) if np.isfinite(v.resid_ic) else None,
            "resid_t": round(float(v.resid_t), 2) if np.isfinite(v.resid_t) else None,
            "removable": v.removable, "tested": v.tested,
            "criteria": explain(),
            "index_built_at": idx.get("built_at", "?"),
        }

    def _dup_check_fast(self, panel, dup_corr, reject_dup, name="") -> dict | None:
        """签名查表版冗余预检；索引不可用或样本不重叠时返回 None（调用方回退）。

        精度：索引只用抽样日历，与全样本逐日相关实测差 ≤0.02（4 对已知因子
        对照），用于触发线判断足够；报告口径见
        ``reports/library_governance/dup_audit.md``。

        **判据（2026-11-12 改口径）**：`dup_corr` 只用来决定「值不值得做残差检验」
        与日志提示，**不参与"是否重复"的判定**。真正判重看秩空间残差
        （``research.dup_criteria``）：

        - ``rel_std < 1e-3`` ⇒ **等价**（单调变换/镜像）⇒ ``reject_dup`` 时直接拒
        - 否则放行，即使 ρ 高达 0.999——实测 129 个「ρ≥0.95 的冗余」里
          95 个秩空间仍有 7%~27% 残差标准差，按 ρ 判会误杀真信号

        ``reject_dup=True`` 时**只拒等价**，不拒「高相关但有增量」。
        """
        res = self.precheck_dup(panel, name=name, topk=1)
        if not res.get("available"):
            return None
        top_corr, top_name = res["top_corr"], res["top_name"]
        verdict, detail = res["verdict"], res.get("verdict_detail", "")
        rel_std, resid_ic, resid_t = res["rel_std"], res["resid_ic"], res["resid_t"]
        msg = (f"因子 {name} 冗余预检（签名查表）: 最近邻 {top_name} |ρ|={top_corr:.4f}"
               f" ⇒ {verdict}" + (f"（{detail}）" if detail else ""))
        if res.get("removable"):
            log.warning(msg)
            if reject_dup:
                raise ValueError(
                    f"入库被拒：新因子与库内 {top_name} 秩空间等价"
                    f"（rel_std={rel_std}），对模型没有新信息。{msg}")
        else:
            log.info(msg)
        return {
            "dup_checked": True,
            "dup_corr_max": round(top_corr, 3),
            "dup_top": top_name,
            "resid_ic": resid_ic if resid_ic is not None else "",
            "resid_t_nw": resid_t if resid_t is not None else "",
            "dup_verdict": verdict,
        }

    def _run_dup_check(self, name, panel, returns_panel, check_dup, dup_corr, reject_dup,
                       include_builder_rows: bool = False) -> dict:
        """冗余预检：与库内已有因子算截面相关 + 对最相关因子做正交残差 IC。

        Args:
            include_builder_rows: 是否把批量入库（``merge_outputs()``，没有
                ``panel_path``）的因子也纳入比较。默认 False——它们的面板要经
                扩展路径才找得到，而全库比较实测约 **167 分钟**（全A 938 个
                ≈57MB 面板，单候选 10.7s，2026-09-12 实测）。开 True 即完整
                覆盖，代价是每次入库都要等这么久。

        Returns:
            dict: dup_checked / dup_corr_max / dup_top / resid_ic / resid_t_nw。
            check_dup=False 时 dup_checked=False，其余为空。

        历史教训（2026-09-12）：原先用 ``Path(str(r.get("panel_path", "")))``，
        扁平行上得到字符串 ``"nan"``、``exists()`` 为 False → ``continue``，
        912 个批量入库因子被**静默跳过**，预检实际只覆盖 20 余个正规因子，
        而 registry 写的是 ``dup_checked=True``。现在覆盖面**一定会打印**，
        不再用静默跳过冒充全量预检。
        """
        empty = {"dup_checked": False, "dup_corr_max": "", "dup_top": "", "resid_ic": "", "resid_t_nw": ""}
        if not check_dup:
            return empty
        fast = self._dup_check_fast(panel, dup_corr, reject_dup, name=name)
        if fast is not None:
            return fast
        hits = []
        reg = self._load_registry()
        candidates = [r for _, r in reg.iterrows() if r["name"] != name]
        n_total = len(candidates)
        if not include_builder_rows:
            candidates = [r for r in candidates if not self._is_blank(r.get("panel_path"))]
        n_pool = len(candidates)
        for r in candidates:
            p = self._resolve_panel_path(r)
            if p is None:
                continue
            try:
                old = pd.read_parquet(p)
            except Exception:
                continue
            common_dates = panel.index.intersection(old.index)
            common_codes = panel.columns.intersection(old.columns)
            if len(common_dates) < 30 or len(common_codes) < 10:
                continue
            a = panel.loc[common_dates, common_codes]
            b = old.loc[common_dates, common_codes]
            valid = a.notna() & b.notna()
            # 单日有效样本过少的截面相关没有意义：2 个点的秩相关恒为 ±1，
            # 会把几乎全空的旧面板（如 alpha101_096，非空率 0.000）顶成"最近邻"
            # ——2026-11-20 fd_net_support 实测 dup=1.0000 就是这个假象。
            enough = valid.sum(axis=1) >= 10
            if not enough.any():
                continue
            ra = a.where(valid).rank(axis=1).loc[enough]
            rb = b.where(valid).rank(axis=1).loc[enough]
            corr = ra.corrwith(rb, axis=1, method="pearson").mean()
            if not np.isnan(corr):
                hits.append((float(corr), r["name"]))
        if n_pool < n_total:
            log.warning("冗余预检覆盖 %d/%d 个库内因子：%d 个批量入库因子（无 panel_path）"
                        "未参与比较。要全量覆盖用 include_builder_rows=True"
                        "（全库实测约 167 分钟）。",
                        n_pool, n_total, n_total - n_pool)
        if not hits:
            if n_pool:
                log.warning("冗余预检可比对数为 0/%d（候选面板缺失或无重叠样本），"
                            "dup_checked=True 只表示预检已执行、不代表已充分比较", n_pool)
            return {**empty, "dup_checked": True}
        hits.sort(reverse=True)
        log.info("冗余预检覆盖: 实际比较 %d/%d 个库内因子", len(hits), n_total)
        top_corr, top_name = hits[0]
        # ---- 判据与快路径统一走 dup_criteria（2026-11-12）----
        # 这里原来用 raw 值的 resid_t（|t|≥2 算有增量），已被证伪：
        # 纯单调变换（rank 版本）在 raw 空间留下曲线残差，能给出 t=−7.4 的伪增量。
        from research.dup_criteria import rank_resid_stats
        from research.dup_criteria import (
            classify, classify_independent, explain, should_check)

        if should_check(top_corr):
            opp = self.get_panel(top_name)
            if opp is not None:
                v = classify(rank_resid_stats(panel, {top_name: opp},
                                              returns_panel))
            else:
                v = classify({"rel_std": float("nan"), "n_span": 0})
        else:
            v = classify_independent(top_corr)
        msg = (f"因子 {name} 冗余预检: 最近邻 {top_name} |ρ|={top_corr:.4f}"
               f" ⇒ {v.level}" + (f"（{v.reason}）" if v.reason else ""))
        if v.removable:
            log.warning(msg)
            if reject_dup:
                raise ValueError(
                    f"入库被拒：与库内 {top_name} 秩空间等价"
                    f"（rel_std={v.rel_std:.2e}），对模型没有新信息。{msg}\n"
                    f"判据：{explain()}")
        else:
            log.info(msg)
        return {
            "dup_checked": True,
            "dup_corr_max": round(top_corr, 3),
            "dup_top": top_name,
            "resid_ic": round(float(v.resid_ic), 4) if np.isfinite(v.resid_ic) else "",
            "resid_t_nw": round(float(v.resid_t), 2) if np.isfinite(v.resid_t) else "",
            "dup_verdict": v.level,
        }

    def _residual_ic(self, panel, returns_panel, top_name) -> tuple[float, float]:
        """对新因子做「对 top 因子逐日截面回归取残差」，算残差 IC 与 NW t。

        残差 IC 显著（|t|>2）→ 新因子相对库内最相似因子仍含增量信息；
        不显著 → 只是旧因子的（近似）线性组合，入库价值低。

        口径：逐日 **Rank IC**（残差与未来收益先截面 rank 再 Pearson，与
        ``calc_ic_series`` 的 spearman 默认一致）。2026-09-11 前为原始
        Pearson——与库内 "IC" 一词的其余用法不同义且未声明；存量 registry 行
        的 ``resid_ic`` / ``resid_t_nw`` 为旧口径，重新注册后按新口径覆盖。
        """
        old = self.get_panel(top_name)
        if old is None:
            return float("nan"), 0.0
        common_dates = panel.index.intersection(old.index).intersection(returns_panel.index)
        common_codes = panel.columns.intersection(old.columns).intersection(returns_panel.columns)
        resid_dates, resid_vals = [], []
        for d in common_dates:
            y = panel.loc[d, common_codes]
            x = old.loc[d, common_codes]
            r = returns_panel.loc[d, common_codes]
            ok = y.notna() & x.notna() & r.notna()
            if ok.sum() < 20:
                continue
            yv = y[ok].values.astype(float)
            xv = x[ok].values.astype(float)
            rv = r[ok].values.astype(float)
            X = np.column_stack([np.ones(len(xv)), xv])
            coef, *_ = np.linalg.lstsq(X, yv, rcond=None)
            resid = yv - X @ coef
            y_scale = float(np.std(yv))
            # 完全共线判零用**相对**阈值：面板是 float32，线性相关时残差不会精确
            # 为 0，而是 1e-7 量级的浮点噪声。原来的绝对阈值 1e-10 永远触发不了，
            # 于是"同一个因子换了个名字"会被算出一个纯噪声的伪残差 IC
            # （2026-11 实测 rev_1m 类重复因子给过 +0.0165 的假信号）。
            if y_scale <= 0 or float(np.std(resid)) / y_scale < 1e-6:
                resid_dates.append(d)
                resid_vals.append(0.0)
                continue
            if len(resid) < 5 or np.std(rv) == 0:
                continue
            ic_d = float(np.corrcoef(
                pd.Series(resid).rank().values,
                pd.Series(rv).rank().values,
            )[0, 1])
            if not np.isnan(ic_d):
                resid_dates.append(d)
                resid_vals.append(ic_d)
        if len(resid_dates) < 20:
            return float("nan"), 0.0
        from stats.robust_stats import nw_tstat
        t_nw, _se, _lag = nw_tstat(pd.Series(resid_vals, index=resid_dates).values)
        return float(np.mean(resid_vals)), float(t_nw)
