"""
因子库（Factor Library / Factor Zoo）
====================================

把挖掘/合成产出的因子**持久化**为一个可查询、可对比、可迭代的因子库。

解决的问题（用户需求）：
1. 每个因子都能快速查看**某一段时间**的回测结果 —— 通过预存 IC 序列与多套
   canonical 回测的净值/日收益，``evaluate_period`` 按时间段切片、重算指标，秒级返回。
2. 所有因子可以**统一对比**绩效指标、挑选好因子 —— ``compare`` 按任意指标/配置排序。
3. 复合因子**入库并参与下一轮迭代** —— 复合因子记录 ``parents`` 血缘；``load_library_features``
   把它们作为新特征喂给下一轮挖掘（``mine_factors --use-library``）。

持久化结构（root 默认 e:/data/factor_library/）：
    registry.csv              # 所有因子的元数据 + 各配置绩效指标
    panels/<slug>.parquet     # 预计算因子面板 (date × code)，已截面标准化
    evals/<slug>.parquet      # ic 序列 + 各 canonical 配置的 equity/dret（按日期索引）

按数据集分库根（dataset）：
    传入 dataset=<name> 时，上述三件套落在 root/<dataset>/ 子目录下，互不串扰。
    FactorLibrary.list_datasets() 可列出全部数据集；CLI 用 --dataset 指定，
    mine/synthesize 用 --library-dataset（不传则自动推导：真实→<指数>_<年>，mock→mock）。

canonical 回测配置（注册时一次性算好，之后查看/对比都不重算）：
    ls_M  : TopK 多空, k=30, 月调仓
    lo_M  : TopK 纯多, k=30, 月调仓
    ls_W  : TopK 多空, k=30, 周调仓

两段式入库（2026-11-02）：
    ``ingest``   面板落盘 + IC 序列 + 多周期 IC + 标签     ≈ 17 s/因子（关 evidence；
                 再关 horizons 约 8 s；开 evidence 约 102 s，那三列不参与门槛）
    ``evaluate`` 三套 canonical 回测 + eval 落盘 + 回填指标 ≈ 3.3 s/因子（all_a）
    ``register`` 两者的兼容包装（900+ 处调用点，行为不变）

    拆分的理由：合在一起时"便宜入库"没有入口，批量通道只好绕过库入口直写
    registry，于是库分成"有评估的"和"只有面板的"两半。状态用
    ``eval_status``（ingested/evaluated）+ ``evaluated_at`` 显式表达，
    契约测试见 ``tests/factor_library/test_factor_library_contract.py``。

    ⚠️ 耗时结构反直觉（2026-11-02 实测）：三套回测只要 3.3 s，131 s 里
    90% 是 ``ic_decay5``/``monotonicity``/``pfs`` 三个证据列。所以"补评估"
    在并行下是十分钟级动作，不要被 register 的总耗时吓住。
"""
from __future__ import annotations

import logging
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from backtest.costs import ShortCostModel
from backtest.engine import VectorBacktest
from research.factor_lib.analytics import FactorAnalyticsMixin
from research.factor_lib.dup import DUP_INDEX_CACHE as _DUP_INDEX_CACHE  # noqa: F401
from research.factor_lib.dup import FactorDupMixin
from research.factor_lib.schema import (  # noqa: F401
    CANONICAL_COLUMNS,
    CANONICAL_CONFIGS,
    DEFAULT_PRODUCER,
    FAMILY_WHITELIST,
    FREQUENCY_WHITELIST,
    GROUP_ORDER,
    IC_HORIZONS,
    MATURITY_VALUES,
    METRIC_COLS,
    SET_TO_FAMILY,
    SET_TO_GROUP,
    SOURCE_PREFIXES,
    STAT_COLUMNS,
    TAG_COLUMNS,
    family_for_set,
    group_for_set,
    name_slug,
    normalize_tags,
    source_for,
)
from research.factor_lib.schema import CanonicalConfig as _Config  # noqa: F401
from research.factor_lib.schema import align_registry as _align_registry
from research.factor_lib.schema import cmp_parts as _cmp_parts  # noqa: F401
from research.factor_lib.schema import coerce_date as _coerce_date  # noqa: F401
from research.factor_lib.schema import (
    collapse_duplicate_names as _collapse_duplicate_names,
)
from research.factor_lib.schema import count_changed as _count_changed
from research.factor_lib.schema import family_key as _family_key  # noqa: F401
from research.factor_lib.schema import sanitize_dataset as _sanitize_dataset
from research.factor_lib.schema import write_parquet_robust as _write_parquet_robust
from research.factor_lib.stats import evidence_brief as _evidence_brief  # noqa: F401
from research.factor_lib.stats import finite as _finite
from research.factor_lib.stats import fmt_num as _f  # noqa: F401
from research.factor_lib.stats import forward_returns as _forward_returns  # noqa: F401
from research.factor_lib.stats import panel_ic_stats as _panel_ic_stats
from research.factor_lib.stats import (  # noqa: F401
    registry_ic_stats,
    returns_panels_equal,
    row_rank_zscore,
    window_stats,
)
from stats.ic import MIN_IC_SAMPLES, calc_ic_series

log = logging.getLogger("factor_library")

# --- 复权收盘 / 掩码 / 收益面板进程级缓存（按 cache root 共享，避免测试重复读盘）---
_ADJ_CACHE: dict[str, tuple] = {}
_PX_CACHE: dict[tuple[str, str], pd.DataFrame] = {}
_MASK_CACHE: dict[str, object] = {}
_RP_CACHE: dict[str, pd.DataFrame] = {}
_RP_BASIS: dict[str, str] = {}


class FactorLibrary(FactorDupMixin, FactorAnalyticsMixin):
    """因子持久化仓库。"""

    def __init__(self, root: str | Path | None = None, dataset: str | None = None):
        if root is None:
            # 多机适配：缺省根走 config 单一真源，**不硬编码盘符**
            # （两台机器数据盘不同：一台 D:/data、一台 E:/data）
            from config import Config
            root = Config.paths().get("factor_library_root") or ""
            if not str(root).strip():
                raise RuntimeError(
                    "factor_library.root 未配置：请检查 config/settings.yaml")
        self.base_root = Path(root)
        self.dataset = dataset
        # 按数据集分库根：dataset 给定时落到 base_root/<dataset>/，否则用 legacy 默认库（向后兼容）
        self.root = self.base_root / _sanitize_dataset(dataset) if dataset else self.base_root
        self.panels_dir = self.root / "panels"
        self.evals_dir = self.root / "evals"
        # 静默失败守卫（2026-11-18）：下面的 mkdir 会让「库不存在」变成「建一个空库」，
        # 随后 registry 读到 0 行、所有循环空转、结果是一张空表而非报错。
        # 2026-11-18 下线 hs300_2022_2025 后，仍有 6 个脚本的 --dataset 默认值指向它，
        # 每次调用都会把删掉的空壳目录重新 mkdir 出来 —— 必须在这里出声。
        if dataset and not self.root.exists():
            log.warning(
                "因子库数据集 %r 不存在（%s），正在新建空库。若并非有意建库，"
                "请检查 --dataset；可用数据集：%s",
                dataset, self.root, self.list_datasets(self.base_root) or "（无）")
        self.panels_dir.mkdir(parents=True, exist_ok=True)
        self.evals_dir.mkdir(parents=True, exist_ok=True)
        self._registry_path = self.root / "registry.csv"

    @classmethod
    def list_datasets(cls, root: str | Path | None = None) -> list[str]:
        """列出 base_root 下所有含 registry.csv 的数据集名（按数据集分库根）。"""
        if root is None:
            # 同上：缺省根走 config 单一真源，不硬编码盘符
            from config import Config
            root = Config.paths().get("factor_library_root") or ""
            if not str(root).strip():
                raise RuntimeError(
                    "factor_library.root 未配置：请检查 config/settings.yaml")
        base = Path(root)
        if not base.exists():
            return []
        return sorted(d.name for d in base.iterdir()
                      if d.is_dir() and (d / "registry.csv").exists())

    # ---- registry IO ----
    def _load_registry(self) -> pd.DataFrame:
        if self._registry_path.exists():
            reg = _align_registry(
                pd.read_csv(self._registry_path, dtype={"parents": str}))
            return _collapse_duplicate_names(reg, where=f"load:{self.dataset}")
        # schema 真源 = 模块级 CANONICAL_COLUMNS：空库也给完整列集，免得
        # "新建库少几列 → 第一次批量入库后又变成另一套"
        return pd.DataFrame(columns=list(CANONICAL_COLUMNS))

    def _save_registry(self, df: pd.DataFrame) -> None:
        # 写临时文件再原子替换，避免 read-modify-write 并发入库时损坏 CSV。
        # 列序统一按 CANONICAL_COLUMNS（未知列留尾部）——两条入库通道
        # （register / merge_outputs）写出的文件因此共享同一套 schema；
        # 编码统一 utf-8-sig，与历史 merge_outputs 产物一致（Excel 可直接读）。
        # 走 _align_registry 而非在此重算 head/tail：列对齐只有一处实现，
        # 免得两个函数对"缺列怎么办"理解不一致（2026-09-12 补列被丢的坑）。
        df = _align_registry(df)
        tmp = self._registry_path.with_suffix(".csv.tmp")
        df.to_csv(tmp, index=False, encoding="utf-8-sig")
        # Windows 上 os.replace 会因"目标文件被别的句柄打开"（Excel/编辑器/
        # 杀软扫描/另一个进程正在读）抛 PermissionError[WinError 5]。这在
        # 2026-11-02 的 10 进程回填里真实打断过整批（957 个算到一半全丢）。
        # 重试 5 次、退避 0.2~3.2 s，足够熬过瞬时占用。
        for attempt in range(5):
            try:
                tmp.replace(self._registry_path)
                return
            except PermissionError:
                if attempt == 4:
                    raise
                time.sleep(0.2 * (2 ** attempt))

    # ---- 注册 ----
    def ingest(
        self,
        name: str,
        panel: pd.DataFrame,
        returns_panel: pd.DataFrame | None = None,
        kind: str = "raw",
        formula: str | None = None,
        parents: list[str] | None = None,
        source: str = "",
        ic_method: str = "spearman",
        family: str = "",
        frequency: str = "",
        maturity: str = "experimental",
        note: str = "",
        horizons: tuple[int, ...] | None = (1, 5, 10, 20),
        evidence: bool = True,
        write_panel: bool = True,
        #: 🚨 2026-11-12 起**默认开启**：新因子入库自动查重。
        #: 旧默认 False 的后果是 ``dup_checked`` 全库 0 行、
        #: ``contract_violations()`` 里"正式因子不许没查过冗余"这条门禁永远红着。
        check_dup: bool = True,
        dup_corr: float = 0.7,
        #: 是否拒绝**秩空间等价**的因子。默认 True：等价因子对模型没有新信息。
        #: 注意它**不**拒绝「高相关但秩空间有增量」——那类必须放行（2026-11-12）。
        reject_dup: bool = True,
        dup_include_builder_rows: bool = False,
        persist: bool = True,
        ret_basis: str | None = None,
    ) -> dict:
        """因子登记的**便宜半段**：面板落盘 + IC 序列 + 多周期 IC + registry 行。

        2026-11-02 从 :meth:`register` 拆出。拆之前实测 all_a 规模
        （2487 日 × 5822 只）单因子 **131.4 s**，但耗时结构反直觉：

        =========================  =======  ============================
        环节                       耗时      性质
        =========================  =======  ============================
        IC 序列                       3.1 s   入门必需
        多周期 IC（h5/h10/h20）       9.3 s   可选（``horizons=None`` 关）
        ``autocorr``                  3.2 s   入门必需（换手代理）
        面板写盘                     ~2.0 s   入门必需
        ``ic_decay5``                30.4 s   报告列
        ``monotonicity``             13.2 s   报告列
        ``pfs``（扰动保真）           47.4 s   报告列
        三套 canonical 回测            3.3 s   入门必需（在 evaluate 里）
        =========================  =======  ============================

        也就是说**贵的不是回测，是三个明确"不参与入库门槛"的证据列**
        （见 :func:`_panel_ic_stats` 注释）。实测本方法：默认参数 17.5 s，
        ``evidence=False`` 同价，``evidence=False, horizons=None`` 约 8 s。
        要这三列时再单独补。

        评估状态写在 ``eval_status`` / ``evaluated_at`` 两列，**显式**表达，
        不再靠 ``sharpe_ls_M`` 是否为 NaN 去猜。

        Args:
            name: 因子唯一名。
            panel: date×code 因子面板（建议已截面标准化）。
            returns_panel: date×code **1 日**远期收益面板（``shift(-1)`` 口径）。
                省略时用库内默认收益面板（:meth:`default_returns_panel`）。
                多周期 IC 由本面板累乘推导，保证与 1 日 IC 严格同源。
            horizons: 需补算的多周期 IC；``None`` 或 ``()`` 表示只算 1 日。
            evidence: 是否计算 ``ic_decay5`` / ``monotonicity`` / ``pfs`` 三列
                （合计约 91 s，all_a 规模）。批量入库关掉，逐因子精读时开。
            write_panel: ``False`` 时不动已有面板文件，只更新 registry（回填用）。
            persist: ``False`` 时不写 registry，供 :meth:`register` 合并成一次写入。
            ret_basis: 收益口径标记，省略时按 :meth:`_ret_basis_for` 与库内默认
                收益逐值核对得出（``adj_close_pct_v1`` / ``close_pct_v1`` /
                ``caller_supplied``），供晋升门槛 ``stale_caliber`` 判定。
        Returns:
            该因子的 registry 行（dict）；canonical 指标列为空。
        """
        if returns_panel is None:
            returns_panel = self.default_returns_panel()
        if ret_basis is None:
            ret_basis = self._ret_basis_for(returns_panel)
        # 标签先过受控词表（越界只告警）：登记是唯一入口，入口不校验，
        # 后面每个消费者都得各自防漂移。
        family, frequency, maturity = normalize_tags(
            family=family, frequency=frequency, maturity=maturity,
            where=f"ingest({name})")
        slug = name_slug(name)
        panel_path = self.panels_dir / f"{slug}.parquet"
        eval_path = self.evals_dir / f"{slug}.parquet"

        stats = _panel_ic_stats(panel, returns_panel, ic_method=ic_method,
                                horizons=horizons, evidence=evidence)
        ic = stats.pop("_ic")

        if write_panel:
            _write_parquet_robust(panel.astype(np.float32), panel_path)

        # IC 序列先单列落盘，evaluate 之后在保留该列的前提下补回测列。
        # 这样只 ingest 过的因子也能做时间段 IC 切片（evaluate_period 的部分功能）。
        _write_parquet_robust(
            pd.DataFrame({"ic": ic}).sort_index(), eval_path)

        dup_row = self._run_dup_check(name, panel, returns_panel, check_dup, dup_corr,
                                      reject_dup,
                                      include_builder_rows=dup_include_builder_rows)
        row = {
            "name": name,
            "kind": kind,
            "formula": formula if formula is not None else name,
            "source": source,
            "dataset": self.dataset or "",
            "parents": "|".join(parents) if parents else "",
            "created_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "family": family,
            "frequency": frequency,
            "maturity": maturity,
            "note": note,
            "n_dates": panel.shape[0],
            "n_codes": panel.shape[1],
            "eval_status": "ingested",
            "evaluated_at": "",
            "ret_basis": ret_basis,
            **stats,
            **dup_row,
            # write_panel=False 时不落 slug 文件，写空串让 _resolve_panel_path
            # 走「panels/<name>.parquet」回退（builder 通道的落盘口径）。
            "panel_path": str(panel_path) if write_panel else "",
            "eval_path": str(eval_path),
        }
        if persist:
            self._upsert_row(row)
        log.info("因子登记(ingest): %s IC=%+.4f t_nw=%.2f best=待评估",
                 name, row["ic_mean"], row["t_stat_nw"])
        return row

    def evaluate(
        self,
        name: str,
        returns_panel: pd.DataFrame | None = None,
        *,
        panel: pd.DataFrame | None = None,
        short_costs: ShortCostModel | None = None,
        deleverage: bool = False,
        persist: bool = True,
        use_mask: bool = True,
        mask_lag: int = 0,
        recompute_ic: bool = False,
        ic_series: pd.Series | None = None,
    ) -> dict:
        """补算 canonical 回测（**评估那半段**），回填 registry 指标。

        实测 3.3 s/因子（all_a 2487 日 × 5822 只）——比 :meth:`ingest` 便宜，
        所以"把库补成整齐的"在并行下是十分钟级动作，不是几十小时。

        与 :meth:`ingest` 配套：ingest 负责"有因子"，本方法负责"有数"。
        必须 ingest 过（registry 里有行），否则抛 ``KeyError``——刻意不隐式
        建行，避免出现"评估了但没登记"的第三态。

        Args:
            name: 已登记因子名。
            returns_panel: 1 日远期收益面板；省略时按缓存日线现算
                （:meth:`default_returns_panel`，``close.pct_change().shift(-1)``）。
            panel: 显式传入面板（``register`` 合并写入时用，避免读盘回环）。
            short_costs: 空头腿成本模型（默认沿用引擎默认：启用借券费）。
            deleverage: 1 倍资金约束。
            persist: ``False`` 时只返回指标、不写 registry。
            use_mask: 回测前把**不可交易**（停牌/收盘封板/ST）的格子因子值置空，
                即"选不到的票不参与排序"。2026-11-04 起默认开：不开的话，
                涨停封板当天买不进的那批票照样计入多空，头部因子会被系统性高估
                （实测 `alpha191_015` sharpe 2.75 → **−0.71**）。
                ⚠️ 只作用于**回测**，不改落盘面板、不改 IC —— IC 是预测力统计量，
                口径保留全截面。
            mask_lag: 掩码取样日，必须与成交日一致。库内收益是 ``shift(-1)``
                ⇒ T 日收盘建仓 ⇒ 默认 0。
            recompute_ic: 强制按当前收益面板重算 IC 序列（换口径迁移时用），
                否则沿用 eval 文件里已有的 ic 列。
            ic_series: 外部注入的 IC 序列（批量回填时直接用库内预计算的
                ``ic_h1``，省掉 3 s/因子的面板重算）。注入即视为权威，
                不再读旧 eval 文件、也不再现算。
        Returns:
            指标 dict（``*_ls_M`` / ``best_sharpe`` / ``evaluated_at`` …）。
        """
        reg = self._load_registry()
        hit = reg[reg["name"] == name]
        if hit.empty:
            raise KeyError(f"未登记因子 {name}：先 ingest() 再 evaluate()")
        if panel is None:
            panel = self.get_panel(name)
        if panel is None:
            raise FileNotFoundError(f"因子面板缺失：{name}（registry 的 panel_path 无效）")
        rp = returns_panel if returns_panel is not None else self.default_returns_panel()
        # 口径如实登记，但「调用方自带面板」不再等于「口径不明」：
        # 与库内默认收益逐值一致时继承库口径（见 :meth:`_ret_basis_for`）。
        ret_basis = self._ret_basis_for(returns_panel)

        # 回测用可交易面板；掩码不可用（缺状态表/复权文件）时退化为全可交易，
        # 但 mask_basis 会如实标成 ""，不让"没套上"看起来像"套上了"。
        #
        # 股票池重叠检查：掩码来自**真实市场**日线，若因子面板的股票池与它不
        # 重叠（mock 库、单元测试的合成代码），套上去只会全 NaN→全 True，白花
        # 13 秒建表。重叠不足一半就不套。
        eval_panel, mask_basis = panel, ""
        if use_mask:
            adj = self._adjusted_close()
            if adj is not None:
                ov = panel.columns.intersection(adj.columns)
                if len(ov) >= 0.5 * max(1, len(panel.columns)):
                    mask = self.tradable_mask(mask_lag)
                    if mask is not None:
                        mm = mask.reindex(index=panel.index, columns=panel.columns)
                        eval_panel = panel.where(mm.fillna(True))
                        mask_basis = f"tradable_t{mask_lag}"

        eval_cols, metric_rows, best_sharpe, best_config = self._canonical_eval(
            eval_panel, rp, short_costs=short_costs, deleverage=deleverage)

        eval_path = self.evals_dir / f"{name_slug(name)}.parquet"
        # 保留 ingest 阶段落的 ic 列；回填的老因子没有 ic 列，现算一次补上
        # （3 s 级），保证「eval 文件一定有 ic」这个不变量对两条路径都成立。
        # ``recompute_ic`` 用于口径迁移：换收益面板后旧 ic 已经不是同一个数。
        ic_s = ic_series
        if ic_s is None and not recompute_ic and eval_path.exists():
            try:
                old = pd.read_parquet(eval_path)
                if "ic" in old.columns:
                    ic_s = old["ic"]
            except Exception:  # noqa: BLE001
                log.warning("旧 eval 读取失败，按全新写入：%s", eval_path)
        if ic_s is None:
            try:
                ic_s = calc_ic_series(panel, rp, min_samples=MIN_IC_SAMPLES)
            except Exception:  # noqa: BLE001
                log.warning("IC 序列重算失败，eval 将缺 ic 列：%s", name)
        if ic_s is not None:
            eval_cols = {"ic": ic_s, **eval_cols}
        _write_parquet_robust(pd.DataFrame(eval_cols).sort_index(), eval_path)

        # 顺手把 IC 检验统计写回 registry：老因子（builder 通道）的
        # ic_mean / t_stat_nw 一直是空的，只有 ic_mean_h*，导致"按显著性
        # 排序"在半个库上失效。ic 序列就在手上，重算代价可忽略。
        ic_fields = registry_ic_stats(ic_s) if ic_s is not None else {}

        upd = {
            **ic_fields,
            **metric_rows,
            "best_sharpe": best_sharpe,
            "best_config": best_config,
            "eval_path": str(eval_path),
            "eval_status": "evaluated",
            "evaluated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            # 口径标记：老行没有这两列，一眼能看出哪些数是在哪个口径下算的
            # （2026-11-04 之前 = 未复权 + 无掩码）。
            "ret_basis": ret_basis,
            "mask_basis": mask_basis,
            # 回填场景下 registry 的 n_dates/n_codes 往往从没写过（builder 通道
            # 只写 ic 统计），评估时顺手用真实面板尺寸补齐，避免体检永远报空。
            "n_dates": panel.shape[0],
            "n_codes": panel.shape[1],
        }
        if persist:
            self.apply_eval(name, upd)
        log.info("因子评估(evaluate): %s best_sharpe=%.3f @%s",
                 name, best_sharpe, best_config)
        return upd

    def apply_eval(self, name: str, metrics: dict) -> None:
        """把 :meth:`evaluate` 的结果写回 registry（单条）。"""
        self.apply_eval_many({name: metrics})

    def apply_eval_many(self, mapping: dict[str, dict]) -> int:
        """批量把 :meth:`evaluate` 的结果写回 registry，**只落盘一次**。

        回填脚本的唯一写盘点：worker 只算（``evaluate(persist=False)``）、
        父进程汇总后调本方法，避免多进程同时写 ``registry.csv`` 互相截断。

        未登记的名字**跳过并计数**，不抛异常（2026-11-13 改）。原实现
        ``raise KeyError("未登记因子")``，而写入方是**全库审计**——审计对象取自
        面板目录 / 索引，天然包含已退登记的因子。于是「退过任何因子的库」跑
        ``dup_audit --apply`` 必崩，这也正是它一直挂不进重建链的直接原因。
        跳过时一定打印数量（静默跳过正是 2026-09 那次"912 个因子标了
        dup_checked=True 其实没查"的老毛病，不可复发）。
        """
        if not mapping:
            return 0
        reg = self._load_registry()
        known = set(reg["name"])
        ghost = [n for n in mapping if n not in known]
        if ghost:
            log.info("回填跳过 %d 个未登记因子（多半已退登记）：%s",
                     len(ghost), sorted(ghost)[:8])
        for name, metrics in mapping.items():
            m = reg["name"] == name
            if not m.any():
                continue
            for k, v in metrics.items():
                if k not in reg.columns:
                    reg[k] = pd.NA
                # 全 NaN 的数值列（例如还没有任何 evaluate 过）默认是 float64，
                # 直接塞 str/bool 会抛 LossySetitemError；先升到 object 再写。
                if isinstance(v, (str, bool)) and reg[k].dtype != object:
                    reg[k] = reg[k].astype(object)
                reg.loc[m, k] = v
        self._save_registry(reg)
        return len(mapping)

    def _upsert_row(self, row: dict) -> None:
        reg = self._load_registry()
        reg = reg[reg["name"] != row["name"]]  # 覆盖同名
        new_df = pd.DataFrame([row])
        reg = new_df if reg.empty else pd.concat([reg, new_df], ignore_index=True)
        self._save_registry(reg)

    def _as_unshifted(self, returns_panel: pd.DataFrame) -> pd.DataFrame:
        """前视面板（第 i 行 = i→i+1）→ 引擎口径（第 i 行 = i-1→i）。

        2026-11-21 口径修复的核。IC 用前视面板（t 信号 vs t→t+1 收益），但引擎
        「先结算后换仓」在 shift(-1) 面板下等效 **T+1 收盘执行**——调仓日 t 的
        新权重从 t+1 才开始赚 t+1→t+2，与 IC 的时点错一天：月频慢信号影响小，
        分钟频快信号被系统性低估（当日实测 ``fd_net_support`` 的 ls_M：
        immediate +0.70 / 延迟 −0.27 / 含成本融券 −0.89），且 ``ic_mean`` 与
        ``sharpe_ls_M`` 同屏时回答的是两个执行假设下的问题。

        转换 = ``shift(1)``（逐位精确：前视第 i-1 行即未 shift 第 i 行；掩码已
        烘在值里随行整体平移）。入参若已是未 shift（首行 NaN、尾行有值——
        ``pct_change`` 指纹）则原样返回，两种口径都接。
        """
        last = returns_panel.iloc[-1].notna().mean()
        first = returns_panel.iloc[0].notna().mean()
        if last < 0.05 and first > 0.95:  # shift(-1) 前视指纹
            return returns_panel.shift(1)
        return returns_panel

    def _canonical_eval(self, panel, returns_panel, *, short_costs=None,
                        deleverage=False):
        """跑三套 canonical 配置，返回 (eval 列, 指标列, 最优 sharpe, 最优配置)。"""
        eval_cols: dict = {}
        metric_rows: dict = {}
        best_sharpe = -np.inf
        best_config = CANONICAL_CONFIGS[0].key
        # 2026-11-21 修复：回测喂**未 shift** 面板（IC 仍用前视面板，各守各的
        # 语义）。引擎在未 shift 口径下「结算后换仓」= 调仓日 t 收盘按信号 t
        # 换仓、新权重立即赚 t→t+1 —— 与 IC 时点一致。未 shift 面板天然通过
        # 引擎的 shift 指纹守卫，不再需要 check_convention=False。
        rp_bt = self._as_unshifted(returns_panel)
        # 超额基准 = 全A等权日收益（截面均值，NaN=停牌自动剔除），与
        # daily_returns 同为未 shift 标签。只对纯多（lo_*）算超额。
        bench = rp_bt.mean(axis=1, skipna=True)
        for cfg in CANONICAL_CONFIGS:
            bt = VectorBacktest(cfg.strategy(k=cfg.k), rebalance_freq=cfg.freq,
                                short_costs=short_costs, deleverage=deleverage)
            res = bt.run(panel, rp_bt)
            dret = res.daily_returns
            eval_cols[f"dret_{cfg.key}"] = dret
            eval_cols[f"equity_{cfg.key}"] = res.equity_curve
            # 换手序列（调仓日有值）：看板按时间区间重算区间换手要用
            eval_cols[f"turnover_{cfg.key}"] = res.turnover_series
            m = res.metrics()
            for mc in METRIC_COLS:
                if mc in m:
                    metric_rows[f"{mc}_{cfg.key}"] = m[mc]
            if cfg.key.startswith("lo"):
                me = res.metrics(benchmark_returns=bench)
                for ek in ("excess_return", "information_ratio", "excess_t_stat"):
                    if ek in me:
                        metric_rows[f"{ek}_{cfg.key}"] = me[ek]
            if m["sharpe"] > best_sharpe:
                best_sharpe = m["sharpe"]
                best_config = cfg.key
        return eval_cols, metric_rows, best_sharpe, best_config

    def _adjusted_close(self) -> pd.DataFrame | None:
        """复权收盘面板（未复权收盘 × 累积后复权因子）；缺因子文件时 None。

        2026-11-04 起作为库内收益口径。修之前用的是**未复权**收盘，除权日会产生
        假跌幅（拆股当天 −90% 这类）。实测影响很小但不是零：2018+ 全样本 1234 万
        格里 |Δ|>0.5pp 占 0.195%、均 |Δ| 1.6bp，对 6 个因子的 IC 影响 ≤0.0004
        ——是**卫生问题**，不是结论问题，但没有理由保留。

        同时缓存后复权因子面板（``self._bwd_cache``），可交易掩码要用它把复权价
        还原成未复权价才能跟涨跌停价比较。
        """
        if getattr(self, "_adj_ready", False):
            return self._adj_cache
        from config import Config

        root = Path(str(Config.cache()["root"]))
        ck = str(root)
        if ck in _ADJ_CACHE:
            adj, bwd = _ADJ_CACHE[ck]
            self._adj_cache, self._bwd_cache = adj, bwd
            self._adj_ready = True
            return adj
        bwd_f = root / "backward_factor.parquet"
        if not bwd_f.exists():
            log.warning("缺 backward_factor.parquet，收益回退未复权收盘")
            self._adj_cache = None
            self._bwd_cache = None
            self._adj_ready = True
            return None
        try:
            raw = pd.read_parquet(root / "daily_all_a.parquet", columns=["close"])["close"]
            raw = raw.unstack()
            raw.index = pd.to_datetime(raw.index).normalize()
            bwd = pd.read_parquet(bwd_f)
        except Exception as exc:  # noqa: BLE001
            log.warning("复权数据读取失败，收益回退未复权收盘：%s", exc)
            self._adj_cache = None
            self._bwd_cache = None
            self._adj_ready = True
            return None
        cols = raw.columns.intersection(bwd.columns)
        if len(cols) < 100:
            log.warning("复权因子与日线股票交集过小（%d），回退未复权", len(cols))
            self._adj_cache = None
            self._bwd_cache = None
            self._adj_ready = True
            return None
        bwd = bwd.reindex(index=raw.index, columns=cols).ffill()
        adj = raw[cols] * bwd
        self._adj_cache = adj
        self._bwd_cache = bwd
        self._adj_ready = True
        _ADJ_CACHE[ck] = (adj, bwd)
        return adj

    def tradable_masks(
        self, execution_lag: int = 0,
    ) -> tuple[pd.DataFrame, pd.DataFrame] | None:
        """**有方向**的可交易掩码 ``(buyable, sellable)``——回测执行约束用。

        ``buyable=False`` 表示当日买不进（收盘封涨停/停牌/ST），
        ``sellable=False`` 表示当日卖不出（收盘封跌停/停牌/ST）。
        引擎按方向做单边约束（不可买不加仓、不可卖不减仓），**不得**把
        不可交易写成目标权重 0（那等于强制平仓）。

        ``execution_lag`` 与 :meth:`tradable_mask` 同义：库内收益面板是
        ``close.pct_change().shift(-1)``，建仓发生在 T 日收盘 ⇒ 默认 0。
        实例内按 ``(cache_root, lag)`` 缓存。
        """
        adj = self._adjusted_close()
        if adj is None:
            return None
        from config import Config

        key = f"{Config.cache()['root']}|dir|{execution_lag}"
        if key in _MASK_CACHE:
            return _MASK_CACHE[key]
        try:
            from data.tradability import build_tradable_masks

            masks = build_tradable_masks(
                adj, bwd=getattr(self, "_bwd_cache", None),
                execution_lag=execution_lag)
        except Exception as exc:  # noqa: BLE001
            log.warning("方向可交易掩码构建失败，按全可交易处理：%s", exc)
            masks = None
        _MASK_CACHE[key] = masks
        return masks

    def tradable_mask(self, execution_lag: int = 0) -> pd.DataFrame | None:
        """可交易性掩码（bool 宽表，True=该日可进入组合）；不可用返回 None。

        ``execution_lag`` 必须与**成交日**一致：库内收益面板是
        ``close.pct_change().shift(-1)``，第 T 行 = T→T+1 收益 ⇒ 建仓发生在
        **T 日收盘**，故取 ``execution_lag=0``（T 日状态）。

        ``data/tradability.py`` 的 🚨 段记过这个坑：掩码取样日与成交日错配时，
        过剔与漏剔方向相反、净效应在月频是噪声、周频 4/4 一致为正（+3.76pp）。
        默认值从 1 改成 0 是**为了与库内收益口径自洽**，不是随手改的。

        实例内按 lag 缓存（建一次约 16 s / 2851×5822）。
        """
        adj = self._adjusted_close()
        if adj is None:
            return None
        from config import Config

        key = f"{Config.cache()['root']}|{execution_lag}"
        if key in _MASK_CACHE:
            return _MASK_CACHE[key]
        try:
            from data.tradability import build_tradable_mask

            mask = build_tradable_mask(adj, bwd=getattr(self, "_bwd_cache", None),
                                       execution_lag=execution_lag)
        except Exception as exc:  # noqa: BLE001
            log.warning("可交易掩码构建失败，按全可交易处理：%s", exc)
            mask = None
        _MASK_CACHE[key] = mask
        return mask

    def default_returns_panel(self) -> pd.DataFrame:
        """缓存日线现算的 1 日远期收益面板（``close.pct_change().shift(-1)``）。

        2026-11-04 起用**复权**收盘（``_adjusted_close``），缺复权文件时回退
        未复权并在日志里告警。据此保证库内所有因子的 IC 与 canonical 回测
        用的是同一张收益面板。

        实例内缓存，回填脚本每个 worker 只读一次盘。
        """
        cached = getattr(self, "_rp_cache", None)
        if cached is not None:
            return cached
        from config import Config

        rk = str(Config.cache()["root"])
        if rk in _RP_CACHE:
            self._rp_cache = _RP_CACHE[rk]
            # 口径标记必须跟着面板走：缓存命中时不经过 _adjusted_close()，
            # 靠 self._adj_cache 判断会误报成未复权（2026-11-04 实测踩到，
            # 表现为"每个复用进程的第一个因子"口径标错）。
            self._ret_basis = _RP_BASIS.get(rk, "close_pct_v1")
            return self._rp_cache
        adj = self._adjusted_close()
        if adj is not None:
            self._rp_cache = adj.pct_change(fill_method=None).shift(-1)
            _RP_CACHE[rk] = self._rp_cache
            _RP_BASIS[rk] = "adj_close_pct_v1"
            self._ret_basis = "adj_close_pct_v1"
            return self._rp_cache
        from config import Config

        root = Path(str(Config.cache()["root"]))
        close = pd.read_parquet(root / "daily_all_a.parquet", columns=["close"])
        wide = close["close"].unstack()
        wide.index = pd.to_datetime(wide.index).normalize()
        self._rp_cache = wide.pct_change(fill_method=None).shift(-1)
        self._ret_basis = "close_pct_v1"
        return self._rp_cache

    # ------------------------------------------------------------------
    # 价格 / 基准：看板与库评估共用的唯一价格源（2026-11-19 统一）
    # ------------------------------------------------------------------
    def adjusted_close_panel(self) -> pd.DataFrame | None:
        """复权收盘宽表——库内 IC / canonical 回测 / 看板共用的唯一价格源。"""
        return self._adjusted_close()

    def adjusted_open_panel(self) -> pd.DataFrame | None:
        """复权开盘宽表（与收盘同一份后复权因子，供 T+1 开盘执行口径）。"""
        return self._adjusted_price("open")

    def _adjusted_price(self, field: str) -> pd.DataFrame | None:
        """未复权 ``field`` × 累积后复权因子；缺文件时返回 None。

        与 :meth:`_adjusted_close` 同源（同一个 ``backward_factor.parquet``），
        区别只是取的原始列不同。看板原先从 ``reports/alla_rolling/_base/``
        快照读复权价，快照过期时净值与 registry 指标漂移；统一改读这里后，
        "库的数字"和"看板的数字"不再有两份价格。
        """
        from config import Config

        root = Path(str(Config.cache()["root"]))
        key = (str(root), field)
        if key in _PX_CACHE:
            return _PX_CACHE[key]
        if self._adjusted_close() is None:      # 顺带确保 _bwd_cache 已就绪
            return None
        try:
            raw = pd.read_parquet(root / "daily_all_a.parquet",
                                  columns=[field])[field].unstack()
            raw.index = pd.to_datetime(raw.index).normalize()
        except Exception as exc:  # noqa: BLE001
            log.warning("复权 %s 读取失败：%s", field, exc)
            return None
        bwd = self._bwd_cache
        cols = raw.columns.intersection(bwd.columns)
        if len(cols) < 100:
            log.warning("复权 %s 与后复权因子交集过小（%d）", field, len(cols))
            return None
        bwd = bwd.reindex(index=raw.index, columns=cols).ffill()
        adj = raw[cols] * bwd
        _PX_CACHE[key] = adj
        return adj

    def benchmark_eqw_returns(self, *, forward: bool = True) -> pd.Series:
        """全A等权日收益（基准），与库内收益面板同一价格源。

        ``forward=True``：与 :meth:`default_returns_panel` 对齐（T 行 = T→T+1），
        供超额/IR 这类与策略日收益逐日对齐的指标使用。
        ``forward=False``：价格指数口径（T 行 = T-1→T），供看板画基准净值。

        注意与 ``_base/bench_eqw.parquet`` 的差别：那边是独立现算的
        ``close_adj.pct_change().mean(axis=1)``，价格源同为 backward_factor，
        但快照时点可能落后；统一后基准净值随库一起更新。
        """
        b = self.default_returns_panel().mean(axis=1, skipna=True)
        return b if forward else b.shift(1)

    def _ret_basis_for(self, returns_panel: pd.DataFrame | None) -> str:
        """判定本次评估用的收益口径——**逐值核对过才敢写库标准口径**。

        2026-11-19 之前只要调用方自带 ``returns_panel`` 就硬写
        ``caller_supplied``，后果是晋升第 2 关 ``stale_caliber`` 对**全部**
        已评估因子亮红灯（库内 17 个有 eval 的因子无一例外），阶梯结构上
        不可达。而多数调用方只是把 ``adj_close.pct_change().shift(-1)`` 自己又
        算了一遍，与 :meth:`default_returns_panel` 逐值相同。

        现在：与库内默认收益抽样逐值比对，一致就继承库口径
        （``adj_close_pct_v1`` / ``close_pct_v1``）；**只有真的不同**才记
        ``caller_supplied``。该标记的含义随之收窄成「口径与库不同」。
        """
        if returns_panel is None:
            return getattr(self, "_ret_basis", "") or "close_pct_v1"
        try:
            dflt = self.default_returns_panel()
        except Exception as exc:  # noqa: BLE001
            log.warning("库内默认收益不可用（%s），收益口径记 caller_supplied", exc)
            return "caller_supplied"
        if returns_panels_equal(returns_panel, dflt):
            return getattr(self, "_ret_basis", "") or "close_pct_v1"
        return "caller_supplied"

    def contract_violations(self) -> list[dict]:
        """因子库**契约**检查：把"什么算一个合格的库"变成可执行断言。

        两条规则（2026-11-02 与两段式入库同时建立；原规则 1 的 maturity 检查
        随晋升系统 2026-11-22 退役删除）：

        1. ``eval_status == "evaluated"`` ⇒ eval 文件在盘上且 canonical 夏普
           至少一套有限（防止"标了已评估但指标是 NaN"的半写态）。
        2. ``eval_status == "ingested"`` ⇒ canonical 指标必须全为空
           （防止只登记却残留旧回测数字，造成"看起来评估过"）。

        Returns:
            违规清单 ``[{"name", "rule", "detail"}, ...]``；空列表 = 合规。
        """
        reg = self._load_registry()
        bad: list[dict] = []
        metric_cols = [f"{m}_{c.key}" for c in CANONICAL_CONFIGS for m in METRIC_COLS]
        for _, r in reg.iterrows():
            name = r["name"]
            status = str(r.get("eval_status") or "").strip()
            evaluated = str(r.get("evaluated_at") or "").strip()
            evaluated = evaluated not in ("", "nan", "None")

            if evaluated:
                p = self._resolve_eval_path(r) or (self.evals_dir / f"{name_slug(name)}.parquet")
                if not Path(p).exists():
                    bad.append({"name": name, "rule": "eval_file_missing",
                                "detail": str(p)})
            if status == "evaluated":
                # 判据是"至少一套 canonical 留下可用夏普"，不是死盯 ls_M：
                # 个别因子月频多空退化（调仓日截面不足 / 零换手），sharpe_ls_M
                # 为 NaN 但 ls_W、lo_M 正常，best_sharpe 有值——那仍是已评估。
                if not _finite(r.get("sharpe_ls_M")) and not _finite(r.get("best_sharpe")):
                    bad.append({"name": name, "rule": "evaluated_but_nan",
                                "detail": "三套 canonical 夏普全空"})
            elif status == "ingested":
                leaked = [c for c in metric_cols if _finite(r.get(c))]
                if leaked:
                    bad.append({"name": name, "rule": "ingested_with_metrics",
                                "detail": ",".join(leaked[:3])})

        return bad

    # ---- 成熟度评定（晋升 / 降级） ----
    def register(
        self,
        name: str,
        panel: pd.DataFrame,
        returns_panel: pd.DataFrame | None = None,
        kind: str = "raw",
        formula: str | None = None,
        parents: list[str] | None = None,
        source: str = "",
        ic_method: str = "spearman",
        short_costs: ShortCostModel | None = None,
        deleverage: bool = False,
        family: str = "",
        frequency: str = "",
        maturity: str = "experimental",
        note: str = "",
        check_dup: bool = True,
        dup_corr: float = 0.7,
        reject_dup: bool = True,
        dup_include_builder_rows: bool = False,
        write_panel: bool = True,
    ) -> dict:
        """完整登记 = :meth:`ingest` + :meth:`evaluate`（**兼容入口**，行为不变）。

        保留它是因为有 900+ 处调用点，且"我要一个能跑回测的因子"仍是最常见
        诉求。只想入库、暂不评估的批量场景走 :meth:`ingest`。

        参数含义见两个被调方法；``ic_method`` 只影响 ingest，``short_costs``
        与 ``deleverage`` 只影响 evaluate。

        ``write_panel=False``（2026-11-12 新增）用于**调用方已按 builder 惯例
        写好 ``panels/<name>.parquet``** 的场景：跳过 ``panels/<slug>.parquet``
        落盘，避免同一份 58MB 面板在库里存两份，也让中性化 / ic 融合这些按
        原名找文件的 builder 侧工具能直接命中。

        ``returns_panel=None``（2026-11-19 起）表示**走库标准收益**
        （:meth:`default_returns_panel`，复权收盘 1 日远期）。新脚本不要再
        自己 ``pct_change``：自带面板只有在与库内默认值逐值一致时才会被认成
        ``adj_close_pct_v1``，否则记 ``caller_supplied`` 并卡住晋升。
        """
        rp = returns_panel if returns_panel is not None else self.default_returns_panel()
        row = self.ingest(
            name, panel, rp, kind=kind, formula=formula, parents=parents,
            source=source, ic_method=ic_method, family=family, frequency=frequency,
            maturity=maturity, note=note, check_dup=check_dup, dup_corr=dup_corr,
            reject_dup=reject_dup, write_panel=write_panel,
            dup_include_builder_rows=dup_include_builder_rows, persist=True)
        upd = self.evaluate(name, rp, panel=panel,
                            short_costs=short_costs, deleverage=deleverage,
                            persist=True)
        row.update(upd)
        self._upsert_row(row)
        log.info("因子入库: %s (kind=%s, IC=%+.4f, best_sharpe=%.3f @%s)",
                 name, kind, row["ic_mean"], row["best_sharpe"], row["best_config"])
        return row

    def upsert_rows(self, rows: list[dict], *, source: str = "", family: str = "",
                    kind: str = "raw", maturity: str = "experimental",
                    frequency: str = "", set_name: str = "", set_group: str = "",
                    fill_missing_only: bool = True) -> dict:
        """批量**轻量登记**：把已有统计行并入 registry，不重算任何指标。

        这是 builder 通道（``scripts/builders/common.py`` 的 ``merge_outputs``）
        的唯一写入口——替代此前"``pd.read_csv`` → concat → ``to_csv``"的直写。
        直写绕过库入口的后果在 2026-09-12 暴露：all_a 的 912 个因子
        ``source`` / ``family`` / ``kind`` 全空，库 API 按这些字段筛选时
        完全看不到它们（``select_stocks --all-raw``、``list_all(kind=)``、
        ``extend_factor_library`` 的因子集路由全部漏掉这一批）。

        与 :meth:`register` 的分工：``register`` 是完整登记（IC 序列 + 3 组
        canonical 回测 + panel/eval 双落盘，实测约 53.7 s/因子）；本方法是
        轻量登记，**只写 registry 行**，用于几百个候选因子的批量入库。

        Args:
            rows: 逐因子统计行（至少含 ``name``）。
            source: 本批来源标注，形如 ``alpha101:builders:all_a_2018_2026``
                （用 :func:`source_for` 生成，前缀必须是因子集名——见该函数
                关于路由键的说明）。
            family: 本批因子族（受控词表，见 :data:`FAMILY_WHITELIST`）。
            kind: raw / composite。
            maturity: experimental / oos_verified / active / retired。
            frequency: 日频 / 周频 / 月频 / 日内。
            set_name: 因子集名（alpha101/evt/moneyflow…），写入 ``set`` 列。
            set_group: 来源分组（7 组之一），写入 ``set_group`` 列；缺省按
                ``set_name`` 查 :data:`SET_TO_GROUP` 推出。
            fill_missing_only: True（默认）时**只有** :data:`STAT_COLUMNS`
                （计算型统计）允许用新值覆盖旧值，其余列只补空缺——builder
                重跑不该把人工补过的标签冲掉。False 时本批带来的所有列都以
                新值优先（:data:`TAG_COLUMNS` 仍旧值优先）。**两种模式都是
                "非空才写"**：空值永远不会清空已有字段。

        Returns:
            dict: ``{"before": n, "after": m, "added": a, "updated": u}``。
        """
        if not rows:
            return {"before": 0, "after": 0, "added": 0, "updated": 0}
        family, frequency, maturity = normalize_tags(
            family=family, frequency=frequency, maturity=maturity,
            where="upsert_rows")
        source = (source or "").strip()
        if source:
            prefix = source.split(":")[0]
            if prefix not in SOURCE_PREFIXES:
                log.warning("upsert_rows: source 前缀 %r 不在 SOURCE_PREFIXES: %s",
                            prefix, source)
        else:
            log.warning("upsert_rows: source 为空——extend_factor_library 用 "
                        "source.split(':')[0] 路由因子集，空来源等于这批因子进不了"
                        "「延长数据集」；请在调用处显式传入")

        new_df = pd.DataFrame(rows)
        if "name" not in new_df.columns:
            raise ValueError("upsert_rows: rows 缺少 name 列")
        # 🚨 批内同名去重（2026-10-27）。rows 多来自追加式 jsonl（见
        # ``scripts.builders.common.read_stats``）：同一因子重跑几次就有几行。
        # 下面的 ``new_only`` 分支只排除"库里已有的"，**不排除批内重复** ⇒ 首次
        # 入库就把 2~3 行同名原样写进 registry（实测 all_a 1112 行 / 950 唯一，
        # ``added`` 也虚报）。这里按 keep="last" 收敛（追加顺序 = 运行顺序）。
        if new_df["name"].duplicated().any():
            n_dup = int(new_df["name"].duplicated().sum())
            log.warning("upsert_rows: 批内 %d 行同名重复，按最后一次统计收敛"
                        "（来源 jsonl 追加写，见 read_stats）", n_dup)
            new_df = new_df.drop_duplicates(subset="name", keep="last")

        reg = self._load_registry()
        before = len(reg)
        known = set(reg["name"])

        batch = {"source": source, "family": family, "kind": kind,
                 "maturity": maturity, "frequency": frequency, "set": set_name,
                 "set_group": set_group or group_for_set(set_name)}
        for col, val in batch.items():
            if not val:
                continue
            if col not in new_df.columns:
                new_df[col] = val
            else:
                new_df[col] = new_df[col].astype(object)
                blank = new_df[col].isna() | (new_df[col].astype(str).str.strip() == "")
                new_df.loc[blank, col] = val

        # 🔑 轻量登记档 = 明确的状态，不是"字段全空"（2026-11-19 统一）。
        #
        # 本通道只接收 builder 自算的汇总统计，不跑逐日 IC / canonical 回测，
        # 所以状态固定写 ``ingested``；``backfill_library_metrics`` 补齐评估后
        # 由 :meth:`evaluate` 翻成 ``evaluated``。两条入库通道从此写同一套
        # 状态字段，下游（晋升 / 监控 / 看板）不必再靠"列是否为空"猜证据等级。
        #
        # ``ret_basis`` 与 evaluate 同源（复权收盘 1 日远期）；``mask_basis``
        # 留空是**真实差异**——批量 IC 不套可交易掩码，不冒充已套。
        #
        # ``eval_status`` 在 STAT_COLUMNS 里（新值胜出），所以**已评估过的
        # 行不能重写回 ingested**：这里只给空缺 + 未评估的行打标记。
        if "eval_status" in reg.columns:
            done = set(reg.loc[reg["eval_status"].notna()
                               & (reg["eval_status"].astype(str).str.strip()
                                  == "evaluated"), "name"])
        else:
            done = set()
        status = {"eval_status": "ingested", "ret_basis": "adj_close_pct_v1"}
        for col, val in status.items():
            if col not in new_df.columns:
                new_df[col] = val
                if col == "eval_status" and done:
                    new_df.loc[new_df["name"].isin(done), col] = np.nan
            else:
                new_df[col] = new_df[col].astype(object)
                blank = (new_df[col].isna()
                         | (new_df[col].astype(str).str.strip() == ""))
                if col == "eval_status" and done:
                    blank &= ~new_df["name"].isin(done)
                new_df.loc[blank, col] = val
        for col, val in (("evaluated_at", ""), ("mask_basis", ""),
                         ("panel_path", "")):
            if col not in new_df.columns:
                new_df[col] = val
        # builder 面板落在 panels/<name>.parquet：显式登记后
        # _resolve_panel_path 走快路径，不必每次猜文件名。
        blank_pp = (new_df["panel_path"].isna()
                    | (new_df["panel_path"].astype(str).str.strip() == ""))
        for pos in new_df.index[blank_pp]:
            fb = self.panels_dir / f"{new_df.at[pos, 'name']}.parquet"
            if fb.exists():
                new_df.at[pos, "panel_path"] = str(fb)

        # 🚨 退登记台账过滤（2026-11-13）。
        #
        # 为什么必须有这一步：本方法**只增不减**，而 06:00 重建链的
        # ``scripts.builders.common.merge_outputs`` 正是走它。退登记只从
        # ``registry.csv`` 删行，``factor_stats_*.jsonl`` 里的统计行**不动**
        # ⇒ 下一次重建就把退掉的因子原样写回来。实测：38 个台账名字**全部**
        # 仍出现在 stats jsonl 里，只是 13:40 退完还没跑过重建，所以交集暂时为 0。
        # 不挡就是「今天退 21 个、明早 06:00 变回 962」。
        #
        # 语义选择：**跳过**而不是报错、也不是静默删除——
        # - 报错会让整条重建链中断（而重建链每天自动跑）；
        # - 静默删除连自己也看不见，违反「覆盖面一定要打印」的既有教训；
        # - 跳过 + 计数 + 日志，重建可继续，账面上看得见被挡了多少。
        #
        # ``maturity == "retired"`` 的老写法（只打标签不删行）不在本过滤范围内：
        # 它在 registry 里本就该存在，只是状态是 retired。
        #
        # 🔑 为什么只挡 upsert_rows、不挡 ingest/register：后两者是**主动入库**
        # （调用方明确要登记这一个因子），重新登记是有意的；本方法是**批量重建
        # 的被动通道**，调用方并不"想要"这些因子，只是 stats 文件里还留着它们。
        # 把过滤加在 ingest 上会让「退错了要恢复」这件事变得不可能。
        _blocked = self._retired_names() & set(new_df["name"])
        if _blocked:
            new_df = new_df[~new_df["name"].isin(_blocked)]
            log.info("轻量登记：%d 个因子在退登记台账里，跳过不写回（防复活）：%s",
                     len(_blocked), sorted(_blocked)[:8])
            if new_df.empty:
                return {"before": before, "after": before, "added": 0,
                        "updated": 0, "blocked": len(_blocked)}

        n_add = int((~new_df["name"].isin(known)).sum())
        dup = reg["name"].isin(new_df["name"])
        keep = reg[~dup]
        n_refresh = 0
        if dup.any():
            # 已有行：**按列分组合并**（2026-10-27 重写，见 STAT_COLUMNS）。
            #   - 统计列：非空新值胜出 —— 重跑重算过就必须刷新。
            #   - 标签列：fill_missing_only=True 时旧值优先（保住人工标签），
            #     False 时非空新值胜出（builder 明确要求整批覆盖）。
            # 两种模式都是「非空才写」：空值不再清空任何已有字段。此前
            # False 分支走 concat 整行替换，stats 行没有的列（source /
            # formula / created_at…）会被洗成 NaN，这正是 holder_dyn 只敢用
            # 一次性脚本外科回填的原因。
            old = (reg[dup].set_index("name")
                   .replace(r"^\s*$", np.nan, regex=True))
            # 空串一律视同缺失：否则 ``stats`` 里的 "" 会盖掉旧值（写回 CSV
            # 又变成空，等于把统计抹掉一格），且刷新计数会把 ""↔NaN 当成变化
            add = (new_df.set_index("name").reindex(old.index)
                   .replace(r"^\s*$", np.nan, regex=True))
            # 旧值优先打底（= 只补空缺）
            upd = old.combine_first(add)
            refresh = [c for c in add.columns if c in STAT_COLUMNS]
            if not fill_missing_only:
                # 显式覆盖：本批带了的列全部以新值优先（仍不动空值）。
                # 但 :data:`TAG_COLUMNS`（set_tag 可人工改的列）始终旧值优先——
                # builder 重跑不能把人工分类冲掉。
                refresh = [c for c in add.columns if c not in TAG_COLUMNS]
            if refresh:
                new_wins = add[refresh].combine_first(old.reindex(columns=refresh))
                # 计数：真正发生变化的单元格（浮点容差，避免 repr 抖动误计）
                n_refresh = int(_count_changed(old.reindex(columns=refresh),
                                               new_wins))
                upd[refresh] = new_wins
            upd = upd.reset_index()
            # 2026-09-22 修：混合批次（新+已有）时 upd 只覆盖交集，
            # 纯新增行会被 keep 过滤后静默丢失——必须显式并回
            new_only = new_df[~new_df["name"].isin(known)]
            out = pd.concat([keep, upd, new_only], ignore_index=True)
        else:
            out = pd.concat([keep, new_df], ignore_index=True)
        self._save_registry(out)
        log.info("轻量登记: %d -> %d 因子（新增 %d, 更新 %d, 统计刷新 %d 格）",
                 before, len(out), n_add, int(dup.sum()), n_refresh)
        return {"before": before, "after": len(out), "added": n_add,
                "updated": int(dup.sum()), "blocked": len(_blocked)}

    def _retired_names(self) -> set[str]:
        """退登记台账里的因子名（``registry_retired.csv``）。

        读不到就返回空集：台账缺失属于「还没退过任何因子」，不该让重建链中断。
        ⚠️ 但**存在却读失败**（编码/列名坏）必须炸——那会让过滤静默失效，
        退掉的因子被悄悄复活，而这正是本方法要防的事。
        """
        p = self._registry_path.with_name("registry_retired.csv")
        if not p.exists():
            return set()
        try:
            led = pd.read_csv(p)
        except Exception as e:  # noqa: BLE001
            raise RuntimeError(
                f"退登记台账存在但读取失败：{p}（{type(e).__name__}: {e}）。"
                "继续 upsert 会静默复活已退因子，故拒绝写入。") from e
        if "name" not in led.columns:
            raise RuntimeError(
                f"退登记台账缺 name 列：{p}（有 {list(led.columns)}）。"
                "继续 upsert 会静默复活已退因子，故拒绝写入。")
        return set(led["name"].dropna().astype(str))

    # ---- 查询 ----
    def has(self, name: str) -> bool:
        reg = self._load_registry()
        return name in set(reg["name"])

    def list_all(self, kind: str | None = None, family: str | None = None,
                 maturity: str | None = None) -> pd.DataFrame:
        reg = self._load_registry()
        if kind is not None:
            reg = reg[reg["kind"] == kind]
        if family is not None:
            fam = reg.get("family", pd.Series("", index=reg.index)).fillna("")
            reg = reg[fam == family]
        if maturity is not None:
            mat = reg.get("maturity", pd.Series("", index=reg.index)).fillna("")
            reg = reg[mat == maturity]
        return reg

    def list_composites(self) -> pd.DataFrame:
        return self.list_all(kind="composite")

    # ---- 面板/评估路径解析（兼容两条入库通道） ----
    @staticmethod
    def _is_blank(v) -> bool:
        """registry 里的空路径：NaN / None / "" / 字符串化的 "nan"。"""
        if v is None:
            return True
        if isinstance(v, float) and np.isnan(v):
            return True
        return str(v).strip().lower() in ("", "nan", "none")

    def _resolve_panel_path(self, row) -> Path | None:
        """解析该行的因子面板路径，两条入库通道都能命中。

        优先 registry 的 ``panel_path``（``register()`` 写
        ``panels/<md5>.parquet``）；为空或文件缺失时回退
        ``panels/<name>.parquet``——``merge_outputs()`` 的落盘口径
        （全A builder 批量入库只落原名文件、从不写 ``panel_path``）。
        两者都不存在返回 None，不抛异常。

        历史教训（2026-09-12）：此前直接 ``Path(hit.iloc[0]["panel_path"])``，
        扁平行该列为 NaN，``Path(nan)`` 抛 ``TypeError``，导致 912 个因子
        在库 API 上整片不可用。
        """
        v = row.get("panel_path") if hasattr(row, "get") else None
        if not self._is_blank(v):
            p = Path(str(v))
            if p.exists():
                return p
        fb = self.panels_dir / f"{row['name']}.parquet"
        return fb if fb.exists() else None

    def _resolve_eval_path(self, row) -> Path | None:
        """同 :meth:`_resolve_panel_path`，作用于 ``evals/``。

        builder 批量入库不产 eval，故这批因子返回 None（是缺数据，不是异常）。
        """
        v = row.get("eval_path") if hasattr(row, "get") else None
        if not self._is_blank(v):
            p = Path(str(v))
            if p.exists():
                return p
        fb = self.evals_dir / f"{row['name']}.parquet"
        return fb if fb.exists() else None

    def get_panel(self, name: str) -> pd.DataFrame | None:
        reg = self._load_registry()
        hit = reg[reg["name"] == name]
        if hit.empty:
            return None
        p = self._resolve_panel_path(hit.iloc[0])
        return pd.read_parquet(p) if p is not None else None

    def _load_eval(self, name: str) -> pd.DataFrame | None:
        reg = self._load_registry()
        hit = reg[reg["name"] == name]
        if hit.empty:
            return None
        p = self._resolve_eval_path(hit.iloc[0])
        return pd.read_parquet(p) if p is not None else None

    def delete(self, name: str) -> bool:
        reg = self._load_registry()
        hit = reg[reg["name"] == name]
        if hit.empty:
            return False
        r = hit.iloc[0]
        # 用解析器取路径：扁平行 panel_path/eval_path 为 NaN，`Path(nan)` 抛
        # TypeError，而 `if p` 对 NaN 恰为真——两处都得绕开（2026-09-12 修）。
        for p in (self._resolve_panel_path(r), self._resolve_eval_path(r)):
            if p is not None:
                try:
                    p.unlink(missing_ok=True)
                except OSError:
                    # 文件可能被占用/沙箱回收站不可用：保留文件，仅从 registry 移除
                    log.warning("因子文件删除失败（保留文件）: %s", p)
        reg = reg[reg["name"] != name]
        self._save_registry(reg)
        log.info("已删除因子: %s", name)
        return True

    # ---- 血缘 ----
    def lineage(self, name: str) -> list:
        """返回该因子的父因子链（复合因子才有）。"""
        reg = self._load_registry()
        hit = reg[reg["name"] == name]
        if hit.empty:
            return []
        parents = hit.iloc[0].get("parents", "")
        return [p for p in str(parents).split("|") if p]

    def set_tag(self, name: str, family: str | None = None, frequency: str | None = None,
                maturity: str | None = None, note: str | None = None,
                source: str | None = None, set_name: str | None = None,
                set_group: str | None = None) -> bool:
        """给因子补打/更新标签（不重算任何指标）。

        ``source`` 也走这里补写：批量入库（``merge_outputs()``）的因子从未经过
        ``register()``，source 为空、又没有别的回填入口——只补 family/frequency
        却留着 source 空着，等于"来源管理"没做。
        """
        # 补标签同样过受控词表；None 表示"不动这一列"，不能被规范化成空串，
        # 否则会把已有值洗掉。
        if any(v is not None for v in (family, frequency, maturity)):
            _f, _fq, _m = normalize_tags(
                family=family or "", frequency=frequency or "", maturity=maturity or "",
                where=f"set_tag({name})")
            family = _f if family is not None else None
            frequency = _fq if frequency is not None else None
            maturity = _m if maturity is not None else None
        reg = self._load_registry()
        hit = reg["name"] == name
        if not hit.any():
            return False
        for col, val in (("family", family), ("frequency", frequency),
                         ("maturity", maturity), ("note", note), ("source", source),
                         ("set", set_name), ("set_group", set_group)):
            if val is not None:
                if col not in reg.columns:
                    reg[col] = ""
                reg[col] = reg[col].astype(object)  # 字符串写入避免 float64 dtype 冲突
                reg.loc[hit, col] = val
        self._save_registry(reg)
        log.info("已更新标签: %s", name)
        return True
