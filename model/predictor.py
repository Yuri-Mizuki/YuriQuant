"""截面预测器 —— 模型层 ③ Predictor。

把 N 个因子面板（特征）压成 1 个 date×code 预测面板的可学习函数：

    fit(features: {name: 面板}, labels: 面板) -> self
    predict(features: {name: 面板}) -> date×code 预测面板（已截面标准化）

- ``RidgePredictor``：线性基线（闭式解，无三方依赖；any-NaN 行剔除，
  训练段统计量标准化——纪律与 ``model.stacking.synthesize_stacking`` 一致）
- ``LGBMPredictor``：LightGBM 回归（原生容忍 NaN 特征；排序目标由
  LabelBuilder 的 rank/zscore 标签实现，与 rank IC 评价口径对齐）
- ``TabICLPredictor``：TabICL 表格基础模型（in-context learning，零显式
  训练；context 截最近 ``max_context_samples`` 样本，预测时分块 forward）
- ``TabPFNPredictor``：TabPFN v3 表格基础模型（同 ICL 范式，context 上限
  1M 行 × 200 特征；权重走 HuggingFace，国内需 HF_ENDPOINT 镜像）

``fit_predict_oos``：一次性 OOS 面板（按交易日边界切折 + embargo purge，
复用统一切分调度器 ``factor.cv.make_folds``——stacking 防泄漏纪律的直接继承，支持切换
切分方法（``cv_method``），产出全区间 OOS 预测面板（首段训练区无预测，为 NaN）。

``rolling_oos``：生产 walk-forward 上线（test 段等分折、每折用折前全部历史
− embargo 隔离带训练），复用 ``factor.cv.forward_roll_folds`` 的唯一合法前推纪律。
"""
from __future__ import annotations

import logging
from typing import Any, Mapping

import numpy as np
import pandas as pd

from factor.cv import forward_roll_folds, make_folds
from factor.preprocessing import standardize_zscore

log = logging.getLogger(__name__)

__all__ = [
    "BasePredictor", "RidgePredictor", "LGBMPredictor", "LGBRankerPredictor",
    "TabICLPredictor", "TabPFNPredictor", "CausiloPredictor", "PREDICTORS",
    "fit_predict_oos", "rolling_oos", "grid_of",
]


# ---------------------------------------------------------------------------
# 网格与长矩阵（口径对齐 factor.synthesis.long_matrix：日期优先行序）
# ---------------------------------------------------------------------------
def grid_of(features: Mapping[str, pd.DataFrame],
            target: pd.DataFrame | None = None) -> tuple[pd.Index, pd.Index]:
    """所有特征面板（+可选目标面板）的 (date, code) 交集网格（公开 API：
    供同包特征/评估模块统一入口，私有名守卫（tests/guards/test_structure.py）强制）。"""
    if not features:
        raise ValueError("features 为空")
    idx = None
    cols = None
    for p in features.values():
        idx = p.index if idx is None else idx.intersection(p.index)
        cols = p.columns if cols is None else cols.intersection(p.columns)
    if target is not None:
        idx = idx.intersection(target.index)
        cols = cols.intersection(target.columns)
    if len(idx) == 0 or len(cols) == 0:
        raise ValueError("特征与目标无公共 (date, code) 网格")
    return idx, cols


#: 旧名（模块内历史调用沿用）；外部模块请用 :func:`grid_of`。
_grid = grid_of


def long_feature_matrix(features: Mapping[str, pd.DataFrame], names: list[str],
                 idx: pd.Index, cols: pd.Index) -> np.ndarray:
    """(n_obs, n_feat) 长矩阵，行序 = 日期优先（from_product 约定）。"""
    mats = [features[n].reindex(index=idx, columns=cols).values.ravel() for n in names]
    return np.column_stack(mats)


def _to_panel(values: np.ndarray, idx: pd.Index, cols: pd.Index) -> pd.DataFrame:
    return pd.DataFrame(values.reshape(len(idx), len(cols)), index=idx, columns=cols)


def _stratified_context_sample(
    X: np.ndarray, y: np.ndarray, dates: np.ndarray,
    max_samples: int, seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """按交易日分层抽取 ICL context（每日近似等额配额 + 固定 seed）。

    行序 = 日期优先。若直接 ``Xv[-N:]`` 截断，全A 单日约 5000 行 ⇒ 20k
    context 只覆盖最近 4 天，ICL 看不到横跨多月的截面规律。改为：先按
    交易日分组，每日配额 ``max(1, max_samples // n_days)``，每日随机取
    ``min(配额, 当日有效行数)``；总量不足时用未选行随机补齐；最后按原始
    行号升序返回，保持时间顺序。

    ``max_samples < n_days`` 时随机保留 ``max_samples`` 个交易日、每日 1 行。
    """
    n = len(y)
    if n == 0 or max_samples >= n:
        return X, y

    rng = np.random.default_rng(seed)
    _uniq, inv = np.unique(dates, return_inverse=True)
    counts = np.bincount(inv, minlength=len(_uniq))
    order = np.argsort(inv, kind="stable")
    bounds = np.concatenate(([0], np.cumsum(counts)))

    day_ids = np.arange(len(_uniq))
    if len(day_ids) > max_samples:
        day_ids = np.sort(rng.choice(day_ids, size=max_samples, replace=False))
    quota = max(1, max_samples // len(day_ids))

    used = np.zeros(n, dtype=bool)
    picked: list[np.ndarray] = []
    remaining = max_samples
    for j in day_ids:
        rows = order[bounds[j]:bounds[j + 1]]
        take = min(quota, len(rows), remaining)
        if take <= 0:
            continue
        sel = rows if take == len(rows) else rng.choice(rows, size=take, replace=False)
        picked.append(sel)
        used[sel] = True
        remaining -= take

    if remaining > 0:
        rest = np.flatnonzero(~used)
        extra = min(remaining, len(rest))
        if extra > 0:
            picked.append(rng.choice(rest, size=extra, replace=False))

    sel = np.sort(np.concatenate(picked)) if picked else np.array([], dtype=int)
    return X[sel], y[sel]


# ---------------------------------------------------------------------------
# 预测器
# ---------------------------------------------------------------------------
class BasePredictor:
    """截面预测器抽象基类：fit / predict 两段式。"""

    name = "base"

    def fit(self, features: Mapping[str, pd.DataFrame], labels: pd.DataFrame) -> "BasePredictor":
        raise NotImplementedError

    def predict(self, features: Mapping[str, pd.DataFrame]) -> pd.DataFrame:
        raise NotImplementedError

    def _check_features(self, features: Mapping[str, pd.DataFrame]) -> None:
        missing = [n for n in self.feature_names_ if n not in features]
        if missing:
            raise KeyError(f"predict 缺少训练时的特征: {missing}")


class RidgePredictor(BasePredictor):
    """线性 ridge 基线：闭式解 + 训练段统计量标准化 + any-NaN 行剔除。"""

    name = "ridge"

    def __init__(self, alpha: float = 1.0):
        self.alpha = alpha

    def fit(self, features: Mapping[str, pd.DataFrame], labels: pd.DataFrame) -> "RidgePredictor":
        idx, cols = _grid(features, labels)
        self.feature_names_ = sorted(features.keys())
        X = long_feature_matrix(features, self.feature_names_, idx, cols)
        y = labels.reindex(index=idx, columns=cols).values.ravel()

        # 标签 NaN 或全特征缺失的行剔除；单个稀疏特征（如龙虎榜/公告）NaN 按训练段
        # 均值填充（z=0 → 0 贡献），与 predict() 口径一致（2026-12-03 修：原 any-NaN
        # 剔除在含稀疏另类因子时把有效样本清零）。
        valid = ~np.isnan(y) & (~np.isnan(X)).any(axis=1)
        Xv, yv = X[valid], y[valid]
        if len(yv) < max(10, X.shape[1] + 5):
            raise ValueError(
                f"ridge 有效样本不足: {len(yv)} < {max(10, X.shape[1] + 5)}")

        with np.errstate(all="ignore"):
            mu = np.nanmean(Xv, axis=0)
            sd = np.nanstd(Xv, axis=0)
        mu = np.where(np.isfinite(mu), mu, 0.0)
        sd = np.where(np.isfinite(sd) & (sd > 0), sd, 1.0)
        Xs = np.nan_to_num((Xv - mu) / sd, nan=0.0, posinf=0.0, neginf=0.0)
        XtX = Xs.T @ Xs + self.alpha * np.eye(Xs.shape[1])
        beta, *_ = np.linalg.lstsq(XtX, Xs.T @ yv, rcond=None)

        self._mu, self._sd, self._beta = mu, sd, beta
        self.n_samples_ = int(len(yv))
        return self

    def predict(self, features: Mapping[str, pd.DataFrame]) -> pd.DataFrame:
        self._check_features(features)
        idx, cols = _grid(features)
        X = long_feature_matrix(features, self.feature_names_, idx, cols)
        # 缺失特征按截面均值（z=0 → 0 贡献），对齐 ICL「NaN 填 0 = 保守中性化」惯例。
        # 否则单个特征在数据洞期整体 NaN 会把整块预测变 NaN（2026-09-03 全A桩外发现）。
        Xz = (X - self._mu) / self._sd
        pred = np.nan_to_num(Xz, nan=0.0, posinf=0.0, neginf=0.0) @ self._beta
        return standardize_zscore(_to_panel(pred, idx, cols))


class LGBMPredictor(BasePredictor):
    """LightGBM 截面回归（内核超参与 ``synthesize_stacking_gbdt`` 一致）。"""

    name = "gbdt"

    def __init__(self, n_estimators: int | None = None,
                 learning_rate: float | None = None,
                 num_leaves: int | None = None, max_depth: int | None = None,
                 min_child_samples: int | None = None, n_jobs: int = -1,
                 seed: int | None = None):
        """缺省超参从 :data:`model.params.DEFAULT_MODEL_PARAMS["gbdt"]` 解析。

        2026-10-19 审计 P2：此前类默认值是 300/0.05/31/20/seed42，与生产固化的
        150/0.03/15/50/seed0 不同；不显式传参的调用方会静默训练成另一个模型。
        ``max_depth`` 不在 params 里，保留 6。
        """
        from model.params import DEFAULT_MODEL_PARAMS

        p = DEFAULT_MODEL_PARAMS["gbdt"]
        self.n_estimators = int(p["n_estimators"] if n_estimators is None
                                else n_estimators)
        self.learning_rate = float(p["learning_rate"] if learning_rate is None
                                   else learning_rate)
        self.num_leaves = int(p["num_leaves"] if num_leaves is None else num_leaves)
        self.max_depth = 6 if max_depth is None else max_depth
        self.min_child_samples = int(p["min_child_samples"]
                                     if min_child_samples is None
                                     else min_child_samples)
        self.n_jobs = n_jobs
        self.seed = int(p["seed"] if seed is None else seed)

    def fit(self, features: Mapping[str, pd.DataFrame], labels: pd.DataFrame) -> "LGBMPredictor":
        try:
            from lightgbm import LGBMRegressor
        except ImportError as e:
            raise ImportError("LGBMPredictor 需要 lightgbm：pip install lightgbm") from e

        idx, cols = _grid(features, labels)
        self.feature_names_ = sorted(features.keys())
        X = long_feature_matrix(features, self.feature_names_, idx, cols)
        y = labels.reindex(index=idx, columns=cols).values.ravel()

        # 标签 NaN 必须剔除；特征 NaN 保留（LightGBM 原生处理）
        valid = ~np.isnan(y)
        Xv, yv = X[valid], y[valid]
        if len(yv) < max(50, X.shape[1] * 5):
            raise ValueError(
                f"gbdt 有效样本不足: {len(yv)} < {max(50, X.shape[1] * 5)}")

        self._model = LGBMRegressor(
            n_estimators=self.n_estimators, learning_rate=self.learning_rate,
            num_leaves=self.num_leaves, max_depth=self.max_depth,
            min_child_samples=self.min_child_samples,
            n_jobs=self.n_jobs, random_state=self.seed, verbose=-1,
        )
        self._model.fit(Xv, yv)
        self.n_samples_ = int(len(yv))
        return self

    def predict(self, features: Mapping[str, pd.DataFrame]) -> pd.DataFrame:
        self._check_features(features)
        idx, cols = _grid(features)
        X = long_feature_matrix(features, self.feature_names_, idx, cols)
        pred = self._model.predict(X)
        return standardize_zscore(_to_panel(pred, idx, cols))

    def feature_importance(self, importance_type: str = "gain") -> pd.Series:
        """特征重要性（split=分裂次数 / gain=分裂增益），index=特征名降序。"""
        if importance_type not in ("split", "gain"):
            raise ValueError(f"importance_type 仅支持 split/gain，got {importance_type!r}")
        imp = self._model.booster_.feature_importance(importance_type=importance_type)
        return (pd.Series(imp, index=self.feature_names_, dtype=float)
                .sort_values(ascending=False))

    def predict_contrib(self, features: Mapping[str, pd.DataFrame]) -> pd.DataFrame:
        """SHAP 归因面板：行=(date, code)，列为各特征贡献 + bias。

        与 ``predict`` 同一特征网格（NaN 由 LightGBM 树路径原生处理）；
        每行各列之和 + bias ≈ 预测原始值（z-score 标准化前）。
        """
        self._check_features(features)
        idx, cols = _grid(features)
        X = long_feature_matrix(features, self.feature_names_, idx, cols)
        contrib = self._model.predict(X, pred_contrib=True)  # (n, f+1)
        rows = pd.MultiIndex.from_product([idx, cols], names=["date", "code"])
        return pd.DataFrame(contrib, index=rows,
                            columns=list(self.feature_names_) + ["bias"])


class TabICLPredictor(BasePredictor):
    """TabICL 表格基础模型（in-context learning，无显式训练）。

    ICL 范式：``fit`` 只存 context 长表（X, y），``predict`` 把 query 样本
    与 context 一起 forward。context 取**最近** ``max_context_samples``
    个有效样本（TabICL 预训练上限 ~10K；走 ``ignore_pretraining_limits``
    会显著变慢，故直接截断）——与 ridge/gbdt「用全部折前历史」不同，
    但这是 ICL 的设计前提（小样本强泛化），对滚动窗口天然友好。

    NaN 约定：fit 丢 any-NaN 行；predict 的 NaN 特征填 0（特征已截面
    标准化，0 = 截面均值，等价于保守中性化）。
    """

    name = "tabicl"

    def __init__(self, max_context_samples: int = 10000, device: str = "cpu",
                 chunk_size: int = 5000, n_estimators: int = 2, seed: int = 42):
        self.max_context_samples = int(max_context_samples)
        self.device = device
        self.chunk_size = int(chunk_size)
        self.n_estimators = int(n_estimators)
        self.seed = seed

    def fit(self, features: Mapping[str, pd.DataFrame],
            labels: pd.DataFrame) -> "TabICLPredictor":
        try:
            from tabicl import TabICLRegressor
        except ImportError as e:
            raise ImportError("TabICLPredictor 需要 tabicl：pip install tabicl") from e

        idx, cols = _grid(features, labels)
        self.feature_names_ = sorted(features.keys())
        X = long_feature_matrix(features, self.feature_names_, idx, cols)
        y = labels.reindex(index=idx, columns=cols).values.ravel()

        valid = ~np.isnan(X).any(axis=1) & ~np.isnan(y)
        Xv, yv = X[valid], y[valid]
        if len(yv) < 200:
            raise ValueError(f"tabicl 有效样本不足: {len(yv)} < 200")

        dates_rep = np.repeat(idx.values, len(cols))[valid]
        Xv, yv = _stratified_context_sample(
            Xv, yv, dates_rep, self.max_context_samples, self.seed)
        # n_estimators 默认 8（ensemble 次数）在 CPU 上过慢；2 为速度/方差折中
        self._model = TabICLRegressor(
            device=self.device, n_estimators=self.n_estimators,
            random_state=self.seed)
        self._model.fit(Xv, yv)
        self.n_samples_ = int(len(yv))
        return self

    def predict(self, features: Mapping[str, pd.DataFrame]) -> pd.DataFrame:
        self._check_features(features)
        idx, cols = _grid(features)
        X = long_feature_matrix(features, self.feature_names_, idx, cols)
        X = np.nan_to_num(X, nan=0.0)

        out = np.full(X.shape[0], np.nan)
        for s in range(0, X.shape[0], self.chunk_size):
            e = min(s + self.chunk_size, X.shape[0])
            out[s:e] = self._model.predict(X[s:e])
        return standardize_zscore(_to_panel(out, idx, cols))


class LGBRankerPredictor(BasePredictor):
    """LightGBM 排序学习（pairwise loss, lambdarank）。

    与 ``LGBMPredictor``（回归）的区别：
    - 标签：rank 归一化值（0~1）→ 离散化为 gain labels（0~N-1 整数，按截面 rank）
    - 损失函数：pairwise logistic / lambdarank（直接优化排序而非点值 MSE）
    - group：每日截面为一组，模型学同一截面内的相对排序
    - 预测值：截面 z-score 标准化（与 IC 评价口径对齐）
    """

    name = "ranker"

    def __init__(self, n_estimators: int = 300, learning_rate: float = 0.05,
                 num_leaves: int = 31, max_depth: int = 6,
                 min_child_samples: int = 20, n_jobs: int = -1, seed: int = 42,
                 labels_bins: int = 2, objective: str = "rank_xendcg",
                 bin_edges: tuple[float, ...] | list[float] | None = None):
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.num_leaves = num_leaves
        self.max_depth = max_depth
        self.min_child_samples = min_child_samples
        self.n_jobs = n_jobs
        self.seed = seed
        self.labels_bins = labels_bins
        self.objective = objective
        self.bin_edges = tuple(float(e) for e in bin_edges) if bin_edges is not None else None
        if self.bin_edges is not None:
            inner = [e for e in self.bin_edges if 0.0 < e < 1.0]
            if not inner or sorted(inner) != inner or len(set(inner)) != len(inner):
                raise ValueError(
                    f"bin_edges 须含严格递增的 (0, 1) 分位切点，got {self.bin_edges!r}")
            if any(e < 0.0 or e > 1.0 for e in self.bin_edges):
                raise ValueError(f"bin_edges 须在 [0, 1] 内，got {self.bin_edges!r}")

    def fit(self, features: Mapping[str, pd.DataFrame],
           labels: pd.DataFrame) -> "LGBRankerPredictor":
        try:
            from lightgbm import LGBMRanker
        except ImportError as e:
            raise ImportError("LGBRankerPredictor 需要 lightgbm：pip install lightgbm") from e

        idx, cols = _grid(features, labels)
        self.feature_names_ = sorted(features.keys())
        X = long_feature_matrix(features, self.feature_names_, idx, cols)
        y = labels.reindex(index=idx, columns=cols).values.ravel()

        # 剔除标签 NaN 行
        valid = ~np.isnan(y)
        Xv, yv = X[valid], y[valid]
        if len(yv) < max(50, X.shape[1] * 5):
            raise ValueError(
                f"ranker 有效样本不足: {len(yv)} < {max(50, X.shape[1] * 5)}")

        # 离散化标签：每日截面内映射到 0~N_BINS-1 整数（桶数由 labels_bins 控制）
        # LGBMRanker 要求所有 group 的标签在 [0, N_BINS-1] 范围内。
        # 经验：分桶过多（如 30）使 lambdarank/xendcg 无法有效学习排序；
        # 默认二分（labels_bins=2）= 按截面中位数切上下半，IC 显著为正走势稳定。
        N_BINS = int(self.labels_bins)
        n_days = len(idx)
        valid_2d = ~np.isnan(labels.reindex(index=idx, columns=cols).values)
        group_sizes = valid_2d.sum(axis=1)
        day_mask = group_sizes > 0
        group_sizes = group_sizes[day_mask]

        # 按日组离散化标签到整数档位，收益越高档位越大：
        # - bin_edges 指定时（如 (0, 0.5, 0.8, 0.95, 1.0) → 档位 0/1/2/3），
        #   配 rank_xendcg 的指数增益 2^y-1 (0/1/3/7) 把梯度集中到头部股票；
        # - 未指定时保持历史等频 N_BINS 切分（默认二分，零回归）。
        inner_edges = (
            [e for e in self.bin_edges if 0.0 < e < 1.0]
            if self.bin_edges is not None else None
        )
        y_int = np.zeros(len(yv), dtype=int)
        pos = 0
        labels_2d = labels.reindex(index=idx, columns=cols).values
        for i in range(n_days):
            if not day_mask[i]:
                continue
            row = labels_2d[i]
            vals = row[~np.isnan(row)]
            n = len(vals)
            if inner_edges is not None:
                qs = np.quantile(vals, inner_edges)
                ranks_arr = np.digitize(vals, qs, right=True).astype(int)
            elif N_BINS >= n:
                ranks_arr = (pd.Series(vals).rank(method="dense").astype(int) - 1).values
            else:
                # 截面内等频分桶；duplicates="drop" 去重，NaN 兜底为 0
                ranks = pd.Series(
                    pd.qcut(vals, N_BINS, labels=False, duplicates="drop"))
                ranks_arr = ranks.fillna(0).astype(int).values
            y_int[pos:pos + len(ranks_arr)] = ranks_arr
            pos += len(ranks_arr)

        self._model = LGBMRanker(
            n_estimators=self.n_estimators, learning_rate=self.learning_rate,
            num_leaves=self.num_leaves, max_depth=self.max_depth,
            min_child_samples=self.min_child_samples,
            n_jobs=self.n_jobs, random_state=self.seed, verbose=-1,
            objective=self.objective,
        )
        self._model.fit(Xv, y_int, group=group_sizes)
        self.n_samples_ = int(len(yv))
        return self

    def predict(self, features: Mapping[str, pd.DataFrame]) -> pd.DataFrame:
        self._check_features(features)
        idx, cols = _grid(features)
        X = long_feature_matrix(features, self.feature_names_, idx, cols)
        pred = self._model.predict(X)
        return standardize_zscore(_to_panel(pred, idx, cols))


class TabPFNPredictor(BasePredictor):
    """TabPFN v3 表格基础模型（in-context learning，Prior Labs）。

    与 :class:`TabICLPredictor` 同范式（fit 只存 context、predict 分块
    forward），差异仅在三处：① ``TabPFNRegressor``（v3，PyPI 包名 tabpfn，
    2026-05 发布，1M 行 × 200 特征上限——远超 v2 的 10k，滚动窗口不再需要
    严格截断，但保留 ``max_context_samples`` 作为 CPU 冒烟的速度旋钮）；
    ② 权重首次 forward 时自动从 HuggingFace 下载（国内环境需
    ``HF_ENDPOINT=https://hf-mirror.com``）；③ ``n_estimators``→``n_estimators``
    同名但 v3 默认更激进的 post-hoc ensemble（CPU 冒烟压到 1–2）。

    NaN 约定与 TabICLPredictor 一致：fit 丢 any-NaN 行；predict 的 NaN
    特征填 0（截面标准化后 0 = 截面均值）。v3 宣称原生容忍缺失/异常值，
    但为保持与 gbdt/tabicl 对照公平，fit 侧统一剔除。
    """

    name = "tabpfn"

    def __init__(self, max_context_samples: int = 50000, device: str = "cpu",
                 chunk_size: int = 5000, n_estimators: int = 2, seed: int = 42):
        self.max_context_samples = int(max_context_samples)
        self.device = device
        self.chunk_size = int(chunk_size)
        self.n_estimators = int(n_estimators)
        self.seed = seed

    def fit(self, features: Mapping[str, pd.DataFrame],
            labels: pd.DataFrame) -> "TabPFNPredictor":
        try:
            from tabpfn import TabPFNRegressor
        except ImportError as e:
            raise ImportError(
                "TabPFNPredictor 需要 tabpfn v3：pip install tabpfn") from e

        idx, cols = _grid(features, labels)
        self.feature_names_ = sorted(features.keys())
        X = long_feature_matrix(features, self.feature_names_, idx, cols)
        y = labels.reindex(index=idx, columns=cols).values.ravel()

        valid = ~np.isnan(X).any(axis=1) & ~np.isnan(y)
        Xv, yv = X[valid], y[valid]
        if len(yv) < 200:
            raise ValueError(f"tabpfn 有效样本不足: {len(yv)} < 200")

        dates_rep = np.repeat(idx.values, len(cols))[valid]
        Xv, yv = _stratified_context_sample(
            Xv, yv, dates_rep, self.max_context_samples, self.seed)
        # tabpfn>=8.x：v3 默认模型，random_state 仍在；CPU 大样本须显式放开
        # （v3 默认 CPU 上限 5000 行；v2.x 时代是 1000 行）。
        allow_cpu = {"ignore_pretraining_limits": True} if self.device == "cpu" else {}
        self._model = TabPFNRegressor(
            device=self.device, n_estimators=self.n_estimators,
            random_state=self.seed, **allow_cpu)
        self._model.fit(Xv, yv)
        self.n_samples_ = int(len(yv))
        return self

    def predict(self, features: Mapping[str, pd.DataFrame]) -> pd.DataFrame:
        self._check_features(features)
        idx, cols = _grid(features)
        X = long_feature_matrix(features, self.feature_names_, idx, cols)
        X = np.nan_to_num(X, nan=0.0)

        out = np.full(X.shape[0], np.nan)
        for s in range(0, X.shape[0], self.chunk_size):
            e = min(s + self.chunk_size, X.shape[0])
            out[s:e] = self._model.predict(X[s:e])
        return standardize_zscore(_to_panel(out, idx, cols))


class CausiloPredictor(BasePredictor):
    """Causilo 表格基础模型（因果结构发现 + in-context learning）。

    与 TabICL/TabPFN 同一范式：``fit`` 只保留 context（按交易日分层抽样，
    见 :func:`_stratified_context_sample`），``predict`` 分块 forward。
    权重首次 fit 自动从 HuggingFace 下载（缓存于
    ``~/.cache/huggingface/hub/models--nums-ai--causilo-1.5``），无 license 门槛。

    NaN 约定与 TabICL 一致：fit 丢 any-NaN 行；predict 的 NaN 特征填 0。
    """

    name = "causilo"

    def __init__(self, max_context_samples: int = 20000, device: str = "cpu",
                 chunk_size: int = 5000, n_estimators: int = 2, seed: int = 42):
        self.max_context_samples = int(max_context_samples)
        self.device = device
        self.chunk_size = int(chunk_size)
        self.n_estimators = int(n_estimators)
        self.seed = seed

    def fit(self, features: Mapping[str, pd.DataFrame],
            labels: pd.DataFrame) -> "CausiloPredictor":
        try:
            from causilo import CausiloRegressor
        except ImportError as e:
            raise ImportError("CausiloPredictor 需要 causilo：pip install causilo") from e

        idx, cols = _grid(features, labels)
        self.feature_names_ = sorted(features.keys())
        X = long_feature_matrix(features, self.feature_names_, idx, cols)
        y = labels.reindex(index=idx, columns=cols).values.ravel()

        valid = ~np.isnan(X).any(axis=1) & ~np.isnan(y)
        Xv, yv = X[valid], y[valid]
        if len(yv) < 200:
            raise ValueError(f"causilo 有效样本不足: {len(yv)} < 200")

        dates_rep = np.repeat(idx.values, len(cols))[valid]
        Xv, yv = _stratified_context_sample(
            Xv, yv, dates_rep, self.max_context_samples, self.seed)
        self._model = CausiloRegressor(
            n_estimators=self.n_estimators, device=self.device,
            random_state=self.seed, max_context=self.max_context_samples)
        self._model.fit(Xv, yv)
        self.n_samples_ = int(len(yv))
        return self

    def predict(self, features: Mapping[str, pd.DataFrame]) -> pd.DataFrame:
        self._check_features(features)
        idx, cols = _grid(features)
        X = long_feature_matrix(features, self.feature_names_, idx, cols)
        X = np.nan_to_num(X, nan=0.0)

        out = np.full(X.shape[0], np.nan)
        for s in range(0, X.shape[0], self.chunk_size):
            e = min(s + self.chunk_size, X.shape[0])
            out[s:e] = self._model.predict(X[s:e])
        return standardize_zscore(_to_panel(out, idx, cols))


PREDICTORS: dict[str, type[BasePredictor]] = {
    "ridge": RidgePredictor,
    "gbdt": LGBMPredictor,
    "ranker": LGBRankerPredictor,
    "tabicl": TabICLPredictor,
    "tabpfn": TabPFNPredictor,
    "causilo": CausiloPredictor,
}


# ---------------------------------------------------------------------------
# 一次性 OOS 面板（统一 CV 调度，纪律继承自 stacking）
# ---------------------------------------------------------------------------
def fit_predict_oos(
    predictor_cls: type[BasePredictor],
    features: Mapping[str, pd.DataFrame],
    labels: pd.DataFrame,
    n_splits: int = 5,
    embargo_days: int = 5,
    min_train_days: int = 120,
    cv_method: str = "forward",
    **predictor_params: Any,
) -> pd.DataFrame:
    """一次性 OOS 预测面板，切分方式由 ``cv_method`` 统一切换。

    折切分复用 ``factor.cv.make_folds``（按交易日边界 + embargo purge，
    与 stacking 同一防泄漏纪律）。``embargo_days`` 应 >= 标签 horizon
    （LabelBuilder 返回值），否则训练段尾部标签前视进测试段。

    Args:
        cv_method: 切分方法，见 ``make_folds``。默认 ``forward``（expanding
            前推，生产唯一合法方法）；研究评估可切 ``purged``（``blocked``
            与它同一实现，仅为兼容旧调用保留）。

    Returns:
        date×code 面板：各折测试段为 OOS 预测（已截面标准化），
        首个训练段为 NaN（该段无预测）。
    """
    idx, cols = _grid(features, labels)
    folds = make_folds(idx, method=cv_method, n_splits=n_splits,
                       embargo_days=embargo_days)
    if not folds:
        raise ValueError(
            f"日期数不足以切 {n_splits} 折（共 {len(idx)} 日）")

    out = pd.DataFrame(np.nan, index=idx, columns=cols)
    n_done = 0
    for fold in folds:
        tr_days = fold.train_days
        te_days = fold.test_days
        if len(tr_days) < min_train_days or len(te_days) == 0:
            continue
        p = predictor_cls(**predictor_params)
        p.fit({k: v.loc[tr_days] for k, v in features.items()},
              labels.loc[tr_days])
        pred = p.predict({k: v.loc[te_days] for k, v in features.items()})
        out.loc[te_days] = pred.reindex(index=te_days, columns=cols)
        n_done += 1
    if n_done == 0:
        raise ValueError(f"无有效折（min_train_days={min_train_days} 太大或数据太短）")
    return out


# ---------------------------------------------------------------------------
# 生产 walk-forward 滚动训练（上线唯一合法前推纪律）
# ---------------------------------------------------------------------------
def rolling_oos(
    predictor_cls: type[BasePredictor],
    features: dict[str, pd.DataFrame],
    labels: pd.DataFrame,
    test_days: pd.DatetimeIndex,
    all_days: pd.DatetimeIndex,
    n_folds: int,
    embargo_days: int,
    min_train_days: int,
    **predictor_params: Any,
) -> pd.DataFrame:
    """test 段按日历等分折；每折用「折前全部历史 − embargo 隔离带」训练，预测折内。

    OOS 拼接纪律：折间日期不交叉（每天只被其之后的数据预测过）；训练段尾部
    剔除 embargo_days 天（horizon 标签前视隔离带）。切分统一走
    ``factor.cv.forward_roll_folds``（生产唯一合法的前推滚动纪律）。
    """
    test_folds = forward_roll_folds(all_days, test_days, n_folds, embargo_days)
    codes = labels.columns
    out = pd.DataFrame(np.nan, index=test_days, columns=codes)
    for i, fold in enumerate(test_folds, 1):
        fold_days = fold.test_days
        tr_days = fold.train_days
        # 生产防泄漏硬约束：训练段必须严格早于测试折，绝不掺入测试折及其后数据
        assert len(tr_days) == 0 or tr_days.max() < fold_days[0], (
            f"生产训练段混入未来数据（train_max={tr_days.max().date()}, "
            f">= test_cut={fold_days[0].date()}）")
        assert len(set(tr_days) & set(fold_days)) == 0, "生产训练段与测试折日期交叉"
        if len(tr_days) < min_train_days:
            log.warning("折 %d 训练段不足（%d 日 < %d），跳过", i, len(tr_days), min_train_days)
            continue
        p = predictor_cls(**predictor_params)
        p.fit({k: v.loc[tr_days] for k, v in features.items()}, labels.loc[tr_days])
        pred = p.predict({k: v.loc[fold_days] for k, v in features.items()})
        out.loc[fold_days] = pred.reindex(index=fold_days, columns=codes)
        log.info("滚动折 %d/%d: train %s~%s (%d 日, 去 %d 日隔离带) -> 预测 %s~%s (%d 日)",
                 i, len(test_folds), tr_days[0].date(), tr_days[-1].date(), len(tr_days),
                 embargo_days, fold_days[0].date(), fold_days[-1].date(), len(fold_days))
    if not out.notna().any().any():
        raise RuntimeError("滚动训练无任何 OOS 预测产出")
    return out
