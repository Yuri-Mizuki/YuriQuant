"""标签构建 —— 模型层 ② LabelBuilder。

把未来收益变换为监督学习的训练标签，统一管理三个维度：

- ``horizon``：预测视野（交易日数）。标签[t] 只允许使用 t+1..t+horizon 的收益
  （对 t 日特征可见，严格无未来函数）；同时 horizon 决定训练/测试边界的
  **隔离带长度（embargo）**——训练段最后 horizon 日的标签会"望进"测试段，
  必须剔除（纪律继承：stacking 的 purge 思想推广到任意 horizon）。
- ``mode``：目标变换。
    - ``rank``   当日截面百分比秩 - 0.5（推荐：与 rank IC 评价口径对齐，
                 对收益厚尾稳健；Spearman 下与 raw 收益完全等价）
    - ``gauss_rank`` 截面秩 → 正态得分（(rank-0.5)/n 过逆正态；Label
                 Alchemy, SSRN 7494298 的最佳标签形态：保序 + 把分布修成
                 回归损失好学的正态形，抑制均匀秩两端密度塌缩与极端收益
                 对平方损失的支配）
    - ``zscore`` 当日截面标准化（保留收益强弱幅度信息）
    - ``raw``    原始 horizon 日收益（回归直接拟合收益值）
- ``window``（标签前瞻窗口的内容，2026-10-04 接入，Label Horizon Paradox
   arXiv 2602.03395 转译）：**训练标签与预测目标解耦**的自由度。
    - ``cc``  close[t] → close[t+h]（默认，历史行为）
    - ``co``  close[t] → open[t+1]（隔夜段；仅 horizon=1 定义，须给
              ``open_panel``）。日频隔夜任务的最优训练标签常在隔夜段
              （论文 Scenario 1：信息隔夜实现、日内噪声累积）；**评价/
              回测仍用 cc 口径** —— 解耦是训练侧的事，调用方不换评价。
- ``method``（华泰 AI29 另类标签，2026-09-23 接入）：把 horizon 日区间
  映射为标量的方式，作用于**超额**口径（需 ``bench_close_panel``）：
    - ``return`` 区间收益本身（默认，历史行为逐位一致）
    - ``ir``     区间超额收益 ÷ 区间内日度超额收益标准差
                 （AI29 式 (P₁/P₀ − B₁/B₀)/σ₂ 的连续版：σ 取区间内逐日
                 超额收益的样本标准差，含无风险=0 简化）
    - ``calmar`` 区间超额收益 ÷ 区间内超额收益最大回撤

注意：zscore/rank/gauss_rank 均为**当日截面内**的单调变换，因此对任一 mode，
Spearman(pred, label) == Spearman(pred, 原始 horizon 收益)——
用 label 面板直接算 IC 与用原始收益算 IC 口径一致。
**例外**：ir/calmar 标签含区间路径信息（σ/MaxDD），与区间收益**不再单调
等价**——这正是 AI29 引入它们的动机（开辟标签蓝海）；评价时对另类标签
应报"pred vs 标签自身"的 IC，且**须同口径披露超额最大回撤**（AI29 所有
测试中另类标签的超额 MaxDD 一致更差，见研读笔记 AI43_AI29）。
"""
from __future__ import annotations

from typing import Mapping

import numpy as np
import pandas as pd

from factor.preprocessing import standardize_zscore

__all__ = ["build_labels", "build_label_pair", "forward_returns",
           "forward_excess_stats", "residualize_returns"]


def forward_returns(
    close_panel: pd.DataFrame,
    horizon: int = 5,
    window: str = "cc",
    open_panel: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """未来 horizon 日收益率面板：fwd[t] = close[t+horizon]/close[t] - 1。

    尾部 horizon 日无完整前瞻窗口 → NaN（自然截断，无未来函数）。
    fill_method=None：价格缺口（停牌等）不前向填充，缺口的收益如实为 NaN。

    window="co"（Label Horizon Paradox 转译，2026-10-04）：隔夜段收益
    fwd[t] = open[t+1]/close[t] - 1，仅 horizon=1 定义（隔夜段天然一日），
    须给 ``open_panel``（date×code 开盘价面板，与 close 同复权口径）。
    """
    if horizon < 1:
        raise ValueError(f"horizon 必须 >= 1，收到 {horizon}")
    if window not in ("cc", "co"):
        raise ValueError(f"未知 window {window!r}，可选: cc / co")
    if window == "co":
        if horizon != 1:
            raise ValueError(f"window='co'（隔夜段）仅 horizon=1 定义，收到 {horizon}")
        if open_panel is None:
            raise ValueError("window='co' 须给 open_panel（date×code 开盘价面板）")
        op = open_panel.reindex(index=close_panel.index,
                                columns=close_panel.columns)
        return op.shift(-1) / close_panel - 1.0
    return close_panel.pct_change(horizon, fill_method=None).shift(-horizon)


def forward_excess_stats(
    close_panel: pd.DataFrame,
    bench_close: pd.DataFrame | pd.Series,
    horizon: int = 5,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """未来 horizon 日**超额**口径三件套：(区间超额收益, 日度超额 σ, 超额 MaxDD)。

    超额 = 个股 − 基准（AI29 简化：无风险利率 = 0）。三者都只使用
    t+1..t+horizon 的数据（对 t 日特征可见，严格无未来函数），尾部
    horizon 日无完整前瞻窗口 → NaN。

    Returns:
        (excess_total, excess_vol, excess_mdd) 三个 date×code 面板：
        - excess_total[t] = (1+r_stock)·...·(1+r_stock[h]) − (1+r_bench)·...·
          (1+r_bench[h])：**复合**区间超额（AI29 的 P/P₀ − B/B₀ 同构，
          复合口径下个股与基准各自累积后相减）
        - excess_vol[t] = 区间内逐日超额收益的样本标准差（ddof=1；窗口
          <2 个有效日 → NaN）
        - excess_mdd[t] = 区间内**几何超额净值曲线**（个股复合净值 ÷ 基准复合
          净值）的最大回撤（恒 ≤ 0，AI29 的 Calmar 分母取其绝对值）
    """
    if horizon < 1:
        raise ValueError(f"horizon 必须 >= 1，收到 {horizon}")
    stock_ret = close_panel.pct_change(fill_method=None)
    b = bench_close
    if isinstance(b, pd.Series):
        b = b.to_frame("bench")
    if isinstance(b, pd.DataFrame) and b.shape[1] == 1:
        b = pd.DataFrame(np.repeat(b.to_numpy(), len(close_panel.columns), axis=1),
                         index=b.index, columns=close_panel.columns)
    bench_ret = b.pct_change(fill_method=None)

    # 复合区间超额：个股累积因子 − 基准累积因子（各 h 日窗口内 cumprod）
    n = len(stock_ret)
    idx = stock_ret.index
    et = pd.DataFrame(np.nan, index=idx, columns=stock_ret.columns)
    ev = pd.DataFrame(np.nan, index=idx, columns=stock_ret.columns)
    em = pd.DataFrame(np.nan, index=idx, columns=stock_ret.columns)
    sr = stock_ret.to_numpy(dtype=float)
    br = bench_ret.reindex(columns=stock_ret.columns).to_numpy(dtype=float)
    for t in range(n - horizon):
        ws = sr[t + 1: t + 1 + horizon]   # t+1..t+h 的日收益（不含 t 当日）
        wb = br[t + 1: t + 1 + horizon]
        # 有效掩码：个股或基准任一缺口 → 该日超额无效
        valid = np.isfinite(ws) & np.isfinite(wb)
        if not valid.any():
            continue
        cum_s = np.where(valid, ws, 0.0)
        cum_b = np.where(valid, wb, 0.0)
        # 复合：仅统计有效日链（缺口日不重置、不计入——与 pct_change(h) 的
        # "链上遇 NaN 即 NaN" 保守口径相比，这里按有效日计数）
        n_valid = valid.sum(axis=0)
        total_s = np.prod(1.0 + cum_s, axis=0) - 1.0
        total_b = np.prod(1.0 + cum_b, axis=0) - 1.0
        # 全窗口有效才出数（部分缺口的"跳链复合"会低估/高估波动，保守置 NaN）
        full = (n_valid == horizon)
        et.iloc[t] = np.where(full, total_s - total_b, np.nan)
        # 日度超额 σ（样本 std，全窗口有效日）
        with np.errstate(invalid="ignore"):
            mean_e = np.where(n_valid > 0,
                              np.nansum(np.where(valid, ws - wb, 0.0), axis=0)
                              / np.maximum(n_valid, 1), np.nan)
            dev2 = np.where(valid, (ws - wb - mean_e[None, :]) ** 2, 0.0)
            var = np.where(n_valid >= 2,
                           dev2.sum(axis=0) / np.maximum(n_valid - 1, 1),
                           np.nan)
            ev.iloc[t] = np.where(full, np.sqrt(var), np.nan)
        # 超额净值曲线 MaxDD：几何超额 = 个股复合净值 ÷ 基准复合净值
        # （相对强弱曲线——业内"超额净值"标准口径），起点 1
        cs = np.cumprod(1.0 + np.where(valid, ws, 0.0), axis=0)
        cb = np.cumprod(1.0 + np.where(valid, wb, 0.0), axis=0)
        nav = cs / cb
        run_max = np.maximum.accumulate(nav, axis=0)
        mdd = np.min(nav / run_max - 1.0, axis=0)
        em.iloc[t] = np.where(full, mdd, np.nan)
    return et, ev, em


def _winsorize_1d(vals: np.ndarray, n_mad: float = 5.0) -> np.ndarray:
    """1D 截面 MAD 去极值（仅用于回归斜率估计防异常值扭曲）。"""
    med = np.nanmedian(vals)
    mad = np.nanmedian(np.abs(vals - med))
    if not np.isfinite(mad) or mad <= 0.0:
        return vals
    return np.clip(vals, med - n_mad * mad, med + n_mad * mad)


def residualize_returns(
    fwd: pd.DataFrame,
    style_panels: Mapping[str, pd.DataFrame],
    industry_panel: pd.DataFrame | None = None,
    min_obs: int = 50,
    winsorize_mad: float = 5.0,
) -> pd.DataFrame:
    """逐日截面剥离风格与行业收益，返回特异性残差收益面板（严格 PIT）。

    对每个交易日 ``t``，用 ``t`` 日已知的风格暴露 ``X_t`` 与行业哑变量对前瞻收益
    ``fwd[t]``（``t+1..t+h``）做截面 OLS：``y_t = a_t + X_t·f_t + u_t``。
    收益与暴露均先做 5×MAD 去极值（防极端涨停/次新扭曲斜率并保证残差对
    去极值风格精确正交 ``X_t' u_t = 0``）。

    因为标签仅用于训练段（受 ``embargo = horizon`` 保护），每行只依赖 ``t`` 日暴露与
    ``t+1..t+h`` 收益，严格无测试集前视泄漏。
    """
    idx, cols = fwd.index, fwd.columns
    n_days, n_cols = len(idx), len(cols)
    fwd_arr = fwd.to_numpy(dtype=np.float64, copy=False)
    style_arrs = [
        p.reindex(index=idx, columns=cols).to_numpy(dtype=np.float64, copy=False)
        for p in style_panels.values()
    ]
    ind_arr = (
        industry_panel.reindex(index=idx, columns=cols).to_numpy(copy=False)
        if industry_panel is not None else None
    )

    out = np.full((n_days, n_cols), np.nan, dtype=np.float64)
    for i in range(n_days):
        row_y = fwd_arr[i]
        valid = np.isfinite(row_y)
        n_v = int(valid.sum())
        if n_v < min_obs:
            continue
        y_raw = row_y[valid]
        y_w = _winsorize_1d(y_raw, winsorize_mad) if winsorize_mad > 0 else y_raw

        design: list[np.ndarray] = [np.ones(n_v, dtype=np.float64)]
        for s_arr in style_arrs:
            s = s_arr[i, valid]
            fin = np.isfinite(s)
            if int(fin.sum()) < min(30, min_obs):
                continue
            sv = _winsorize_1d(s[fin], winsorize_mad) if winsorize_mad > 0 else s[fin]
            sd = float(np.std(sv))
            if not np.isfinite(sd) or sd <= 0.0:
                continue
            mu = float(np.mean(sv))
            z = np.zeros(n_v, dtype=np.float64)
            z[fin] = (sv - mu) / sd
            design.append(z)

        if ind_arr is not None:
            ind_row = ind_arr[i, valid]
            # 过滤 NaN / 空串，为样本数 >= 2 的行业建哑变量（舍去最大行业防共线）
            ind_s = pd.Series(ind_row)
            ind_s = ind_s.where(ind_s.notna() & (ind_s.astype(str) != ""))
            counts = ind_s.value_counts()
            cats = counts[counts >= 2].index.tolist()
            if len(cats) >= 2:
                vals_arr = ind_s.to_numpy()
                for c in cats[1:]:
                    design.append((vals_arr == c).astype(np.float64))

        X = np.column_stack(design)
        p = X.shape[1]
        xtx = X.T @ X
        xtx.flat[::p + 1] += 1e-8
        beta = np.linalg.solve(xtx, X.T @ y_w)
        out[i, valid] = y_w - X @ beta

    return pd.DataFrame(out, index=idx, columns=cols)


def _gauss_rank_scores(panel: pd.DataFrame) -> pd.DataFrame:
    """截面正态得分（van der Waerden）：u = (rank - 0.5)/n → Φ⁻¹(u)。

    (rank-0.5)/n 把秩映射到 (0,1) **开区间**——直接用 pct 秩（含 0/1 端点）
    过逆正态会产生 ±inf。与 ``rank`` mode 同为截面内严格单调变换
    （Spearman 等价性不变），差别只在分布形态：正态形消除均匀秩两端的
    密度塌缩，让平方损失不被截面中部/尾部的样本量差异支配
    （Label Alchemy, SSRN 7494298：raw 0.68 → 高斯化排名 1.69，全 15 标签
    最佳 1.74；美股月频口径，日频外部效度须实验自证）。
    """
    from scipy.stats import norm

    r = panel.rank(axis=1)                       # 1..n，NaN → NaN
    n = panel.notna().sum(axis=1)
    u = (r - 0.5).div(n.where(n > 0), axis=0)    # n=0（全 NaN 行）→ NaN
    z = norm.ppf(u.to_numpy(dtype=float))
    return pd.DataFrame(z, index=panel.index, columns=panel.columns)


def build_labels(
    close_panel: pd.DataFrame | None = None,
    horizon: int = 5,
    mode: str = "rank",
    fwd_returns_panel: pd.DataFrame | None = None,
    tradable_mask: pd.DataFrame | None = None,
    method: str = "return",
    bench_close_panel: pd.DataFrame | pd.Series | None = None,
    window: str = "cc",
    open_panel: pd.DataFrame | None = None,
    neutralize_styles: Mapping[str, pd.DataFrame] | None = None,
    neutralize_industry: pd.DataFrame | None = None,
) -> tuple[pd.DataFrame, int]:
    """构建模型训练标签 + 对应 embargo 长度。

    Args:
        close_panel: date×code 收盘价面板（与 horizon 一起给出 horizon 日前瞻收益）。
        horizon: 预测视野（交易日）。embargo = horizon。
        mode: rank / gauss_rank / zscore / raw（见模块 docstring）。
        fwd_returns_panel: 已算好的 horizon 日前瞻收益面板（给了则忽略
            close_panel/horizon 的收益推导，仅做 mode 变换；embargo 仍取
            horizon 参数——调用方须保证两者一致）。**method≠"return" 或
            window≠"cc" 时忽略此参数**（另类/隔夜标签须从价格面板重算，
            不接受预制收益）。
        tradable_mask: 可选的可交易性掩码（date×code bool，**T+1 成交口径**，
            即 ``data.tradability::build_tradable_mask`` 的产物）。给定时，
            ``False`` 处的标签置 NaN —— 等价于把这些样本从训练集剔除。
            默认 ``None`` = 不加掩码（与历史行为逐位一致）。
        method: ``return`` / ``ir`` / ``calmar``（AI29 另类标签，见模块
            docstring）。``ir``/``calmar`` 须同时给 ``bench_close_panel``。
        bench_close_panel: 基准收盘价面板（date×1）或 Series（date×，广播到
            全部个股列）。仅 ``method``≠``return`` 时需要。
        window: ``cc`` / ``co``（标签前瞻窗口内容，见模块 docstring）。
            ``co`` 须给 ``open_panel`` 且仅 horizon=1、method="return" 定义
            （隔夜段无"区间路径"，ir/calmar 不适用）。
        open_panel: date×code 开盘价面板（与 close 同复权口径），仅
            ``window="co"`` 时需要。

    Returns:
        (labels: date×code 标签面板, embargo_days: int = horizon)

    为什么需要 ``tradable_mask``（2026-09-17 接入）：
        无掩码时标签把"T 日封涨停 → T+1 继续封板"的**买不进的**收益当成监督
        信号，模型便学出"高封板位置 → 高收益"的纸面关系（实测 `limit_pos`
        在可交易口径下 IC 为 **负**，而它拿到 Top1 权重 20.6%，
        reports/limit_pos/tradable_p0/report.md）。掩掉不可交易样本后，这部分
        纸面收益不再进入损失函数，纸面因子会**自然失去预测力**——治本位置在
        标签层，不在因子层。

    作用时机：**先 mode 变换、后置 NaN**（不重排 rank）。即 ``rank`` 仍是
        "全样本截面百分位"，掩码只把该样本从训练集剔除；这样标签的截面定义
        与既有 IC / 分层评价口径保持可比，避免"修标签"同时改变 rank 语义而
        无法归因。若日后要改成"可交易池内重排 rank"（更贴近实盘任务），须作为
        独立实验对照，不要在本函数里静默切换。
    """
    if method not in ("return", "ir", "calmar"):
        raise ValueError(f"未知 method {method!r}，可选: return / ir / calmar")
    if window not in ("cc", "co"):
        raise ValueError(f"未知 window {window!r}，可选: cc / co")
    if window == "co" and method != "return":
        raise ValueError(
            f"window='co'（隔夜段）不支持 method={method!r}——ir/calmar 的"
            "区间路径口径仅对 cc 多日窗口定义")
    if method == "return":
        if window == "co":
            if close_panel is None or open_panel is None:
                raise ValueError("window='co' 须给 close_panel + open_panel")
            fwd = forward_returns(close_panel, horizon, window="co",
                                  open_panel=open_panel)
        elif fwd_returns_panel is not None:
            fwd = fwd_returns_panel
        else:
            if close_panel is None:
                raise ValueError("close_panel 与 fwd_returns_panel 至少给一个")
            fwd = forward_returns(close_panel, horizon)
    else:
        if close_panel is None:
            raise ValueError(
                f"method={method!r} 须给 close_panel（区间路径标签不接受预制收益面板）")
        if bench_close_panel is None:
            raise ValueError(f"method={method!r} 须给 bench_close_panel（AI29 超额口径）")
        exc_total, exc_vol, exc_mdd = forward_excess_stats(
            close_panel, bench_close_panel, horizon)
        if method == "ir":
            # AI29: 区间超额收益 / 区间内日度超额 σ（σ→0 处保守置 NaN，
            # 防 +1e-4 型常数改写经济含义——同类前科见 MEMORY §已收口）
            fwd = exc_total / exc_vol.where(exc_vol > 0)
        else:  # calmar: 区间超额收益 / |超额 MaxDD|（mdd=0 即无回撤 → NaN）
            fwd = exc_total / exc_mdd.abs().where(exc_mdd.abs() > 0)

    if neutralize_styles or neutralize_industry is not None:
        fwd = residualize_returns(fwd, neutralize_styles or {},
                                  industry_panel=neutralize_industry)

    if mode == "rank":
        labels = fwd.rank(axis=1, pct=True) - 0.5
    elif mode == "gauss_rank":
        labels = _gauss_rank_scores(fwd)
    elif mode == "zscore":
        labels = standardize_zscore(fwd)
    elif mode == "raw":
        labels = fwd.copy()
    else:
        raise ValueError(f"未知 mode {mode!r}，可选: rank / gauss_rank / zscore / raw")

    labels = labels.astype(float)

    if tradable_mask is not None:
        # 对齐到标签面板；掩码未覆盖的 (date, code) 保守视为可交易（与回测
        # VectorBacktest 的 mask.reindex(...).fillna(True) 同口径），避免因
        # 掩码面板缺行/缺列而静默丢掉正常样本。
        m = tradable_mask.reindex(index=labels.index, columns=labels.columns,
                                  fill_value=True)
        labels = labels.where(m.fillna(True).astype(bool))

    # 全 NaN 列保留（对齐网格交给 Predictor），但至少要有一些有效标签
    if not labels.notna().any().any():
        if tradable_mask is not None:
            raise ValueError(
                "标签面板全为 NaN：加 tradable_mask 后无剩余有效标签——"
                "检查掩码方向（True = 可交易）与覆盖范围")
        raise ValueError("标签面板全为 NaN：检查 horizon 与面板长度")
    return labels, int(horizon)


def build_label_pair(
    close_panel: pd.DataFrame,
    horizon: int = 5,
    tradable_mask: pd.DataFrame | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(rank 标签, 原始 horizon 收益) 二元组 —— 预测/回测共口径（e2e 下沉）。

    即 ``build_labels(mode="rank")`` 与 ``forward_returns`` 的组合：标签用于
    训练，原始收益用于 IC/分层评价，两者出自同一前瞻窗口（h=horizon）。

    ``tradable_mask`` 只作用于**标签**（置 NaN，见 ``build_labels``），返回的原始
    收益面板保持完整 —— 评价口径（IC / 分层）仍应看到全部样本，掩码是训练侧的事。
    """
    fwd = forward_returns(close_panel, horizon)
    labels, _ = build_labels(close_panel=close_panel, horizon=horizon, mode="rank",
                             tradable_mask=tradable_mask)
    return labels, fwd
