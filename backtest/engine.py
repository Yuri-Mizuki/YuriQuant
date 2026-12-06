"""
向量化回测引擎
==============

日频向量化回测，信号→权重→收益直接矩阵运算。

流程:
1. 输入: 因子值面板(date, code) + 收益率面板(date, code)
2. 按调仓频率(rebalance_freq)取出截面
3. 每个调仓日: 用策略算权重 → 持有期间**每日按目标权重结算（constant-mix，
   等价隐含日频再平衡；不是买入持有）**
4. 计算组合日收益 = Σ(weight_i * return_i)
5. 减去交易成本（佣金/印花税/滑点）
6. 减去空头腿持有成本（借券费按日计提，ShortCostModel）

输出:
- daily_returns: Series(index=date), 组合日收益（净收益，含交易成本与借券费）
- weights_history: DataFrame(index=date, columns=code), 持仓权重
- equity_curve: Series(index=date), 净值曲线
- borrow_fee_series: Series(index=date), 每日借券费（元）
- margin_usage_series: Series(index=date), 每日保证金占用倍数
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from backtest.calendar import rebalance_days
from backtest.costs import ShortCostModel, TransactionCosts
from backtest.metrics import calc_all_metrics, calc_short_metrics, format_metrics
from config import Config
from strategy.base import Strategy


def apply_tradability_constraints(
    target: np.ndarray,
    current: np.ndarray,
    buyable: np.ndarray | None,
    sellable: np.ndarray | None,
) -> np.ndarray:
    """把"想调到的目标权重"约束成"真正能调到的权重"（2026-11-30 口径修复）。

    旧实现（不可交易 ⇒ 目标权重清零 + 多头重新归一化）会把掩码污染成**强制平仓**：
    当天涨停（买不进但卖得出）的持仓被卖掉、跌停/停牌（卖不出）的持仓被虚构成交，
    释放出的权重再摊给其它票，制造额外换手与超配。本函数改为**单边转移约束**：

    - 买不进（``buyable=False``）：目标不得超过当前权重 —— 新票落空仓（现金），
      已持有票不动；
    - 卖不出（``sellable=False``）：目标不得低于当前权重 —— 旧票继续持有，
      该腿既不计换手也不计成本；
    - **不做重新归一化**：买不进留下的钱就是现金，卖不出留下的仓位就是暂时超配。

    若冻结的持仓使总敞口高于目标敞口（卖不出导致），只按比例缩减**允许减仓**的
    那部分，把总敞口压回目标值（1 倍资金约束）：多头减仓需 ``sellable``、
    空头减仓（回补）需 ``buyable``；冻结部分原样保留。

    方向定义（多空通用）：

    - ``target > current``（加多 / 回补空头）→ 需要 ``buyable``；
    - ``target < current``（减多 / 加空）→ 需要 ``sellable``。

    无掩码或全部可交易时逐位等于传入目标（零回归）。

    Args:
        target: 策略给出的目标权重（含正负）。
        current: 当前持仓权重（引擎的常数混合口径下即上一期目标）。
        buyable: 布尔数组，True=允许买入方向；None=不限制。
        sellable: 布尔数组，True=允许卖出方向；None=不限制。
    """
    tgt = np.asarray(target, dtype=np.float64)
    cur = np.asarray(current, dtype=np.float64)
    w = tgt.copy()

    if buyable is not None:
        can_buy = np.asarray(buyable, dtype=bool)
        w = np.where(~can_buy & (w > cur), cur, w)
    if sellable is not None:
        can_sell = np.asarray(sellable, dtype=bool)
        w = np.where(~can_sell & (w < cur), cur, w)

    gross_target = float(np.abs(tgt).sum())
    gross_now = float(np.abs(w).sum())
    if gross_now <= gross_target + 1e-12:
        return w

    # 卖不出使总敞口高于目标：只能缩减可减仓的部分，冻结部分保持原样
    can_reduce = np.zeros(w.shape, dtype=bool)
    if sellable is not None:
        can_reduce |= (w > 0) & np.asarray(sellable, dtype=bool)
    else:
        can_reduce |= w > 0
    if buyable is not None:
        can_reduce |= (w < 0) & np.asarray(buyable, dtype=bool)
    else:
        can_reduce |= w < 0

    reducible_gross = float(np.abs(w[can_reduce]).sum())
    if reducible_gross <= 0:
        return w
    frozen_gross = float(np.abs(w[~can_reduce]).sum())
    scale = max(0.0, (gross_target - frozen_gross) / reducible_gross)
    if scale < 1.0:
        w[can_reduce] *= scale
    return w


# 兼容历史单测/内部别名
_apply_tradability_constraints = apply_tradability_constraints


def apply_lot_rounding(
    weights: np.ndarray,
    prices: np.ndarray,
    capital: float,
    lot_size: int,
    current: np.ndarray | None = None,
) -> np.ndarray:
    """整手约束（P1，2026-10-13）：把目标权重按「整手股数」取整后回写为可达权重。

    ``shares_i = trunc(w_i·capital/price_i / lot)·lot``（向零取整，不超买/不超卖），
    再 ``w'_i = shares_i·price_i/capital``。取整丢掉的零头留作现金（空仓），因此
    组合可能**欠配**（Σ|w'| < Σ|w|）——这正是整手约束在集中组合上的真实摩擦。

    Args:
        weights: 目标权重（含正负）。
        prices: 逐股未复权价格；缺失/非正 → 无法下单，保持当前仓位。
        capital: 组合总资金（元）。
        lot_size: 最小交易单位（100）。
        current: 当前持仓权重；缺省视为空仓（价格缺失的标的归零）。
    """
    weights = weights.copy()
    prices = np.asarray(prices, dtype=float).reshape(-1)
    valid = np.isfinite(prices) & (prices > 0)
    # 价格缺失 → 无法下单，保持原仓（不能把"取不到价"写成强制平仓）
    if current is not None:
        weights[~valid] = np.asarray(current, dtype=float)[~valid]
    else:
        weights[(~valid) & (weights != 0)] = 0.0
    held = valid & (weights != 0)
    if not held.any() or lot_size <= 0:
        return weights
    shares = weights[held] * float(capital) / prices[held]
    lots = np.trunc(shares / lot_size) * lot_size
    weights[held] = lots * prices[held] / float(capital)
    return weights


# 兼容历史单测/内部别名
_apply_lot_rounding = apply_lot_rounding


@dataclass(frozen=True)
class RebalanceStepResult:
    """单次调仓步的结果（回测引擎与模拟盘账本共用同一原语）。"""

    weights: np.ndarray
    shares: np.ndarray | None
    turnover: float
    cost: float
    impact_cost: float


def rebalance_step(
    *,
    date: pd.Timestamp,
    codes: pd.Index,
    factor_row: pd.Series,
    current_weights: np.ndarray,
    capital: float,
    strategy: Strategy,
    costs: TransactionCosts,
    buy_row: np.ndarray | None = None,
    sell_row: np.ndarray | None = None,
    price_row: np.ndarray | None = None,
    lot_size: int | None = None,
    adv_row: np.ndarray | None = None,
    vol_row: np.ndarray | None = None,
    deleverage: bool = False,
    short_costs: ShortCostModel | None = None,
) -> RebalanceStepResult:
    """单日调仓纯函数：选股 → 方向可交易约束 → 整手取整 → 换手与成本。

    回测（:meth:`VectorBacktest.run`）与模拟交易账本（:mod:`backtest.paper_ledger`）
    共同调用本函数，保证两条链在选股过滤、涨跌停/停牌单边冻结、整手向下取整、
    交易成本（含时变印花税与冲击模型）上走**同一份代码**，同时不强迫模拟交易去
    重放全历史回测。
    """
    n_codes = len(codes)
    cur = np.asarray(current_weights, dtype=np.float64).reshape(n_codes)
    factor_vals = factor_row.dropna()
    if buy_row is not None and len(factor_vals) > 0:
        # 选股全集 = 当日可买 ∪ 当前已持有：买不进的票不建新仓
        # （避免把仓位浪费在买不进的票上），但**已持有的票不因掩码
        # 被踢出组合**（那等于强制平仓）。
        pos = codes.get_indexer(factor_vals.index)
        keep = buy_row[pos] | (cur[pos] != 0)
        if keep.any():
            factor_vals = factor_vals[keep]

    if len(factor_vals) > 0:
        new_weights = strategy.get_weights_at(date, factor_vals)
        new_arr = new_weights.reindex(codes).fillna(0.0).values.astype(np.float64)
        if deleverage and short_costs is not None:
            long_exp = max(0.0, float(new_arr[new_arr > 0].sum()))
            short_exp = float(np.abs(new_arr[new_arr < 0]).sum())
            mu = short_costs.margin_usage(long_exp, short_exp)
            if mu > 1.0:
                new_arr = new_arr / mu
    else:
        new_arr = np.zeros(n_codes, dtype=np.float64)

    # 方向可交易约束：不可买→不许加仓、不可卖→不许减仓（不归一化）
    new_arr = _apply_tradability_constraints(new_arr, cur, buy_row, sell_row)

    # 整手约束（P1）：在掩码/降杠杆之后、算换手之前取整，
    # 使换手与成本反映真正可下单的权重；取不到价的持仓保持原仓。
    shares_arr: np.ndarray | None = None
    if price_row is not None and lot_size is not None:
        new_arr = _apply_lot_rounding(
            new_arr, price_row, capital, int(lot_size), current=cur,
        )
        px = np.asarray(price_row, dtype=float).reshape(n_codes)
        valid = np.isfinite(px) & (px > 0)
        shares_arr = np.zeros(n_codes, dtype=np.int64)
        if int(lot_size) > 0 and float(capital) > 0:
            held = valid & (new_arr != 0)
            if held.any():
                raw_sh = new_arr[held] * float(capital) / px[held]
                shares_arr[held] = (np.rint(raw_sh / int(lot_size)) * int(lot_size)).astype(np.int64)

    turnover = float(np.abs(new_arr - cur).sum() / 2.0)

    # 逐股冲击成本（P0-1）：滑点项改走 ImpactCostModel（须把 adv/vol 一并传进 calc）
    impact = 0.0
    if costs.impact is not None and adv_row is not None and vol_row is not None:
        impact = float(costs.impact.calc(cur, new_arr, capital, adv_row, vol_row))
        cost = float(costs.calc(cur, new_arr, turnover, capital,
                                adv=adv_row, vol=vol_row, date=date))
    else:
        cost = float(costs.calc(cur, new_arr, turnover, capital, date=date))

    return RebalanceStepResult(
        weights=new_arr,
        shares=shares_arr,
        turnover=turnover,
        cost=cost,
        impact_cost=impact,
    )


@dataclass
class BacktestResult:
    """回测结果容器。"""
    daily_returns: pd.Series
    weights_history: pd.DataFrame
    equity_curve: pd.Series
    turnover_series: pd.Series
    cost_series: pd.Series
    config: dict = field(default_factory=dict)
    borrow_fee_series: pd.Series = field(
        default_factory=lambda: pd.Series(dtype=float, name="borrow_fee")
    )
    margin_usage_series: pd.Series = field(
        default_factory=lambda: pd.Series(dtype=float, name="margin_usage")
    )
    long_exposure_series: pd.Series = field(
        default_factory=lambda: pd.Series(dtype=float, name="long_exposure")
    )
    short_exposure_series: pd.Series = field(
        default_factory=lambda: pd.Series(dtype=float, name="short_exposure")
    )
    # 逐股冲击成本（P0-1）：启用 impact_model 时按调仓日记录，便于与固定滑点对照。
    impact_cost_series: pd.Series = field(
        default_factory=lambda: pd.Series(dtype=float, name="impact_cost")
    )

    def metrics(self, benchmark_returns: pd.Series | None = None) -> dict:
        m = calc_all_metrics(
            self.daily_returns,
            benchmark_returns,
            self.weights_history,
        )
        # avg_turnover 用引擎逐次调仓记录（含换手为 0 的调仓事件），修正
        # weights_history diff 口径被非调仓日稀释的问题
        rb_turnover = self.turnover_series.dropna()
        m["avg_turnover"] = float(rb_turnover.mean()) if len(rb_turnover) else 0.0
        if len(self.borrow_fee_series) > 0:
            exposure = None
            if len(self.long_exposure_series) > 0 and len(self.margin_usage_series) > 0:
                exposure = pd.DataFrame({
                    "long": self.long_exposure_series,
                    "short": self.short_exposure_series,
                    "margin": self.margin_usage_series,
                })
            short_m = calc_short_metrics(
                self.weights_history,
                self.borrow_fee_series,
                initial_capital=float(self.config.get("initial_capital", 1.0)),
                margin_ratio=float(self.config.get("short_margin_ratio", 1.0)),
                n_days=len(self.daily_returns),
                exposure=exposure,
            )
            m.update(short_m)
        return m

    def summary(self, benchmark_returns: pd.Series | None = None) -> str:
        m = self.metrics(benchmark_returns)
        return format_metrics(m)


class VectorBacktest:
    """向量化回测引擎。"""

    def __init__(
        self,
        strategy: Strategy,
        rebalance_freq: str = "M",  # D / W / M
        initial_capital: float = 1_000_000.0,
        costs: TransactionCosts | None = None,
        short_costs: ShortCostModel | None = None,
        deleverage: bool = False,
    ):
        self.strategy = strategy
        self.rebalance_freq = rebalance_freq
        self.initial_capital = float(initial_capital)
        if costs is None:
            # 成本唯一真源：backtest.costs.default_costs()（含时变印花税开关）。
            # 自建 TransactionCosts 会漏调 stamp_duty_schedule，跨 2023-08-28
            # 政策变更的窗口按单一常数收税 ⇒ 净收益偏乐观。
            from backtest.costs import default_costs
            costs = default_costs()
        self.costs = costs
        # 空头腿成本：默认从配置读取并【启用】（修正空头腿乐观偏差）。
        # 显式传 ShortCostModel 可自定义；borrow_rate=0 等价关闭借券费。
        if short_costs is None:
            cfg = Config.costs()
            short_costs = ShortCostModel(
                borrow_rate=cfg["short_borrow_rate"],
                margin_ratio=cfg["short_margin_ratio"],
            )
        self.short_costs = short_costs
        # 1 倍资金约束：总保证金需求（多头+空头×保证金比例）> 1 时按比例降杠杆。
        self.deleverage = deleverage

    def run(
        self,
        factor_panel: pd.DataFrame,
        returns_panel: pd.DataFrame,
        buyable_mask: pd.DataFrame | None = None,
        sellable_mask: pd.DataFrame | None = None,
        horizon: int = 1,
        rebalance_days: set | None = None,
        check_convention: bool = True,
        execution_split: tuple[pd.DataFrame, pd.DataFrame] | None = None,
        adv_panel: pd.DataFrame | None = None,
        vol_panel: pd.DataFrame | None = None,
        price_panel: pd.DataFrame | None = None,
        lot_size: int | None = None,
        allow_last_rebalance: bool = False,
    ) -> BacktestResult:
        """执行回测。

        Args:
            factor_panel: DataFrame(index=date, columns=code), 因子值。
            returns_panel: DataFrame(index=date, columns=code), 收益率。
                          两种合法口径（结算顺序自动适配）：
                          - **未 shift**（推荐）：第 i 行是 i-1→i 的单日收益
                            （``close.pct_change()``）——先结算后调仓，
                            daily_returns 与指数 pct_change 标签严格对齐，
                            beta/alpha 不失真；
                          - **shift(-1) 前视收益贴标签**（因子库 canonical 口径）：
                            第 i 行是 i→i+1 收益——调仓日 t 权重赚 rp[t]=t→t+1，
                            同样无前视，但 daily_returns 标签比指数偏移一天，
                            与指数基准对齐算 IR/beta 时会有一天错位。用此口径须传
                            ``check_convention=False`` 显式确认，且不要与基准对齐
                            算相对指标。
            buyable_mask: DataFrame(index=date, columns=code), dtype=bool，
                            第 i 行 True=该股在**当日（成交日）**可以买入/加仓。
                            为 None 时不做买入方向限制。买不进的标的：
                            已持有则不动，未持有则不建仓（仓位落现金）。
            sellable_mask: DataFrame(index=date, columns=code), dtype=bool，
                            第 i 行 True=该股在**当日（成交日）**可以卖出/减仓。
                            为 None 时不做卖出方向限制。卖不出的标的保持当前
                            仓位（不计换手/成本），不会被掩码写成目标权重 0。
                            两张掩码应取``rebalance_days``当日的状态
                            （``data.tradability.build_tradable_masks(execution_lag=0)``）。
            horizon: 信号前瞻天数。>1 时启用「horizon 对齐结算」——收益面板必须传
                     forward 段累计（``close.pct_change(h).shift(-h)``，第 i 行 =
                     i→i+h），每次调仓赚取 factor[t] 对应的段收益，区间内按几何
                     平均逐日摊派复利。
            rebalance_days: 可选自定义调仓日集合(真实交易日)。传入时覆盖
                     rebalance_freq 生成的固定日历调仓日（用于自适应/事件
                     驱动调仓，如择时触发）。为 None 时维持 rebalance_freq。
            check_convention: h=1 时校验面板是否为 shift(-h) 指纹（末行全 NaN、
                     首行有值），是则报错防止一天错位。因子库等内部明确使用
                     shift 口径且不对齐基准算指标的场景可显式关掉。
            execution_split: 可选 ``(隔夜收益面板, 执行日日内收益面板)``，启用
                     **次日执行价模式**（T+1 开盘 / T+1 VWAP 等算法单成交，
                     仅支持 h=1）。面板与 returns_panel 同索引同列：
                       隔夜面板[执行日 E] = Fill(E)/C(E-1) - 1（旧权重先结算到
                         执行价；非执行日 = C(E)/C(E-1) - 1）
                       日内面板[执行日 E] = C(E)/Fill(E) - 1（新权重的当日日内
                         收益；非执行日 = 0）
                     执行日的结算顺序变为：旧权重结算隔夜段 → 换仓（成本按
                     执行价计）→ 新权重结算日内段。None 时为默认 T 收盘口径。
            adv_panel: 可选，date×code 逐股**日均成交额（元）**。与 ``vol_panel``
                     一起、且 ``costs.impact`` 已挂（``impact_model=sqrt``）时，
                     滑点项改为逐股冲击成本（P0-1）；否则忽略。缺失/非正的个股
                     不计冲击（不制造假成本）。
            vol_panel: 可选，date×code 逐股**日波动率（小数）**。为 None 且启用了
                     冲击模型时，自动用 ``returns_panel`` 的 60 日滚动标准差估计
                     （无前视：只用 ≤ 当日行）。
            price_panel: 可选，date×code **未复权收盘价**，与 ``lot_size`` 一起启用
                     **整手约束**（P1）：目标权重按整手股数取整后回写为可达权重，
                     不足一手的持仓归零、剩余现金留空仓（组合可能欠配）。
            lot_size: 可选，最小交易单位（A 股 100 股/手）。为 None 时不启用整手。
            allow_last_rebalance: 末行也执行调仓。默认 False —— 回测里末日调仓的
                     权重没有后续收益可检验，跳过可避免指标虚增。**纸面账户快照**
                     必须传 True：否则跨数据末日的调仓永远不落地，账户会一直停在
                     上一期（2026-12-06：月频 K8 的 12-04 调仓被跳过，页面整整
                     一个月显示 11-03 建仓）。末日调仓的成本/整手照常计入，
                     仅少了「新权重赚当日收益」那一步。
        Returns:
            BacktestResult

        Raises:
            ValueError: h=1、check_convention=True 且收益面板疑似被 shift(-h)
                        前视（与引擎对齐口径错位一天）。
        """
        # ---- 口径守卫（BUG-3 修复）：h=1 默认禁止 shift 前视面板 ----
        if horizon == 1 and check_convention and not returns_panel.empty:
            first_row_nonnull = returns_panel.iloc[0].notna()
            last_row_nonnull = returns_panel.iloc[-1].notna()
            # shift(-h) 指纹：最后一行几乎全 NaN + 首行几乎全有值；
            # 未 shift 面板相反（首行 pct_change 为 NaN）。两者皆非则放行
            # （如已裁剪过边界的面板，无法判定，不做武断拦截）。
            if last_row_nonnull.mean() < 0.05 and first_row_nonnull.mean() > 0.95:
                raise ValueError(
                    "returns_panel 疑似为 shift(-h) 后的收益面板（末行全 NaN、"
                    "首行有值），与本引擎的对齐口径（第 i 行=i-1→i 收益）错位一天"
                    "——beta/alpha/信息比对基准时会失真。请改传 close.pct_change() "
                    "原始面板；若确要使用 shift 贴标签口径（因子库 canonical 风格），"
                    "传 check_convention=False 显式声明，且勿与指数基准对齐算指标。"
                )
        # 对齐日期和代码
        common_dates = factor_panel.index.intersection(returns_panel.index)
        common_codes = factor_panel.columns.intersection(returns_panel.columns)
        fp = factor_panel.loc[common_dates, common_codes]
        rp = returns_panel.loc[common_dates, common_codes]

        dates = fp.index
        codes = fp.columns
        n_days = len(dates)
        n_codes = len(codes)

        # 对齐方向掩码（缺省 None = 不限制；缺失格补 True，保守视为可交易）
        def _align_mask(m: pd.DataFrame | None) -> np.ndarray | None:
            if m is None:
                return None
            return m.reindex(index=common_dates, columns=common_codes).fillna(
                True).to_numpy(dtype=bool)

        buyable_values = _align_mask(buyable_mask)
        sellable_values = _align_mask(sellable_mask)

        # ---- 逐股冲击成本面板（P0-1）：adv 成交额 + vol 波动率，对齐同索引同列 ----
        adv_values = None
        vol_values = None
        if self.costs.impact is not None and adv_panel is not None:
            adv_values = adv_panel.reindex(index=dates, columns=codes).to_numpy(dtype=float)
            if vol_panel is None:
                # 无 vol 面板 → 用收益面板的 60 日滚动标准差（无前视：只用 ≤ 当日行）
                vol_panel = rp.rolling(60, min_periods=20).std()
            vol_values = vol_panel.reindex(index=dates, columns=codes).to_numpy(dtype=float)

        # ---- 整手约束价格面板（P1）：与 lot_size 一起启用 ----
        price_values = None
        if lot_size is not None and price_panel is not None:
            price_values = price_panel.reindex(index=dates, columns=codes).to_numpy(dtype=float)

        # 调仓日：可用自定义调仓日覆盖固定频率（自适应/事件驱动调仓）
        rebalance_days = rebalance_days if rebalance_days is not None \
            else self._get_rebalance_days(dates)

        # 用 numpy 数组存储结果，避免 pandas 链式赋值问题
        rp_values = rp.values  # (n_days, n_codes)

        daily_ret_arr = np.zeros(n_days, dtype=np.float64)
        # 换手率仅调仓日有值（NaN 其余天）：avg_turnover 按"每次调仓"平均，
        # 不会被非调仓日的零稀释，也不会漏掉换手为 0 的调仓事件
        turnover_arr = np.full(n_days, np.nan, dtype=np.float64)
        cost_arr = np.zeros(n_days, dtype=np.float64)
        impact_arr = np.zeros(n_days, dtype=np.float64)
        borrow_fee_arr = np.zeros(n_days, dtype=np.float64)
        margin_arr = np.zeros(n_days, dtype=np.float64)
        long_arr = np.zeros(n_days, dtype=np.float64)
        short_arr = np.zeros(n_days, dtype=np.float64)
        equity_arr = np.full(n_days, self.initial_capital, dtype=np.float64)
        weights_arr = np.zeros((n_days, n_codes), dtype=np.float64)

        current_weights = np.zeros(n_codes, dtype=np.float64)
        capital = self.initial_capital

        # horizon 对齐结算（h>1）：
        # 每个调仓区间 [rb, next_rb) 在区间首日按【当日因子决定的新权重】计算
        # 段收益 seg = Σ w·fwd_h[rb]，再按几何平均摊到区间内**每个**交易日复利，
        # 使 prod_{d∈区间}(1+日均摊) == 1+seg —— 净值逐日平滑且口径与信号前瞻一致。
        # 守卫：区间跨度必须 ≥ horizon（重叠窗口重复结算是虚高假收益，见回归测试）。
        fwd_starts: dict[int, int] = {}  # 调仓日行号 -> 下一个调仓日行号（不含时=末尾）
        if horizon > 1:
            rb_list = sorted(i for i, d in enumerate(dates) if d in rebalance_days)
            for k, t in enumerate(rb_list):
                nxt = rb_list[k + 1] if k + 1 < len(rb_list) else n_days
                fwd_starts[t] = nxt
            bad = [t for t in rb_list if (fwd_starts[t] - t) < horizon]
            if bad:
                raise ValueError(
                    f"回测口径错误: horizon={horizon} 但存在调仓区间跨度 < horizon "
                    f"(调仓频率过高于预测视野)，会把 {horizon} 日累计收益摊到更短区间"
                    f"造成重复结算的虚高收益。请提高调仓频率(如 rebalance_freq=D 时 "
                    f"用 horizon=1)，或将 rebalance_freq 调整为与 horizon 匹配的跨度。"
                )
            stretched = [t for t in rb_list if (fwd_starts[t] - t) > horizon]
            if stretched:
                # 2026-10-19 审计：区间跨度 > horizon 时，引擎只把 h 日前瞻收益
                # 摊到 span 天（总收益 = 1+seg_gross），少算 h+1..span 的收益。
                # 不改变既有数字，但必须让调用方知道 h>1 行不可与 h1 直接比。
                warnings.warn(
                    f"horizon={horizon} 但 {len(stretched)} 个调仓区间跨度 > horizon："
                    "区间总收益按 h 日前瞻收益计（=1+seg_gross），不是 span 日实际收益；"
                    "跨 h 比较前请统一调仓日与 horizon。",
                    RuntimeWarning, stacklevel=2)

        # 次日执行价模式（execution_split）：执行日的收益拆为
        #   隔夜段（旧权重，Fill(E)/C(E-1)-1）+ 日内段（新权重，C(E)/Fill(E)-1）
        # 非执行日的隔夜面板=close-to-close、日内面板=0。仅支持 h=1。
        if execution_split is not None and horizon != 1:
            raise NotImplementedError(
                "execution_split（次日执行价模式）仅支持 horizon=1；"
                "h>1 的区间几何均摊结算与执行价分段不兼容")
        on_values = None
        id_values = None
        if execution_split is not None:
            on_panel, id_panel = execution_split
            on_values = on_panel.reindex(index=dates, columns=codes).to_numpy()
            id_values = id_panel.reindex(index=dates, columns=codes).to_numpy()

        # 结算-调仓顺序：
        # h=1（收益面板按惯例传未 shift 的 close.pct_change()，第 i 行是 i-1→i 收益）：
        #   先结算后调仓——当日收益由上一调仓日设定的权重赚取，daily_returns[t]
        #   与指数 pct_change[t] 标签严格对齐，beta/alpha 不失真；调仓日收盘换仓，
        #   新权重次日生效。
        # h>1（收益面板传 forward_returns(close,h)，第 i 行是 i→i+h 段累计）：
        #   区间首日先用当日因子换仓定权（成本计入当日），随后整个区间按段收益的
        #   几何日均摊复利。
        active_interval_end = -1   # 当前 h>1 区间的排他终点行号
        interval_daily_equiv = 0.0
        for i in range(n_days):
            cap_before = capital

            # 1a) h=1 结算：当前权重赚当日收益。
            if horizon == 1:
                if on_values is not None:
                    # 执行日=隔夜段 Fill/C(-1)（旧权重结算到执行价）；
                    # 非执行日=close-to-close（on 面板已内置）。
                    gross_ret = float(np.nansum(current_weights * on_values[i]))
                else:
                    gross_ret = float(np.nansum(current_weights * rp_values[i]))
                capital *= (1 + gross_ret)

            # 1b) 调仓（h=1 在结算之后；h>1 在区间结算之前，保证段收益用新权重）
            if dates[i] in rebalance_days and (i < n_days - 1 or allow_last_rebalance):
                step = rebalance_step(
                    date=dates[i],
                    codes=codes,
                    factor_row=fp.iloc[i],
                    current_weights=current_weights,
                    capital=capital,
                    strategy=self.strategy,
                    costs=self.costs,
                    buy_row=buyable_values[i] if buyable_values is not None else None,
                    sell_row=sellable_values[i] if sellable_values is not None else None,
                    price_row=price_values[i] if price_values is not None else None,
                    lot_size=lot_size,
                    adv_row=adv_values[i] if adv_values is not None else None,
                    vol_row=vol_values[i] if vol_values is not None else None,
                    deleverage=self.deleverage,
                    short_costs=self.short_costs,
                )
                turnover_arr[i] = step.turnover
                impact_arr[i] = step.impact_cost
                cost_arr[i] = step.cost
                capital -= step.cost
                current_weights = step.weights

            # 1b+) 次日执行价模式：换仓后新权重结算执行日日内段 C/Fill - 1
            if id_values is not None and horizon == 1:
                r_intra = float(np.nansum(current_weights * id_values[i]))
                capital *= (1 + r_intra)

            # 1c) h>1 区间结算：首日以新权重预计算整段均摊收益，区间内逐日复利
            if horizon > 1:
                if i in fwd_starts:
                    span = fwd_starts[i] - i
                    seg_gross = float(np.nansum(current_weights * rp_values[i]))
                    interval_daily_equiv = (
                        (1.0 + seg_gross) ** (1.0 / span) - 1.0 if span > 0 else seg_gross
                    )
                    active_interval_end = fwd_starts[i]
                    capital *= (1 + interval_daily_equiv)
                elif i < active_interval_end:
                    capital *= (1 + interval_daily_equiv)

            # 2) 记录持仓权重（每日都记，非仅调仓日——下游 metrics/监控依赖真实持仓；
            #    此前只记调仓日、其余天为 0 行，导致 avg_turnover 等指标失真）
            weights_arr[i] = current_weights

            # 3) 空头腿成本：按日计提借券费（基于当日持仓）。
            long_exp = max(0.0, current_weights[current_weights > 0].sum())
            short_exp = np.abs(current_weights[current_weights < 0].sum())
            long_arr[i] = long_exp
            short_arr[i] = short_exp
            margin_arr[i] = self.short_costs.margin_usage(long_exp, short_exp)
            fee = self.short_costs.daily_borrow_fee(short_exp, capital)
            capital -= fee
            borrow_fee_arr[i] = fee

            # 4) 净日收益，与 equity_curve 严格一致。
            daily_ret_arr[i] = (capital / cap_before - 1.0) if cap_before > 0 else 0.0
            equity_arr[i] = capital

        # 转 pandas
        daily_rets = pd.Series(daily_ret_arr, index=dates, name="portfolio_return")
        equity_curve = pd.Series(equity_arr / self.initial_capital, index=dates, name="equity")
        turnover_s = pd.Series(turnover_arr, index=dates, name="turnover")
        cost_s = pd.Series(cost_arr, index=dates, name="cost")
        impact_s = pd.Series(impact_arr, index=dates, name="impact_cost")
        borrow_fee_s = pd.Series(borrow_fee_arr, index=dates, name="borrow_fee")
        margin_s = pd.Series(margin_arr, index=dates, name="margin_usage")
        long_s = pd.Series(long_arr, index=dates, name="long_exposure")
        short_s = pd.Series(short_arr, index=dates, name="short_exposure")
        weights_df = pd.DataFrame(weights_arr, index=dates, columns=codes)

        return BacktestResult(
            daily_returns=daily_rets,
            weights_history=weights_df,
            equity_curve=equity_curve,
            turnover_series=turnover_s,
            cost_series=cost_s,
            impact_cost_series=impact_s,
            borrow_fee_series=borrow_fee_s,
            margin_usage_series=margin_s,
            long_exposure_series=long_s,
            short_exposure_series=short_s,
            config={
                "strategy": self.strategy.name,
                "rebalance_freq": self.rebalance_freq,
                "initial_capital": self.initial_capital,
                "short_borrow_rate": self.short_costs.borrow_rate,
                "short_margin_ratio": self.short_costs.margin_ratio,
                "deleverage": self.deleverage,
                "impact_model": (
                    "sqrt" if self.costs.impact is not None else "none"
                ),
                "lot_size": lot_size,
            },
        )

    def _get_rebalance_days(self, dates: pd.DatetimeIndex) -> set:
        """根据频率返回调仓日集合（唯一真源：:mod:`backtest.calendar`）。"""
        return set(rebalance_days(dates, self.rebalance_freq))


def build_execution_split(
    fill: pd.DataFrame,
    close: pd.DataFrame,
    rebalance_days: set,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """构建次日执行价模式的 (隔夜收益, 执行日日内收益) 面板，供
    ``VectorBacktest.run(execution_split=...)`` 使用。

    执行日 E = 调仓日 T 的次一交易日（T 收盘出信号，E 开盘/VWAP 执行）：
      隔夜面板[E] = Fill(E)/C(T) - 1    旧权重结算到执行价
      日内面板[E] = C(E)/Fill(E) - 1    新权重的 E 日内收益
      非执行日：隔夜 = C/C(-1) - 1，日内 = 0

    fill: 执行价面板（次日开盘价，或次日 VWAP = amount/volume × 后复权因子），
          与 close 同索引同列。调仓日为窗口最后一天（无次日）时跳过。
    """
    days = list(close.index)
    pos = {d: i for i, d in enumerate(days)}
    on = close / close.shift(1) - 1.0
    idr = pd.DataFrame(0.0, index=close.index, columns=close.columns)
    for t in sorted(rebalance_days):
        if t not in pos:
            continue
        i = pos[t]
        if i + 1 >= len(days):
            continue
        e = days[i + 1]
        if e not in fill.index:
            continue
        f = fill.loc[e]
        on.loc[e] = f / close.loc[t] - 1.0
        idr.loc[e] = close.loc[e] / f - 1.0
    return on.astype(np.float32), idr.astype(np.float32)
