"""模拟交易持久化增量账本（Append-Only Paper Ledger）。

设计
----
将「模拟交易」与「全历史批处理回测」解耦，但**共享同一套单步执行规则**：

- **共享规则**：策略选股（``strategy.get_weights_at``）、涨跌停/停牌单边冻结
  （:func:`backtest.engine._apply_tradability_constraints`）、整手向零取整
  （:func:`backtest.engine._apply_lot_rounding`）、交易成本（:class:`TransactionCosts`
  含时变印花税与冲击模型）。
- **独立状态推进**：
  1. **不重放全历史**：历史持仓、成交、每日净值只追加、永不因后续拉取新数据而改写；
  2. **按真实交易日历推进**：严格以市场交易日历为主轴，彻底脱离「信号面板行号 +1」；
  3. **两阶段挂单/成交**：T 日收盘若命中调仓日，立即生成 ``pending`` 待执行单
     （哪怕 T 是数据最后一根 K 线，盘后立即可见明早下单清单）；T+1 日开盘按真实
     开盘价与当日可交易掩码成交、扣费、入账，并处理除权除息（现金分红入现金、
     送转股增股数）。
"""
from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from backtest.costs import TransactionCosts
from backtest.engine import apply_lot_rounding, apply_tradability_constraints


class MissingSignalError(RuntimeError):
    """调仓信号日缺少有效信号截面时抛出（拒绝静默跳日或顺延）。"""


@dataclass
class Position:
    """单只持仓记录（未复权真实股数与成本价）。"""

    code: str
    shares: int
    avg_cost: float
    exec_date: str
    target_weight: float = 0.0
    last_close: float = 0.0


@dataclass
class PendingOrder:
    """T 日盘后生成的待执行调仓单（在真实下一个交易日 T+1 开盘执行）。"""

    signal_date: str
    reason: str
    overlay_weight: float
    target_weights: dict[str, float]
    ref_prices: dict[str, float]
    expected_exec_date: str | None = None


@dataclass
class TradeRecord:
    """不可变单笔成交记录。"""

    date: str
    signal_date: str
    code: str
    side: str          # "BUY" | "SELL"
    shares: int
    price: float
    amount: float
    cost: float
    reason: str = ""


@dataclass
class EquityRecord:
    """不可变逐日净值快照（只追加不改写老行）。"""

    date: str
    nav: float
    dd: float
    equity: float
    cash: float
    invested_ratio: float


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def _fmt_date(d) -> str:
    return pd.Timestamp(d).strftime("%Y-%m-%d")


@dataclass
class PaperLedger:
    """持久化模拟盘账本状态机。"""

    tier: str
    initial_capital: float
    lot_size: int = 100
    account_start: str | None = None
    last_date: str | None = None
    last_exec_date: str | None = None
    last_signal_date: str | None = None
    cash: float | None = None
    peak_nav: float = 1.0
    positions: dict[str, Position] = field(default_factory=dict)
    pending: PendingOrder | None = None
    last_inner_weights: dict[str, float] = field(default_factory=dict)
    last_overlay_weight: float | None = None
    applied_ex_dates: list[str] = field(default_factory=list)
    equity_history: list[EquityRecord] = field(default_factory=list)
    trades: list[TradeRecord] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.initial_capital = float(self.initial_capital)
        self.lot_size = int(self.lot_size)
        if self.cash is None:
            self.cash = self.initial_capital
        else:
            self.cash = float(self.cash)
        if self.peak_nav <= 0:
            self.peak_nav = 1.0

    # ---- 序列化 ----
    def to_dict(self) -> dict[str, Any]:
        return {
            "version": 1,
            "tier": self.tier,
            "initial_capital": self.initial_capital,
            "lot_size": self.lot_size,
            "account_start": self.account_start,
            "last_date": self.last_date,
            "last_exec_date": self.last_exec_date,
            "last_signal_date": self.last_signal_date,
            "cash": self.cash,
            "peak_nav": self.peak_nav,
            "positions": {k: asdict(v) for k, v in sorted(self.positions.items())},
            "pending": asdict(self.pending) if self.pending is not None else None,
            "last_inner_weights": {
                str(k): float(v) for k, v in sorted(self.last_inner_weights.items())
            },
            "last_overlay_weight": self.last_overlay_weight,
            "applied_ex_dates": list(self.applied_ex_dates),
            "equity_history": [asdict(r) for r in self.equity_history],
            "trades": [asdict(r) for r in self.trades],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "PaperLedger":
        positions = {
            str(k): Position(**v) for k, v in (data.get("positions") or {}).items()
        }
        pend_raw = data.get("pending")
        pending = PendingOrder(**pend_raw) if pend_raw else None
        eq_hist = [EquityRecord(**r) for r in (data.get("equity_history") or [])]
        trades = [TradeRecord(**r) for r in (data.get("trades") or [])]
        return cls(
            tier=str(data["tier"]),
            initial_capital=float(data["initial_capital"]),
            lot_size=int(data.get("lot_size", 100)),
            account_start=data.get("account_start"),
            last_date=data.get("last_date"),
            last_exec_date=data.get("last_exec_date"),
            last_signal_date=data.get("last_signal_date"),
            cash=float(data.get("cash", data["initial_capital"])),
            peak_nav=float(data.get("peak_nav", 1.0)),
            positions=positions,
            pending=pending,
            last_inner_weights={
                str(k): float(v) for k, v in (data.get("last_inner_weights") or {}).items()
            },
            last_overlay_weight=(
                None if data.get("last_overlay_weight") is None
                else float(data["last_overlay_weight"])
            ),
            applied_ex_dates=list(data.get("applied_ex_dates") or []),
            equity_history=eq_hist,
            trades=trades,
        )

    def save(self, path: str | Path) -> Path:
        p = Path(path)
        _atomic_write_text(p, json.dumps(self.to_dict(), ensure_ascii=False, indent=2))
        return p

    @classmethod
    def load(cls, path: str | Path) -> "PaperLedger":
        p = Path(path)
        return cls.from_dict(json.loads(p.read_text(encoding="utf-8")))

    # ---- 单日状态推进（只向前，永不修改历史） ----
    def _apply_dividends(
        self,
        ds: str,
        dividends: list[tuple[str, float, float]] | None,
    ) -> None:
        if not dividends:
            return
        seen = set(self.applied_ex_dates)
        for code, cash_ps, bonus_rate in dividends:
            code = str(code)
            if code not in self.positions:
                continue
            key = f"{code}|{ds}"
            if key in seen:
                continue
            pos = self.positions[code]
            if pos.shares <= 0:
                continue
            c_ps = float(cash_ps) if (cash_ps is not None and np.isfinite(cash_ps)) else 0.0
            b_rt = float(bonus_rate) if (bonus_rate is not None and np.isfinite(bonus_rate)) else 0.0
            if c_ps > 0:
                self.cash += pos.shares * c_ps
            if b_rt > 0:
                total_cost = pos.shares * pos.avg_cost
                new_shares = int(round(pos.shares * (1.0 + b_rt)))
                if new_shares > 0:
                    pos.shares = new_shares
                    pos.avg_cost = total_cost / new_shares
            self.applied_ex_dates.append(key)
            seen.add(key)

    def _execute_pending(
        self,
        ts: pd.Timestamp,
        ds: str,
        *,
        open_row: pd.Series,
        close_row: pd.Series,
        costs: TransactionCosts,
        buyable_row: pd.Series | None = None,
        sellable_row: pd.Series | None = None,
        adv_row: pd.Series | None = None,
        vol_row: pd.Series | None = None,
        etf_codes: set[str] | None = None,
        etf_cost_one_way: float = 5e-4,
    ) -> list[TradeRecord]:
        """在执行日 E（T+1 开盘）执行待成交单，共享回测引擎的掩码/整手/成本原语。"""
        pend = self.pending
        assert pend is not None
        codes = pd.Index(sorted(set(self.positions.keys()) | set(pend.target_weights.keys())))
        if len(codes) == 0:
            self.last_exec_date = ds
            self.last_signal_date = pend.signal_date
            self.pending = None
            return []

        n = len(codes)
        cur_shares = np.array(
            [self.positions[c].shares if c in self.positions else 0 for c in codes],
            dtype=np.int64,
        )

        # 成交价 = 当日未复权开盘价（停牌/缺失时回退收盘或上日收盘用于估值）
        exec_px = np.full(n, np.nan, dtype=np.float64)
        valid_exec = np.zeros(n, dtype=bool)
        for i, c in enumerate(codes):
            op = open_row.get(c, np.nan) if open_row is not None else np.nan
            if pd.notna(op) and np.isfinite(op) and float(op) > 0:
                exec_px[i] = float(op)
                valid_exec[i] = True
            else:
                cl = close_row.get(c, np.nan) if close_row is not None else np.nan
                if pd.notna(cl) and np.isfinite(cl) and float(cl) > 0:
                    exec_px[i] = float(cl)
                elif c in self.positions and self.positions[c].last_close > 0:
                    exec_px[i] = float(self.positions[c].last_close)

        # 定量参考价 = T 日未复权收盘价（与回测 close_raw.shift(1) 一致，无前视）
        size_px = np.full(n, np.nan, dtype=np.float64)
        for i, c in enumerate(codes):
            rp = pend.ref_prices.get(c, np.nan)
            if pd.notna(rp) and np.isfinite(rp) and float(rp) > 0:
                size_px[i] = float(rp)
            elif np.isfinite(exec_px[i]) and exec_px[i] > 0:
                size_px[i] = exec_px[i]

        mv_open = float(np.nansum(np.where(np.isfinite(exec_px), cur_shares * exec_px, 0.0)))
        equity_open = float(self.cash) + mv_open
        if equity_open <= 0:
            self.last_exec_date = ds
            self.last_signal_date = pend.signal_date
            self.pending = None
            return []

        cur_w = np.where(np.isfinite(exec_px), cur_shares * exec_px / equity_open, 0.0)
        raw_tgt_w = np.array([float(pend.target_weights.get(c, 0.0)) for c in codes], dtype=np.float64)

        def _bool_arr(s: pd.Series | None) -> np.ndarray | None:
            if s is None:
                return None
            return s.reindex(codes).fillna(True).to_numpy(dtype=bool)

        buy_arr = _bool_arr(buyable_row)
        sell_arr = _bool_arr(sellable_row)
        # 无开盘价（停牌等）不可买卖
        if buy_arr is None:
            buy_arr = valid_exec.copy()
        else:
            buy_arr = buy_arr & valid_exec
        if sell_arr is None:
            sell_arr = valid_exec.copy()
        else:
            sell_arr = sell_arr & valid_exec

        # 1) 共享回测单边可交易约束
        constrained_w = apply_tradability_constraints(raw_tgt_w, cur_w, buy_arr, sell_arr)

        # 2) 共享回测整手取整（按 T 日收盘价 + 当前真实账户总资产定量）
        lot = max(1, int(self.lot_size))
        rounded_w = apply_lot_rounding(
            constrained_w, size_px, equity_open, lot, current=cur_w,
        )

        # 3) 转为真实整数股数，严格尊重单边冻结与缺价冻结
        tgt_shares = np.zeros(n, dtype=np.int64)
        for i in range(n):
            if not valid_exec[i]:
                tgt_shares[i] = cur_shares[i]
                continue
            if constrained_w[i] <= 1e-12:
                tgt_shares[i] = 0 if sell_arr[i] else cur_shares[i]
                continue
            if not (np.isfinite(size_px[i]) and size_px[i] > 0):
                tgt_shares[i] = cur_shares[i]
                continue
            sh = int(np.trunc(rounded_w[i] * equity_open / size_px[i] / lot + 1e-9) * lot)
            if not buy_arr[i] and sh > cur_shares[i]:
                sh = int(cur_shares[i])
            if not sell_arr[i] and sh < cur_shares[i]:
                sh = int(cur_shares[i])
            tgt_shares[i] = max(0, sh)

        adv_arr = (
            adv_row.reindex(codes).to_numpy(dtype=float)
            if (costs.impact is not None and adv_row is not None) else None
        )
        vol_arr = (
            vol_row.reindex(codes).to_numpy(dtype=float)
            if (costs.impact is not None and vol_row is not None) else None
        )

        etf_set = {str(c) for c in (etf_codes or ())}
        is_etf = np.array([str(c) in etf_set for c in codes], dtype=bool)
        has_etf = bool(is_etf.any())

        def _calc_cash_and_fee(
            sh_vec: np.ndarray,
        ) -> tuple[float, float, float, float, float, np.ndarray]:
            delta = sh_vec - cur_shares
            px_safe = np.where(valid_exec, exec_px, 0.0)
            sell_val = float(np.sum(np.maximum(-delta, 0) * px_safe))
            buy_val = float(np.sum(np.maximum(delta, 0) * px_safe))
            new_w = np.where(np.isfinite(exec_px), sh_vec * exec_px / equity_open, 0.0)
            if has_etf:
                stk_mask = ~is_etf
                stk_cur_w = cur_w[stk_mask]
                stk_new_w = new_w[stk_mask]
                stk_to = float(np.abs(stk_new_w - stk_cur_w).sum() / 2.0)
                if stk_mask.any() and stk_to > 0:
                    if adv_arr is not None and vol_arr is not None:
                        stock_fee = float(costs.calc(
                            stk_cur_w, stk_new_w, stk_to, equity_open,
                            adv=adv_arr[stk_mask], vol=vol_arr[stk_mask], date=ts,
                        ))
                    else:
                        stock_fee = float(costs.calc(
                            stk_cur_w, stk_new_w, stk_to, equity_open, date=ts,
                        ))
                else:
                    stock_fee = 0.0
                etf_notional = float(np.sum(np.abs(delta[is_etf]) * px_safe[is_etf]))
                etf_fee = etf_notional * float(etf_cost_one_way)
                turnover = float(np.abs(new_w - cur_w).sum() / 2.0)
            else:
                turnover = float(np.abs(new_w - cur_w).sum() / 2.0)
                if adv_arr is not None and vol_arr is not None:
                    stock_fee = float(costs.calc(cur_w, new_w, turnover, equity_open,
                                                 adv=adv_arr, vol=vol_arr, date=ts))
                else:
                    stock_fee = float(costs.calc(cur_w, new_w, turnover, equity_open, date=ts))
                etf_fee = 0.0
            fee = stock_fee + etf_fee
            rem_cash = float(self.cash) + sell_val - buy_val - fee
            return rem_cash, fee, stock_fee, etf_fee, turnover, new_w

        # 4) 防穿仓保护：T+1 高开可能导致按 T 收盘价估算的手数超出现金，逐手缩减买入单
        rem_cash, fee, stock_fee, etf_fee, _turnover, new_w = _calc_cash_and_fee(tgt_shares)
        while rem_cash < -1e-6:
            buyable_idx = [i for i in range(n) if tgt_shares[i] - cur_shares[i] >= lot]
            if not buyable_idx:
                break
            # 优先缩减目标权重最小（并列取单价最高）的买入单，保留核心仓位
            victim = min(buyable_idx, key=lambda i: (raw_tgt_w[i], -exec_px[i]))
            tgt_shares[victim] -= lot
            rem_cash, fee, stock_fee, etf_fee, _turnover, new_w = _calc_cash_and_fee(tgt_shares)

        # 5) 落账更新持仓、现金与成交流水
        delta = tgt_shares - cur_shares
        notionals = np.abs(delta) * np.where(valid_exec, exec_px, 0.0)
        stk_notional = float(notionals[~is_etf].sum()) if has_etf else float(notionals.sum())
        etf_notional_tot = float(notionals[is_etf].sum()) if has_etf else 0.0
        day_trades: list[TradeRecord] = []

        # 先卖后买排序记流水
        order_idx = sorted(range(n), key=lambda i: (0 if delta[i] < 0 else 1, codes[i]))
        for i in order_idx:
            dsh = int(delta[i])
            if dsh == 0:
                continue
            c = str(codes[i])
            px = float(exec_px[i])
            amt = abs(dsh) * px
            if has_etf and is_etf[i]:
                alloc_cost = (etf_fee * amt / etf_notional_tot) if etf_notional_tot > 0 else 0.0
            else:
                alloc_cost = (stock_fee * amt / stk_notional) if stk_notional > 0 else 0.0
            day_trades.append(TradeRecord(
                date=ds,
                signal_date=pend.signal_date,
                code=c,
                side="SELL" if dsh < 0 else "BUY",
                shares=abs(dsh),
                price=px,
                amount=amt,
                cost=alloc_cost,
                reason=pend.reason,
            ))

        new_positions: dict[str, Position] = {}
        for i, c in enumerate(codes):
            c = str(c)
            sh = int(tgt_shares[i])
            if sh <= 0:
                continue
            dsh = int(delta[i])
            old = self.positions.get(c)
            px = float(exec_px[i]) if np.isfinite(exec_px[i]) else (old.avg_cost if old else 0.0)
            if old is None:
                avg_cost = px
                exec_d = ds
            elif dsh > 0:
                avg_cost = (old.shares * old.avg_cost + dsh * px) / sh
                exec_d = ds
            elif dsh < 0:
                avg_cost = old.avg_cost
                exec_d = ds
            else:
                avg_cost = old.avg_cost
                exec_d = old.exec_date
            new_positions[c] = Position(
                code=c,
                shares=sh,
                avg_cost=float(avg_cost),
                exec_date=exec_d,
                target_weight=float(new_w[i]),
                last_close=float(old.last_close if old and old.last_close > 0 else px),
            )

        self.positions = new_positions
        self.cash = max(0.0, rem_cash) if abs(rem_cash) < 1e-6 else rem_cash
        self.trades.extend(day_trades)
        self.last_exec_date = ds
        self.last_signal_date = pend.signal_date
        self.pending = None
        return day_trades

    def advance_day(
        self,
        date,
        *,
        open_row: pd.Series,
        close_row: pd.Series,
        costs: TransactionCosts,
        buyable_row: pd.Series | None = None,
        sellable_row: pd.Series | None = None,
        adv_row: pd.Series | None = None,
        vol_row: pd.Series | None = None,
        dividends: list[tuple[str, float, float]] | None = None,
        trigger_rebalance: bool = False,
        trigger_overlay: bool = False,
        overlay_weight: float = 1.0,
        signal_row: pd.Series | None = None,
        st_row: pd.Series | None = None,
        suspended_row: pd.Series | None = None,
        strategy=None,
        target_weights_override: dict[str, float] | None = None,
        extra_target_weights: dict[str, float] | None = None,
        etf_codes: set[str] | None = None,
        etf_cost_one_way: float = 5e-4,
        next_trading_day=None,
    ) -> dict[str, Any]:
        """推进**一个**真实交易日。

        若 ``date <= self.last_date`` 直接返回 ``{"skipped": True}``，保证历史记录
        绝对不可变。若当日命中 ``trigger_rebalance`` 但缺少有效信号截面，在修改
        账本状态前直接抛出 :class:`MissingSignalError`（保持原子性）。
        """
        ts = pd.Timestamp(date)
        ds = _fmt_date(ts)
        if self.last_date is not None and ts <= pd.Timestamp(self.last_date):
            return {"date": ds, "skipped": True, "trades": []}

        # 预检：如果今日是选股调仓日，先确认信号与策略（或外部目标权重）就绪，避免半途落账
        clean_signal: pd.Series | None = None
        if trigger_rebalance and target_weights_override is None:
            if strategy is None:
                raise ValueError("trigger_rebalance=True 时必须传入 strategy 或 target_weights_override")
            if signal_row is None or signal_row.dropna().empty:
                raise MissingSignalError(
                    f"调仓信号日 {ds} 缺失有效信号截面，账本未推进（请先补齐当日信号）"
                )
            clean_signal = signal_row.copy()
            if st_row is not None and not st_row.empty:
                st_flag = st_row.reindex(clean_signal.index).fillna(False).astype(bool)
                clean_signal = clean_signal.where(~st_flag)
            if suspended_row is not None and not suspended_row.empty:
                susp_flag = suspended_row.reindex(clean_signal.index).fillna(False).astype(bool)
                clean_signal = clean_signal.where(~susp_flag)
            clean_signal = clean_signal.dropna()
            if clean_signal.empty:
                raise MissingSignalError(
                    f"调仓信号日 {ds} 剔除 ST/停牌后无有效信号，账本未推进"
                )

        # 1) 盘前除权除息
        self._apply_dividends(ds, dividends)

        # 2) 开盘执行昨日（或之前信号日）挂出的待成交单
        executed_trades: list[TradeRecord] = []
        if self.pending is not None and pd.Timestamp(self.pending.signal_date) < ts:
            executed_trades = self._execute_pending(
                ts, ds,
                open_row=open_row,
                close_row=close_row,
                costs=costs,
                buyable_row=buyable_row,
                sellable_row=sellable_row,
                adv_row=adv_row,
                vol_row=vol_row,
                etf_codes=etf_codes,
                etf_cost_one_way=etf_cost_one_way,
            )

        # 3) 收盘估值（Mark-to-Market）
        mv = 0.0
        for code, pos in self.positions.items():
            cl = close_row.get(code, np.nan) if close_row is not None else np.nan
            if pd.notna(cl) and np.isfinite(cl) and float(cl) > 0:
                pos.last_close = float(cl)
            mv += pos.shares * pos.last_close
        equity = float(self.cash) + mv
        nav = equity / self.initial_capital if self.initial_capital > 0 else 1.0
        self.peak_nav = max(self.peak_nav, nav)
        dd = nav / self.peak_nav - 1.0 if self.peak_nav > 0 else 0.0
        invested_ratio = mv / equity if equity > 0 else 0.0
        self.equity_history.append(EquityRecord(
            date=ds,
            nav=nav,
            dd=dd,
            equity=equity,
            cash=float(self.cash),
            invested_ratio=invested_ratio,
        ))
        if self.account_start is None:
            self.account_start = ds

        # 4) 盘后生成次日待执行单（末日也会产出 pending，不再被末日跳过吞掉）
        ow = float(overlay_weight)
        generated_pending = False
        if trigger_rebalance:
            if target_weights_override is not None:
                self.last_inner_weights = {
                    str(k): float(v) for k, v in target_weights_override.items()
                    if pd.notna(v) and abs(float(v)) > 1e-12
                }
            else:
                assert clean_signal is not None
                if hasattr(strategy, "seed_holdings"):
                    strategy.seed_holdings(set(self.positions.keys()) & set(clean_signal.index))
                inner = strategy.get_weights_at(ts, clean_signal)
                self.last_inner_weights = {
                    str(k): float(v) for k, v in inner.items()
                    if pd.notna(v) and abs(float(v)) > 1e-12
                }

        need_order = trigger_rebalance or (trigger_overlay and bool(self.last_inner_weights))
        if need_order:
            scaled = {
                c: w * ow for c, w in self.last_inner_weights.items()
                if abs(w * ow) > 1e-12
            }
            if extra_target_weights:
                for c, w in extra_target_weights.items():
                    if pd.notna(w) and abs(float(w)) > 1e-12:
                        scaled[str(c)] = scaled.get(str(c), 0.0) + float(w)
            ref_codes = set(scaled.keys()) | set(self.positions.keys())
            ref_prices: dict[str, float] = {}
            for c in sorted(ref_codes):
                cl = close_row.get(c, np.nan) if close_row is not None else np.nan
                if pd.notna(cl) and np.isfinite(cl) and float(cl) > 0:
                    ref_prices[c] = float(cl)
                elif c in self.positions and self.positions[c].last_close > 0:
                    ref_prices[c] = float(self.positions[c].last_close)
            reason = (
                "rebalance+overlay" if (trigger_rebalance and trigger_overlay)
                else ("rebalance" if trigger_rebalance else "overlay_rescale")
            )
            self.pending = PendingOrder(
                signal_date=ds,
                reason=reason,
                overlay_weight=ow,
                target_weights=scaled,
                ref_prices=ref_prices,
                expected_exec_date=(
                    _fmt_date(next_trading_day) if next_trading_day is not None else None
                ),
            )
            self.last_overlay_weight = ow
            generated_pending = True
        elif self.last_overlay_weight is None:
            self.last_overlay_weight = ow

        self.last_date = ds
        return {
            "date": ds,
            "skipped": False,
            "trades": executed_trades,
            "generated_pending": generated_pending,
            "equity": equity,
            "nav": nav,
        }

    # ---- 导出表 ----
    def equity_frame(self) -> pd.DataFrame:
        if not self.equity_history:
            return pd.DataFrame(columns=["date", "nav", "dd", "equity", "cash", "invested_ratio"])
        return pd.DataFrame([asdict(r) for r in self.equity_history])

    def trades_frame(self) -> pd.DataFrame:
        cols = ["date", "signal_date", "code", "side", "shares", "price", "amount", "cost", "reason"]
        if not self.trades:
            return pd.DataFrame(columns=cols)
        return pd.DataFrame([asdict(r) for r in self.trades])[cols]

    def current_equity(self) -> float:
        mv = sum(p.shares * p.last_close for p in self.positions.values())
        return float(self.cash) + mv

    def holdings_frame(
        self,
        names: dict[str, str] | None = None,
        industries: dict[str, str] | None = None,
    ) -> pd.DataFrame:
        """当前真实持仓明细（兼容 ``paper_run`` 与前端 ``HoldingsTable`` 列名）。"""
        cols = [
            "rank", "name", "industry", "weight_target", "price_ref", "shares",
            "amount", "weight_actual", "open_exec", "last_close", "mv",
            "pnl", "ret_since_exec",
        ]
        names = names or {}
        industries = industries or {}
        eq = self.current_equity()
        rows = []
        ordered = sorted(
            self.positions.values(),
            key=lambda p: (-(p.shares * p.last_close), p.code),
        )
        for p in ordered:
            cost = p.shares * p.avg_cost
            mv = p.shares * p.last_close
            rows.append({
                "code": p.code,
                "rank": np.nan,
                "name": names.get(p.code, ""),
                "industry": industries.get(p.code, ""),
                "weight_target": float(p.target_weight),
                "price_ref": float(p.avg_cost),
                "shares": int(p.shares),
                "amount": float(cost),
                "weight_actual": float(mv / eq) if eq > 0 else np.nan,
                "open_exec": float(p.avg_cost),
                "last_close": float(p.last_close),
                "mv": float(mv),
                "pnl": float(mv - cost),
                "ret_since_exec": (float(p.last_close / p.avg_cost - 1.0)
                                   if p.avg_cost > 0 and p.last_close > 0 else np.nan),
            })
        if not rows:
            return pd.DataFrame(columns=cols, index=pd.Index([], name="code"))
        return pd.DataFrame(rows).set_index("code")[cols]

    def pending_orders_frame(
        self,
        names: dict[str, str] | None = None,
        industries: dict[str, str] | None = None,
    ) -> pd.DataFrame:
        """待执行调仓单（T 日盘后供 T+1 开盘参考下单；无待执行单时返回空表）。"""
        cols = [
            "side", "name", "industry", "cur_shares", "target_shares",
            "delta_shares", "weight_target", "price_ref", "est_amount", "reason",
        ]
        if self.pending is None:
            return pd.DataFrame(columns=cols, index=pd.Index([], name="code"))
        names = names or {}
        industries = industries or {}
        eq = self.current_equity()
        lot = max(1, int(self.lot_size))
        codes = sorted(set(self.positions.keys()) | set(self.pending.target_weights.keys()))
        rows = []
        for c in codes:
            cur_sh = self.positions[c].shares if c in self.positions else 0
            w = float(self.pending.target_weights.get(c, 0.0))
            px = float(self.pending.ref_prices.get(c, np.nan))
            if w <= 1e-12:
                tgt_sh = 0
            elif np.isfinite(px) and px > 0 and eq > 0:
                tgt_sh = int(np.trunc(w * eq / px / lot) * lot)
            else:
                tgt_sh = cur_sh
            dsh = tgt_sh - cur_sh
            if dsh == 0 and cur_sh == 0:
                continue
            side = "BUY" if dsh > 0 else ("SELL" if dsh < 0 else "HOLD")
            rows.append({
                "code": c,
                "side": side,
                "name": names.get(c, ""),
                "industry": industries.get(c, ""),
                "cur_shares": int(cur_sh),
                "target_shares": int(tgt_sh),
                "delta_shares": int(dsh),
                "weight_target": w,
                "price_ref": px,
                "est_amount": float(abs(dsh) * px) if np.isfinite(px) else np.nan,
                "reason": self.pending.reason,
            })
        if not rows:
            return pd.DataFrame(columns=cols, index=pd.Index([], name="code"))
        df = pd.DataFrame(rows).set_index("code")[cols]
        order = df["side"].map({"SELL": 0, "BUY": 1, "HOLD": 2}).fillna(3)
        return df.assign(_o=order).sort_values(["_o", "weight_target"], ascending=[True, False]).drop(columns=["_o"])
