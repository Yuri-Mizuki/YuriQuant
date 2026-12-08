import { MetricStrip } from "./ui";
import type { LiveAccount } from "../types";
import type { MetricItem } from "../utils/metrics";
import type { rangeStats } from "../utils/series";
import { fmtMoney, fmtNum, fmtPct, fmtSignedPct, signClass } from "../utils/format";

const dateOf = (v: unknown) => (v ? String(v) : "—");

/** 账户状态行：调仓/重估等状态属于「账户信息」，不占指标槽位。 */
export function accountMetaLine(acc: LiveAccount): string {
  const base =
    acc.kind === "alpha"
      ? `调仓 ${dateOf(acc.meta.exec_date)} · 重估 ${dateOf(acc.meta.mark_date)}`
      : acc.kind === "etf"
        ? `信号 ${dateOf(acc.meta.signal_date)} · 调仓 ${dateOf(acc.meta.asof_rebalance)}`
        : `更新 ${dateOf(acc.meta.asof)}`;
  const pendingTag = acc.meta.has_pending_orders
    ? ` · 待执行单（信号 ${dateOf(acc.meta.pending_signal_date)}，下一交易日开盘成交）`
    : "";
  // 信号面板缺日提示（增量账本仅在调仓日强制需要信号，非调仓日估值不受影响）
  const missN = Number(acc.meta.signal_missing_n);
  const missDs = (acc.meta.signal_missing_dates as string[] | undefined) ?? [];
  if (Number.isFinite(missN) && missN > 0) {
    const head = missDs.slice(0, 3).join("、");
    const more = missDs.length > 3 ? ` 等 ${missN} 天` : "";
    return `${base}${pendingTag} · ⚠️ 信号面板落后 ${missN} 个交易日（${head}${more}）`;
  }
  const lag = Number(acc.meta.signal_lag_days);
  return Number.isFinite(lag) && lag > 3
    ? `${base}${pendingTag} · ⚠️ 信号止于 ${dateOf(acc.meta.signal_panel_date)}（滞后 ${lag} 天）`
    : `${base}${pendingTag}`;
}

/** 账户指标：融合实盘净值统计与仓位/资金状态（聚宽风格顶部紧凑栏）。 */
export function accountMetricItems(acc: LiveAccount, eqStats?: ReturnType<typeof rangeStats> | null): MetricItem[] {
  const nHold = Number(acc.meta.n_holdings ?? acc.holdings.length);
  if (acc.kind === "alpha") {
    const ovRaw = Number(acc.meta.overlay_weight);
    const hasOv = Number.isFinite(ovRaw) && ovRaw > 0;
    const ovName = acc.meta.overlay ? String(acc.meta.overlay) : "overlay";
    const isCut = hasOv && ovRaw < 0.999;
    const cashRatio = typeof acc.meta.cash_ratio === "number" ? acc.meta.cash_ratio : null;
    const posRatio = cashRatio == null ? null : Math.max(0, 1 - cashRatio);
    const mddSub =
      eqStats?.mddStart && eqStats?.mddEnd ? `${eqStats.mddStart.slice(2)} ~ ${eqStats.mddEnd.slice(2)}` : undefined;
    const totalRet = eqStats?.ret ?? (typeof acc.meta.portfolio_ret === "number" ? acc.meta.portfolio_ret : null);
    return [
      {
        label: "累计收益",
        value: fmtSignedPct(totalRet),
        tone: signClass(totalRet) as MetricItem["tone"],
        sub: acc.meta.since ? `自 ${String(acc.meta.since)}` : undefined,
      },
      ...(eqStats
        ? [
            {
              label: "年化收益",
              value: fmtSignedPct(eqStats.ann, 1),
              tone: signClass(eqStats.ann) as MetricItem["tone"],
            },
            { label: "夏普比率", value: fmtNum(eqStats.sharpe, 2) },
            {
              label: "最大回撤",
              value: eqStats.mdd == null ? "—" : fmtPct(Math.abs(eqStats.mdd), 1),
              sub: mddSub,
            },
          ]
        : []),
      {
        label: "仓位占比",
        value: fmtPct(posRatio, 1),
        sub: cashRatio != null ? `现金 ${fmtPct(cashRatio, 1)}` : undefined,
      },
      {
        label: "账户本金",
        value: fmtMoney(acc.meta.capital),
        sub: `当前持仓 ${nHold} 只`,
      },
      ...(hasOv
        ? [
            {
              label: "策略风控仓位",
              value: fmtPct(ovRaw, 0),
              tone: (isCut ? "warn" : "") as MetricItem["tone"],
              sub: isCut ? `${ovName} 过热降仓` : `${ovName} 满仓运行`,
            },
          ]
        : []),
    ];
  }
  if (acc.kind === "etf") {
    return [
      { label: "当前持仓", value: `${nHold} 只` },
      { label: "账户本金", value: fmtMoney(acc.meta.capital) },
      { label: "候选 ETF 池", value: `${String(acc.meta.pool_size || 50)} 只` },
    ];
  }
  return [
    { label: "当前持仓", value: `${nHold} 只`, sub: "在途事件持仓" },
    { label: "账户本金", value: fmtMoney(acc.meta.capital) },
    { label: "可用现金", value: fmtMoney(acc.meta.cash) },
  ];
}

export function AccountMetrics({
  account,
  eqStats,
}: {
  account: LiveAccount;
  eqStats?: ReturnType<typeof rangeStats> | null;
}) {
  return <MetricStrip items={accountMetricItems(account, eqStats)} flat auto />;
}

export function HoldingsTable({ account }: { account: LiveAccount }) {
  const acc = account;

  if (acc.kind === "alpha") {
    return (
      <div className="table-wrap">
        <table className="dt">
          <thead>
            <tr>
              <th>#</th>
              <th>代码</th>
              <th>名称</th>
              <th>行业</th>
              <th className="right">股数</th>
              <th className="right">成交价</th>
              <th className="right">最新价</th>
              <th className="right">市值</th>
              <th className="right">权重</th>
              <th className="right">收益</th>
              <th className="right">盈亏</th>
            </tr>
          </thead>
          <tbody>
            {acc.holdings.map((h, i) => (
              <tr key={i}>
                <td className="num muted">{String(h.rank ?? i + 1)}</td>
                <td className="num">{String(h.code ?? "")}</td>
                <td style={{ fontWeight: 600 }}>{String(h.name ?? "")}</td>
                <td className="muted">{String(h.industry ?? "")}</td>
                <td className="right num">{String(h.shares ?? "")}</td>
                <td className="right num">{typeof h.open_exec === "number" ? h.open_exec.toFixed(2) : "—"}</td>
                <td className="right num">{typeof h.last_close === "number" ? h.last_close.toFixed(2) : "—"}</td>
                <td className="right num">{fmtMoney(h.mv)}</td>
                <td className="right num">{fmtPct(h.weight_actual, 1)}</td>
                <td className={`right num ${signClass(h.ret_since_exec)}`} style={{ fontWeight: 600 }}>
                  {fmtSignedPct(h.ret_since_exec)}
                </td>
                <td className={`right num ${signClass(h.pnl)}`}>{fmtMoney(h.pnl)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    );
  }

  if (acc.kind === "etf") {
    return (
      <div className="table-wrap">
        <table className="dt">
          <thead>
            <tr>
              <th>代码</th>
              <th>名称</th>
              <th>类别</th>
              <th className="right">权重</th>
              <th className="right">金额(万)</th>
              <th className="right">日均额(亿)</th>
              <th className="right">拥挤度</th>
              <th className="right">折溢价</th>
              <th>状态</th>
            </tr>
          </thead>
          <tbody>
            {acc.holdings.map((h, i) => (
              <tr key={i}>
                <td className="num">{String(h.code ?? "")}</td>
                <td style={{ fontWeight: 600 }}>{String(h.name ?? "")}</td>
                <td className="muted">{String(h.category ?? "")}</td>
                <td className="right num" style={{ fontWeight: 600 }}>{String(h.weight ?? "")}</td>
                <td className="right num">{String(h.amount_wan ?? "")}</td>
                <td className="right num">{String(h.amt60_yi ?? "")}</td>
                <td className="right num">{String(h.crowd_pct ?? "")}</td>
                <td className="right num">{String(h.prem20 ?? "")}</td>
                <td><span className="badge active">{String(h.flag ?? "OK")}</span></td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    );
  }

  return (
    <div className="table-wrap">
      <table className="dt">
        <thead>
          <tr>
            <th>代码</th>
            <th>名称</th>
            <th>买入日</th>
            <th>卖出日</th>
            <th className="right">股数</th>
            <th className="right">参考价</th>
            <th className="right">增持强度</th>
          </tr>
        </thead>
        <tbody>
          {acc.holdings.map((h, i) => (
            <tr key={i}>
              <td className="num">{String(h.code ?? "")}</td>
              <td style={{ fontWeight: 600 }}>{String(h.name ?? "")}</td>
              <td className="num">{String(h.buy_date ?? "")}</td>
              <td className="num">{String(h.sell_date ?? "")}</td>
              <td className="right num">{String(h.shares ?? "")}</td>
              <td className="right num">{typeof h.price === "number" ? h.price.toFixed(2) : "—"}</td>
              <td className="right num up">{typeof h.strength === "number" ? h.strength.toFixed(2) : "—"}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

/** 兼容旧用法：账户状态 + 指标 + 持仓表。 */
