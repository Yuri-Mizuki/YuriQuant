import { useMemo, useState } from "react";
import type { EChartsOption } from "echarts";
import { EChart } from "../components/EChart";
import { Panel } from "../components/ui";
import { StrategyHeader, type StrategyMode } from "../components/StrategyHeader";
import { AccountMetrics, HoldingsTable, accountMetaLine } from "../components/AccountPanel";
import type { LiveAccount, OverviewData } from "../types";
import { fmtPct, fmtSignedPct, signClass } from "../utils/format";
import { DOWN, UP } from "../utils/colors";

interface Props {
  strategyKey: string;
  account: LiveAccount;
  overview: OverviewData;
  onMode: (m: StrategyMode) => void;
  onBack: () => void;
}

/** 模拟交易页面：单页自上而下 = 账户状态 → 期次记录 → 持仓明细 → 成交记录。 */
export function SimTradingPage({ strategyKey, account, overview, onMode, onBack }: Props) {
  const [pickTrade, setPickTrade] = useState("");
  const [pickSnap, setPickSnap] = useState("");

  const card = overview.cards.find((c) => c.key === strategyKey);
  const snapshots = account.history || [];
  const snapDate = snapshots.some((s) => s.date === pickSnap) ? pickSnap : snapshots[snapshots.length - 1]?.date || "";
  const snapshot = snapshots.find((s) => s.date === snapDate);

  const tradePeriods = account.trades || [];
  const tradeDate = tradePeriods.some((t) => t.date === pickTrade) ? pickTrade : tradePeriods[0]?.date || "";
  const tradeRows = tradePeriods.find((t) => t.date === tradeDate)?.rows || [];
  const shown = snapshot ? { ...account, meta: snapshot.meta, holdings: snapshot.holdings } : account;

  const equity = account.equity;
  const equityOption = useMemo<EChartsOption | null>(() => {
    if (!equity?.dates.length) return null;
    const rets = equity.values.map((v) => (v == null ? null : Number(((v - 1) * 100).toFixed(2))));
    return {
      tooltip: { trigger: "axis", valueFormatter: (v) => `${v}%` },
      legend: { top: 0, right: 0, itemWidth: 12, itemHeight: 2 },
      grid: [
        { left: 48, right: 20, top: 30, height: "58%" },
        { left: 48, right: 20, top: "78%", height: "16%" },
      ],
      xAxis: [
        { type: "category", data: equity.dates, boundaryGap: false, axisLabel: { show: false } },
        { type: "category", data: equity.dates, boundaryGap: false, gridIndex: 1 },
      ],
      yAxis: [
        { type: "value", scale: true, axisLabel: { formatter: "{value}%" } },
        { type: "value", gridIndex: 1, max: 0, axisLabel: { formatter: "{value}%" } },
      ],
      series: [
        {
          name: "账户净值",
          type: "line",
          data: rets,
          showSymbol: false,
          lineStyle: { width: 2, color: UP },
          itemStyle: { color: UP },
        },
        {
          name: "回撤",
          type: "line",
          xAxisIndex: 1,
          yAxisIndex: 1,
          data: equity.dd.map((v) => (v == null ? null : Number((v * 100).toFixed(2)))),
          showSymbol: false,
          lineStyle: { width: 1.2, color: DOWN },
          itemStyle: { color: DOWN },
          areaStyle: { color: "rgba(48,164,108,0.16)" },
        },
      ],
    };
  }, [equity]);

  return (
    <div>
      <StrategyHeader
        label={card?.label || strategyKey}
        kind={card?.kind}
        meta={accountMetaLine(account)}
        mode="sim"
        hasAccount
        onMode={onMode}
        onBack={onBack}
      />

      <AccountMetrics account={account} />

      {equityOption && (
        <Panel title="账户净值 · 回撤">
          <EChart option={equityOption} height={320} dark={false} />
          <div className="meta" style={{ marginTop: 8 }}>
            与「回测」页同一条链（同一策略、成本、整手、周频 overlay），净值含现金与交易成本。
          </div>
        </Panel>
      )}

      {snapshots.length > 0 && (
        <Panel title="期次记录">
          <div className="table-wrap">
            <table className="dt">
              <thead>
                <tr>
                  <th>期次</th>
                  <th>调仓日</th>
                  <th>重估日</th>
                  <th className="right">持仓数</th>
                  <th className="right">账户收益</th>
                  <th className="right">现金占比</th>
                </tr>
              </thead>
              <tbody>
                {[...snapshots].reverse().map((s) => (
                  <tr key={s.date}>
                    <td className="num">{s.date}</td>
                    <td className="num">{String(s.meta.exec_date ?? "—")}</td>
                    <td className="num">{String(s.meta.mark_date ?? "—")}</td>
                    <td className="right num">{String(s.meta.n_holdings ?? s.holdings.length)}</td>
                    <td className={`right num ${signClass(s.meta.portfolio_ret)}`}>
                      {fmtSignedPct(s.meta.portfolio_ret)}
                    </td>
                    <td className="right num">{fmtPct(s.meta.cash_ratio, 1)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          <div className="meta" style={{ marginTop: 10 }}>
            已沉淀 {snapshots.length} 期快照；收益均为**账户开仓以来**累计（不按期重置）。
            逐日账户权益即上方净值曲线（同一份 equity 序列）。
          </div>
        </Panel>
      )}

      {snapshots.length === 0 && (
        <div className="meta" style={{ marginBottom: 16 }}>该账户仅保留当期快照，尚未沉淀历史期次。</div>
      )}

      {account.pending_orders && account.pending_orders.length > 0 && (
        <Panel
          title={`待执行调仓单（信号 ${String(account.meta.pending_signal_date ?? "—")} · 下一交易日开盘成交）`}
        >
          <div className="table-wrap">
            <table className="dt">
              <thead>
                <tr>
                  <th>动作</th>
                  <th>代码</th>
                  <th>名称</th>
                  <th>行业</th>
                  <th className="right">现持</th>
                  <th className="right">目标</th>
                  <th className="right">变动</th>
                  <th className="right">参考价</th>
                  <th className="right">预估金额</th>
                  <th>原因</th>
                </tr>
              </thead>
              <tbody>
                {account.pending_orders.map((p, i) => {
                  const side = String(p.side ?? "").toUpperCase();
                  const badgeCls = side === "BUY" ? "active" : side === "SELL" ? "event" : "";
                  const sideLabel = side === "BUY" ? "买入" : side === "SELL" ? "卖出" : "持有";
                  const delta = Number(p.delta_shares ?? 0);
                  return (
                    <tr key={i}>
                      <td><span className={`badge ${badgeCls}`}>{sideLabel}</span></td>
                      <td className="num">{String(p.code ?? "")}</td>
                      <td style={{ fontWeight: 600 }}>{String(p.name ?? "")}</td>
                      <td className="muted">{String(p.industry ?? "")}</td>
                      <td className="right num">{String(p.cur_shares ?? 0)}</td>
                      <td className="right num">{String(p.target_shares ?? 0)}</td>
                      <td className={`right num ${delta > 0 ? "up" : delta < 0 ? "down" : "muted"}`}>
                        {delta > 0 ? `+${delta}` : String(delta)}
                      </td>
                      <td className="right num">
                        {typeof p.price_ref === "number" ? p.price_ref.toFixed(2) : "—"}
                      </td>
                      <td className="right num">
                        {typeof p.est_amount === "number" ? p.est_amount.toFixed(0) : "—"}
                      </td>
                      <td className="muted">{String(p.reason ?? "—")}</td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        </Panel>
      )}

      <Panel
        title="持仓明细"
        extra={
          snapshots.length > 1 ? (
            <select className="select num" value={snapDate} onChange={(e) => setPickSnap(e.target.value)}>
              {snapshots.map((s) => (
                <option key={s.date} value={s.date}>{s.date}</option>
              ))}
            </select>
          ) : undefined
        }
      >
        <div className="meta num" style={{ marginBottom: 10 }}>{accountMetaLine(shown)}</div>
        <HoldingsTable account={shown} />
      </Panel>

      <Panel
        title="成交记录"
        extra={
          tradePeriods.length > 0 ? (
            <select className="select num" value={tradeDate} onChange={(e) => setPickTrade(e.target.value)}>
              {tradePeriods.map((t) => (
                <option key={t.date} value={t.date}>{t.date}</option>
              ))}
            </select>
          ) : undefined
        }
      >
        {tradeRows.length > 0 ? (
          <div className="table-wrap">
            <table className="dt">
              <thead>
                <tr>
                  <th>方向</th>
                  <th>代码</th>
                  <th>名称</th>
                  <th className="right">股数</th>
                  <th className="right">{account.kind === "alpha" ? "成交价" : "参考价"}</th>
                  <th className="right">金额</th>
                  {account.kind !== "alpha" && <th className="right">增持强度</th>}
                  <th>{account.kind === "alpha" ? "信号日" : "卖出日"}</th>
                  <th>{account.kind === "alpha" ? "类型与费用" : "备注"}</th>
                </tr>
              </thead>
              <tbody>
                {tradeRows.map((r, i) => (
                  <tr key={i}>
                    <td>
                      <span className={`badge ${r.side === "buy" ? "active" : "event"}`}>
                        {r.side === "buy" ? "买入" : "卖出"}
                      </span>
                    </td>
                    <td className="num">{String(r.code ?? "")}</td>
                    <td style={{ fontWeight: 600 }}>{String(r.name ?? "")}</td>
                    <td className="right num">{String(r.shares ?? "")}</td>
                    <td className="right num">{typeof r.px_ref === "number" ? r.px_ref.toFixed(2) : "—"}</td>
                    <td className="right num">{typeof r.amount === "number" ? r.amount.toFixed(0) : "—"}</td>
                    {account.kind !== "alpha" && (
                      <td className="right num">{typeof r.strength === "number" ? r.strength.toFixed(2) : "—"}</td>
                    )}
                    <td className="num">{String(r.sell_date ?? r.buy_date ?? "—")}</td>
                    <td className="muted">{String(r.note ?? "—")}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        ) : account.orders && account.orders.length > 0 ? (
          <div className="table-wrap">
            <table className="dt">
              <thead>
                <tr>
                  <th>#</th>
                  <th>代码</th>
                  <th>名称</th>
                  <th>行业</th>
                  <th className="right">目标权重</th>
                  <th className="right">股数</th>
                  <th className="right">成交价</th>
                  <th className="right">金额</th>
                  <th className="right">最新价</th>
                  <th className="right">收益</th>
                  <th>风险标记</th>
                </tr>
              </thead>
              <tbody>
                {account.orders.map((o, i) => (
                  <tr key={i}>
                    <td className="num muted">{String(o.rank ?? i + 1)}</td>
                    <td className="num">{String(o.code ?? "")}</td>
                    <td style={{ fontWeight: 600 }}>{String(o.name ?? "")}</td>
                    <td className="muted">{String(o.industry ?? "")}</td>
                    <td className="right num">{fmtPct(o.weight_target, 1)}</td>
                    <td className="right num">{String(o.shares ?? "")}</td>
                    <td className="right num">{typeof o.open_exec === "number" ? o.open_exec.toFixed(2) : "—"}</td>
                    <td className="right num">{typeof o.amount === "number" ? o.amount.toFixed(0) : "—"}</td>
                    <td className="right num">{typeof o.last_close === "number" ? o.last_close.toFixed(2) : "—"}</td>
                    <td className={`right num ${signClass(o.ret_since_exec)}`}>{fmtSignedPct(o.ret_since_exec)}</td>
                    <td className="muted">{String(o.risk_flags ?? "—")}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        ) : (
          <div className="empty">暂无逐笔成交（该账户只沉淀当期建仓明细，逐日 buy/sell 流水尚未落盘）</div>
        )}
      </Panel>
    </div>
  );
}
