import { useMemo, useState } from "react";
import type { EChartsOption } from "echarts";
import { EChart } from "../components/EChart";
import { Panel, Seg } from "../components/ui";
import { StrategyHeader, type StrategyMode } from "../components/StrategyHeader";
import { AccountMetrics, HoldingsTable, accountMetaLine } from "../components/AccountPanel";
import type { LiveAccount, OverviewData } from "../types";
import { fmtPct, fmtSignedPct, signClass } from "../utils/format";
import { chartColors } from "../utils/colors";
import { calcPaperHoldingPeriods, excessOf, rangeStats, SIM_RANGES, sliceRange, type RangeKey } from "../utils/series";

interface Props {
  strategyKey: string;
  account: LiveAccount;
  overview: OverviewData;
  dark: boolean;
  onMode: (m: StrategyMode) => void;
  onSelectStrategy?: (key: string) => void;
  onBack: () => void;
}

/** 模拟交易页面：单页自上而下 = 账户状态 → 收益曲线 → 期次记录 → 持仓明细 → 成交记录。 */
export function SimTradingPage({ strategyKey, account, overview, dark, onMode, onSelectStrategy, onBack }: Props) {
  const [pickTrade, setPickTrade] = useState("");
  const [pickSnap, setPickSnap] = useState("");
  const [tradeQuery, setTradeQuery] = useState("");
  const [tradeSide, setTradeSide] = useState<"all" | "buy" | "sell">("all");
  const [range, setRange] = useState<RangeKey>("all");
  const [scale, setScale] = useState<"linear" | "log">("linear");

  const card = overview.cards.find((c) => c.key === strategyKey);
  const snapshots = account.history || [];
  const snapDate = snapshots.some((s) => s.date === pickSnap) ? pickSnap : snapshots[snapshots.length - 1]?.date || "";
  const snapshot = snapshots.find((s) => s.date === snapDate);

  const tradePeriods = account.trades || [];
  const tradeDate = tradePeriods.some((t) => t.date === pickTrade) ? pickTrade : tradePeriods[0]?.date || "";
  const tradeRows = tradePeriods.find((t) => t.date === tradeDate)?.rows || [];
  const shown = snapshot ? { ...account, meta: snapshot.meta, holdings: snapshot.holdings } : account;

  const filteredTrades = useMemo(() => {
    const q = tradeQuery.trim().toLowerCase();
    return tradeRows.filter((r) => {
      if (tradeSide !== "all" && String(r.side ?? "").toLowerCase() !== tradeSide) return false;
      if (!q) return true;
      return (
        String(r.code ?? "").toLowerCase().includes(q) ||
        String(r.name ?? "").toLowerCase().includes(q) ||
        String(r.note ?? "").toLowerCase().includes(q)
      );
    });
  }, [tradeRows, tradeQuery, tradeSide]);

  const equity = account.equity;
  const slicedEq = useMemo(() => {
    if (!equity?.dates.length) return null;
    return sliceRange(
      { dates: equity.dates, values: equity.values, dd: equity.dd, bench: equity.bench },
      range,
    );
  }, [equity, range]);

  const fullEqStats = useMemo(
    () => (equity?.dates.length ? rangeStats(equity.values, equity.dates) : null),
    [equity],
  );

  const holdingPeriods = useMemo(
    () => calcPaperHoldingPeriods(equity, tradePeriods.map((t) => t.date)),
    [equity, tradePeriods],
  );

  const periodExtra = useMemo(() => {
    if (!holdingPeriods.length) return undefined;
    if (holdingPeriods.length === 1) return "第 1 期（当前持仓中）";
    const wins = holdingPeriods.filter((p) => p.ret > 0).length;
    const exItems = holdingPeriods.filter((p) => p.excess != null);
    const exWins = exItems.filter((p) => (p.excess ?? 0) > 0).length;
    const exTxt = exItems.length ? ` · 超额胜率 ${fmtPct(exWins / exItems.length, 0)}` : "";
    return `共 ${holdingPeriods.length} 期 · 胜率 ${fmtPct(wins / holdingPeriods.length, 0)}${exTxt} · 点击行联动成交`;
  }, [holdingPeriods]);

  const eqStats = useMemo(
    () => (slicedEq ? rangeStats(slicedEq.values, slicedEq.dates) : null),
    [slicedEq],
  );

  const benchStats = useMemo(
    () => (slicedEq?.bench ? rangeStats(slicedEq.bench, slicedEq.dates) : null),
    [slicedEq],
  );

  const equityOption = useMemo<EChartsOption | null>(() => {
    if (!slicedEq?.dates.length) return null;
    const c = chartColors(dark);
    const isLog = scale === "log";
    const shortSample = slicedEq.dates.length <= 25;
    const fmtPoint = (v: number | null | undefined) => {
      if (v == null) return null;
      return isLog ? Number(v.toFixed(4)) : Number(((v - 1) * 100).toFixed(2));
    };
    const mddMarks: { name: string; coord: [string, number]; itemStyle: { color: string } }[] = [];
    if (eqStats?.mddStartIdx != null && eqStats?.mddEndIdx != null) {
      const sVal = fmtPoint(slicedEq.values[eqStats.mddStartIdx]);
      const eVal = fmtPoint(slicedEq.values[eqStats.mddEndIdx]);
      if (sVal != null) mddMarks.push({ name: "回撤起点", coord: [slicedEq.dates[eqStats.mddStartIdx], sVal], itemStyle: { color: c.down } });
      if (eVal != null) mddMarks.push({ name: "回撤低点", coord: [slicedEq.dates[eqStats.mddEndIdx], eVal], itemStyle: { color: c.down } });
    }
    const navFmt = (v: unknown) => (v == null ? "—" : isLog ? `${v}x` : `${v}%`);
    const pctFmt = (v: unknown) => (v == null ? "—" : `${v}%`);
    return {
      tooltip: { trigger: "axis" },
      axisPointer: { link: [{ xAxisIndex: "all" }] },
      legend: { top: 0, right: 0, itemWidth: 12, itemHeight: 2 },
      grid: [
        { left: 56, right: 20, top: 28, height: "52%" },
        { left: 56, right: 20, top: "64%", height: "18%" },
      ],
      xAxis: [
        { type: "category", data: slicedEq.dates, boundaryGap: false, axisLabel: { show: false } },
        { type: "category", data: slicedEq.dates, boundaryGap: false, gridIndex: 1 },
      ],
      yAxis: [
        isLog
          ? { type: "log", scale: true, axisLabel: { formatter: (v: number) => `${v.toFixed(2)}x` } }
          : { type: "value", scale: true, axisLabel: { formatter: "{value}%" } },
        { type: "value", gridIndex: 1, max: 0, splitNumber: 2, axisLabel: { formatter: "{value}%" } },
      ],
      dataZoom: [
        { type: "inside", xAxisIndex: [0, 1], start: 0, end: 100 },
        { type: "slider", xAxisIndex: [0, 1], height: 18, bottom: 8, brushSelect: false },
      ],
      series: [
        {
          name: "账户收益",
          type: "line",
          data: slicedEq.values.map(fmtPoint),
          tooltip: { valueFormatter: navFmt },
          showSymbol: shortSample,
          symbolSize: 5,
          lineStyle: { width: 2, color: c.up },
          itemStyle: { color: c.up },
          areaStyle: isLog ? undefined : { color: c.upArea },
          markPoint: mddMarks.length
            ? { symbol: "circle", symbolSize: 7, label: { show: false }, data: mddMarks }
            : undefined,
        },
        {
          name: `基准 · ${equity?.bench_label || "全A等权"}`,
          type: "line",
          data: (slicedEq.bench || []).map(fmtPoint),
          tooltip: { valueFormatter: navFmt },
          showSymbol: shortSample,
          symbolSize: 4,
          lineStyle: { width: 1.4, color: c.muted, type: "dashed" },
          itemStyle: { color: c.muted },
          z: 1,
        },
        {
          name: "回撤",
          type: "line",
          xAxisIndex: 1,
          yAxisIndex: 1,
          data: (slicedEq.dd || []).map((v) => (v == null ? null : Number((v * 100).toFixed(2)))),
          tooltip: { valueFormatter: pctFmt },
          showSymbol: shortSample,
          symbolSize: 4,
          lineStyle: { width: 1.2, color: c.down },
          itemStyle: { color: c.down },
          areaStyle: { color: c.downArea },
        },
      ],
    };
  }, [slicedEq, scale, eqStats, dark]);

  return (
    <div>
      <StrategyHeader
        label={card?.label || strategyKey}
        strategyKey={strategyKey}
        strategies={overview.cards.map((c) => ({ key: c.key, label: c.label }))}
        kind={card?.kind}
        meta={accountMetaLine(account)}
        mode="sim"
        hasAccount
        onMode={onMode}
        onSelectStrategy={onSelectStrategy}
        onBack={onBack}
      />

      <AccountMetrics account={account} eqStats={fullEqStats} />

      {equityOption && (
        <Panel title="历史收益 · 回撤" extra="含现金与交易成本 · 虚线为基准 · 绿点为最大回撤起止">
          <div className="chart-toolbar">
            <div className="chart-toolbar-left">
              <Seg items={SIM_RANGES} value={range} onChange={setRange} />
              <Seg<"linear" | "log">
                items={[
                  { key: "linear", label: "普通轴" },
                  { key: "log", label: "对数轴" },
                ]}
                value={scale}
                onChange={setScale}
              />
            </div>
            {slicedEq && (
              <span className="meta num">
                {slicedEq.dates[0]} ~ {slicedEq.dates[slicedEq.dates.length - 1]}
              </span>
            )}
          </div>
          <EChart option={equityOption} height={380} dark={dark} />
          {eqStats && (
            <div className="meta num" style={{ marginTop: 6 }}>
              账户 {fmtSignedPct(eqStats.ret)} · 基准（{equity?.bench_label || "全A等权"}）{" "}
              {fmtSignedPct(benchStats?.ret)} · 超额{" "}
              {fmtSignedPct(excessOf(eqStats.ret, benchStats?.ret ?? null))}
            </div>
          )}
        </Panel>
      )}

      {holdingPeriods.length > 0 && (
        <Panel title="持仓期收益" extra={periodExtra}>
          <div className="table-wrap" style={holdingPeriods.length > 10 ? { maxHeight: 360, overflowY: "auto" } : undefined}>
            <table className="dt">
              <thead>
                <tr>
                  <th>期次</th>
                  <th>持仓区间</th>
                  <th className="right">交易日</th>
                  <th className="right">本期收益</th>
                  <th className="right">同期基准</th>
                  <th className="right">本期超额</th>
                  <th className="right">本期回撤</th>
                  <th>状态</th>
                </tr>
              </thead>
              <tbody>
                {[...holdingPeriods].reverse().map((p) => (
                  <tr
                    key={p.idx}
                    className={`clickable ${p.tradeDate === tradeDate ? "selected" : ""}`}
                    onClick={() => setPickTrade(p.tradeDate)}
                  >
                    <td className="num muted">#{p.idx}</td>
                    <td className="num">{p.startDate} ~ {p.endDate}</td>
                    <td className="right num">{p.days}</td>
                    <td className={`right num ${signClass(p.ret)}`} style={{ fontWeight: 600 }}>
                      {fmtSignedPct(p.ret)}
                    </td>
                    <td className={`right num ${signClass(p.benchRet)}`}>{fmtSignedPct(p.benchRet)}</td>
                    <td className={`right num ${signClass(p.excess)}`} style={{ fontWeight: 600 }}>
                      {fmtSignedPct(p.excess)}
                    </td>
                    <td className="right num">{fmtPct(Math.abs(p.mdd), 1)}</td>
                    <td>
                      <span className={`badge ${p.ongoing ? "active" : ""}`}>
                        {p.ongoing ? "进行中" : "已换期"}
                      </span>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </Panel>
      )}

      {account.pending_orders && account.pending_orders.length > 0 && (
        <Panel
          highlight
          title={`待执行调仓单（信号 ${String(account.meta.pending_signal_date ?? "—")} · 下一交易日开盘成交）`}
          extra={<span className="num">共 {account.pending_orders.length} 笔</span>}
        >
          <div
            className="table-wrap"
            style={account.pending_orders.length > 15 ? { maxHeight: 460, overflowY: "auto" } : undefined}
          >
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
                  const badgeCls = side === "BUY" ? "buy" : side === "SELL" ? "sell" : "";
                  const sideLabel = side === "BUY" ? "买入" : side === "SELL" ? "卖出" : "持有";
                  const delta = Number(p.delta_shares ?? 0);
                  return (
                    <tr key={i}>
                      <td><span className={`badge ${badgeCls}`}>{sideLabel}</span></td>
                      <td className="num">{String(p.code ?? "")}</td>
                      <td style={{ fontWeight: 600 }}>{String(p.name ?? "")}</td>
                      <td className="muted">{String(p.industry ?? "")}</td>
                      <td className="right num">{Number(p.cur_shares ?? 0).toLocaleString("en-US")}</td>
                      <td className="right num">{Number(p.target_shares ?? 0).toLocaleString("en-US")}</td>
                      <td className={`right num ${delta > 0 ? "up" : delta < 0 ? "down" : "muted"}`}>
                        {delta > 0 ? `+${delta.toLocaleString("en-US")}` : delta.toLocaleString("en-US")}
                      </td>
                      <td className="right num">
                        {typeof p.price_ref === "number" ? p.price_ref.toFixed(2) : "—"}
                      </td>
                      <td className="right num">
                        {typeof p.est_amount === "number" ? Math.round(p.est_amount).toLocaleString("en-US") : "—"}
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
          <>
            {tradeRows.length > 15 && (
              <div className="controls" style={{ marginBottom: 10, justifyContent: "space-between" }}>
                <div className="controls">
                  <input
                    className="input"
                    placeholder="搜索代码 / 名称 / 备注"
                    value={tradeQuery}
                    onChange={(e) => setTradeQuery(e.target.value)}
                    style={{ width: 220 }}
                  />
                  <Seg<"all" | "buy" | "sell">
                    items={[
                      { key: "all", label: "全部" },
                      { key: "buy", label: "买入" },
                      { key: "sell", label: "卖出" },
                    ]}
                    value={tradeSide}
                    onChange={setTradeSide}
                  />
                </div>
                <span className="meta num">
                  显示 {filteredTrades.length} / {tradeRows.length} 笔
                </span>
              </div>
            )}
            <div
              className="table-wrap"
              style={tradeRows.length > 15 ? { maxHeight: 460, overflowY: "auto" } : undefined}
            >
              <table className="dt">
                <thead>
                  <tr>
                    <th>方向</th>
                    <th>代码</th>
                    <th>名称</th>
                    <th className="right">股数</th>
                    <th className="right">{account.kind === "event" ? "参考价" : "成交价"}</th>
                    <th className="right">金额</th>
                    {account.kind === "event" && <th className="right">增持强度</th>}
                    <th>{account.kind === "event" ? "卖出日" : "信号日"}</th>
                    <th>{account.kind === "event" ? "备注" : "类型与费用"}</th>
                  </tr>
                </thead>
                <tbody>
                  {filteredTrades.map((r, i) => (
                    <tr key={i}>
                      <td>
                        <span className={`badge ${r.side === "buy" ? "buy" : "sell"}`}>
                          {r.side === "buy" ? "买入" : "卖出"}
                        </span>
                      </td>
                      <td className="num">{String(r.code ?? "")}</td>
                      <td style={{ fontWeight: 600 }}>{String(r.name ?? "")}</td>
                      <td className="right num">{typeof r.shares === "number" ? Math.round(r.shares).toLocaleString("en-US") : String(r.shares ?? "")}</td>
                      <td className="right num">{typeof r.px_ref === "number" ? r.px_ref.toFixed(2) : "—"}</td>
                      <td className="right num">{typeof r.amount === "number" ? Math.round(r.amount).toLocaleString("en-US") : "—"}</td>
                      {account.kind === "event" && (
                        <td className="right num">{typeof r.strength === "number" ? r.strength.toFixed(2) : "—"}</td>
                      )}
                      <td className="num">{String(r.sell_date ?? r.buy_date ?? "—")}</td>
                      <td className="muted">{String(r.note ?? "—")}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </>
        ) : account.orders && account.orders.length > 0 ? (
          <div
            className="table-wrap"
            style={account.orders.length > 15 ? { maxHeight: 460, overflowY: "auto" } : undefined}
          >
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
