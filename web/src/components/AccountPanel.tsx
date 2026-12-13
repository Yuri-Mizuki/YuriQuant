import { useMemo, useState } from "react";
import { MetricStrip } from "./ui";
import type { LiveAccount } from "../types";
import type { MetricItem } from "../utils/metrics";
import type { rangeStats } from "../utils/series";
import { fmtMoney, fmtNum, fmtPct, fmtSignedPct, signClass } from "../utils/format";

const dateOf = (v: unknown) => (v ? String(v) : "—");

const isLedgerAccount = (acc: LiveAccount) => acc.kind === "alpha" || acc.kind === "etf";

/** 账户状态行：调仓/重估等状态属于「账户信息」，不占指标槽位。 */
export function accountMetaLine(acc: LiveAccount): string {
  const base = isLedgerAccount(acc)
    ? `调仓 ${dateOf(acc.meta.exec_date)} · 重估 ${dateOf(acc.meta.mark_date)}`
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

export function latestDailyReturn(values?: (number | null)[] | null): number | null {
  if (!values?.length) return null;
  let last: number | null = null;
  for (let i = values.length - 1; i >= 0; i--) {
    const v = values[i];
    if (typeof v === "number" && Number.isFinite(v) && v > 0) {
      if (last == null) {
        last = v;
      } else {
        return last / v - 1;
      }
    }
  }
  return null;
}

/** 账户指标：融合实盘净值统计与仓位/资金状态（聚宽风格顶部紧凑栏）。 */
export function accountMetricItems(acc: LiveAccount, eqStats?: ReturnType<typeof rangeStats> | null): MetricItem[] {
  const nHold = Number(acc.meta.n_holdings ?? acc.holdings.length);
  if (isLedgerAccount(acc)) {
    const ovRaw = Number(acc.meta.overlay_weight);
    const hasOv = Number.isFinite(ovRaw) && ovRaw > 0;
    const ovName = acc.meta.overlay ? String(acc.meta.overlay) : "overlay";
    const isCut = hasOv && ovRaw < 0.999;
    const cashRatio = typeof acc.meta.cash_ratio === "number" ? acc.meta.cash_ratio : null;
    const posRatio = cashRatio == null ? null : Math.max(0, 1 - cashRatio);
    const mddSub =
      eqStats?.mddStart && eqStats?.mddEnd ? `${eqStats.mddStart.slice(2)} ~ ${eqStats.mddEnd.slice(2)}` : undefined;
    // 累计收益走账本口径（权益/本金-1），不能用曲线首点归一：净值曲线从建仓日
    // 起画，首点已含建仓当天的盈亏（breadth 12-08 当天全市场 +3%），拿首点当
    // 分母会把这段真实收益（breadth 3.48pp）整段抹掉，4 个点会显示成 1 个点。
    const ledgerRet = typeof acc.meta.portfolio_ret === "number" ? acc.meta.portfolio_ret : null;
    const totalRet = ledgerRet ?? eqStats?.ret ?? null;
    const dayRet = latestDailyReturn(acc.equity?.values);
    // 样本太短时不给年化/夏普：新账户只有几个点时，(1+r)^(252/n)-1 会算出
    // 四位数年化，夏普更是纯噪声。累计收益与回撤仍然可信，照常展示。
    const eqN = acc.equity?.values?.length ?? 0;
    const enough = eqN >= 20;
    return [
      ...(dayRet != null
        ? [
            {
              label: "当日收益",
              value: fmtSignedPct(dayRet),
              tone: signClass(dayRet) as MetricItem["tone"],
              sub: acc.meta.mark_date ? String(acc.meta.mark_date) : undefined,
            },
          ]
        : []),
      {
        label: "累计收益",
        value: fmtSignedPct(totalRet),
        tone: signClass(totalRet) as MetricItem["tone"],
        sub: acc.meta.since ? `自 ${String(acc.meta.since)}` : undefined,
      },
      ...(eqStats
        ? [
            ...(enough
              ? [
                  {
                    label: "年化收益",
                    value: fmtSignedPct(eqStats.ann, 1),
                    tone: signClass(eqStats.ann) as MetricItem["tone"],
                  },
                  { label: "夏普比率", value: fmtNum(eqStats.sharpe, 2) },
                ]
              : []),
            {
              label: "最大回撤",
              value: eqStats.mdd == null ? "—" : fmtPct(Math.abs(eqStats.mdd), 1),
              sub: enough ? mddSub : `${eqN} 日样本 · 年化/夏普待满 20 日`,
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

type HoldSortKey = "rank" | "mv" | "weight_actual" | "ret_since_exec" | "pnl";

function fmtInt(v: unknown): string {
  return typeof v === "number" && Number.isFinite(v) ? Math.round(v).toLocaleString("en-US") : String(v ?? "—");
}

export function HoldingsTable({ account }: { account: LiveAccount }) {
  const acc = account;
  const [query, setQuery] = useState("");
  const [sortCol, setSortCol] = useState<HoldSortKey>("rank");
  const [sortAsc, setSortAsc] = useState(true);

  const onSort = (col: HoldSortKey) => {
    if (sortCol === col) {
      setSortAsc(!sortAsc);
    } else {
      setSortCol(col);
      setSortAsc(col === "rank");
    }
  };
  const arrow = (col: HoldSortKey) => (sortCol === col ? (sortAsc ? " ↑" : " ↓") : "");

  const rows = useMemo(() => {
    const q = query.trim().toLowerCase();
    const list = acc.holdings.filter((h) => {
      if (!q) return true;
      return (
        String(h.code ?? "").toLowerCase().includes(q) ||
        String(h.name ?? "").toLowerCase().includes(q) ||
        String(h.industry ?? h.category ?? "").toLowerCase().includes(q)
      );
    });
    if (!isLedgerAccount(acc)) return list;
    return [...list].sort((a, b) => {
      const av = typeof a[sortCol] === "number" && Number.isFinite(a[sortCol] as number) ? (a[sortCol] as number) : null;
      const bv = typeof b[sortCol] === "number" && Number.isFinite(b[sortCol] as number) ? (b[sortCol] as number) : null;
      if (av == null && bv == null) return 0;
      if (av == null) return 1;
      if (bv == null) return -1;
      return sortAsc ? av - bv : bv - av;
    });
  }, [acc, query, sortCol, sortAsc]);

  const scrollable = acc.holdings.length > 15;

  if (isLedgerAccount(acc)) {
    const groupCol = acc.kind === "etf" ? "类别" : "行业";
    return (
      <>
        {scrollable && (
          <div className="controls" style={{ marginBottom: 10, justifyContent: "space-between" }}>
            <input
              className="input"
              placeholder={`搜索代码 / 名称 / ${groupCol}`}
              value={query}
              onChange={(e) => setQuery(e.target.value)}
              style={{ width: 240 }}
            />
            <span className="meta num">
              显示 {rows.length} / {acc.holdings.length} 只
            </span>
          </div>
        )}
        <div className="table-wrap" style={scrollable ? { maxHeight: 520, overflowY: "auto" } : undefined}>
          <table className="dt">
            <thead>
              <tr>
                <th className="sortable" onClick={() => onSort("rank")}>#{arrow("rank")}</th>
                <th>代码</th>
                <th>名称</th>
                <th>{groupCol}</th>
                <th className="right">股数</th>
                <th className="right">成交价</th>
                <th className="right">最新价</th>
                <th className="right sortable" onClick={() => onSort("mv")}>市值{arrow("mv")}</th>
                <th className="right sortable" onClick={() => onSort("weight_actual")}>权重{arrow("weight_actual")}</th>
                <th className="right sortable" onClick={() => onSort("ret_since_exec")}>收益{arrow("ret_since_exec")}</th>
                <th className="right sortable" onClick={() => onSort("pnl")}>盈亏{arrow("pnl")}</th>
              </tr>
            </thead>
            <tbody>
              {rows.map((h, i) => (
                <tr key={`${h.code ?? i}`}>
                  <td className="num muted">{String(h.rank ?? i + 1)}</td>
                  <td className="num">{String(h.code ?? "")}</td>
                  <td style={{ fontWeight: 600 }}>{String(h.name ?? "")}</td>
                  <td className="muted">{String(h.industry ?? h.category ?? "")}</td>
                  <td className="right num">{fmtInt(h.shares)}</td>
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
      </>
    );
  }

  return (
    <div className="table-wrap" style={scrollable ? { maxHeight: 520, overflowY: "auto" } : undefined}>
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
          {rows.map((h, i) => (
            <tr key={`${h.code ?? i}`}>
              <td className="num">{String(h.code ?? "")}</td>
              <td style={{ fontWeight: 600 }}>{String(h.name ?? "")}</td>
              <td className="num">{String(h.buy_date ?? "")}</td>
              <td className="num">{String(h.sell_date ?? "")}</td>
              <td className="right num">{fmtInt(h.shares)}</td>
              <td className="right num">{typeof h.price === "number" ? h.price.toFixed(2) : "—"}</td>
              <td className="right num up">{typeof h.strength === "number" ? h.strength.toFixed(2) : "—"}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}
