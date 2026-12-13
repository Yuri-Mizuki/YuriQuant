import { useMemo, useState } from "react";
import type { EChartsOption } from "echarts";
import { EChart } from "../components/EChart";
import { PageHead, Panel, Seg } from "../components/ui";
import type { LiveData, OverviewData, StrategiesData } from "../types";
import { fmtNum, fmtPct, fmtSignedPct, kindLabel, signClass } from "../utils/format";
import { cardMetrics } from "../utils/metrics";
import { latestDailyReturn } from "../components/AccountPanel";
import { ACCENT, chartColors, DOWN, UP, WARN } from "../utils/colors";
import type { StrategyMode } from "../components/StrategyHeader";

interface Props {
  overview: OverviewData;
  strategies: StrategiesData;
  live: LiveData;
  dark: boolean;
  onOpen: (key: string, mode?: StrategyMode) => void;
}

export const TIER_COLORS: Record<string, string> = {
  "yqcore-focus-k8": UP,
  "yqcore-focus-k15": ACCENT,
  "yqcore-breadth": WARN,
  etf_monthly: DOWN,
  inc_pure: "#8b5cf6",
};

const SHORT: Record<string, string> = {
  "yqcore-focus-k8": "K8",
  "yqcore-focus-k15": "K15",
  "yqcore-breadth": "Breadth",
  etf_monthly: "ETF 轮动",
  inc_pure: "增持事件",
};

type AlignMode = "common" | "2019" | "all";

export function StrategyListPage({ overview, strategies, live, dark, onOpen }: Props) {
  const [align, setAlign] = useState<AlignMode>("common");

  const navOption = useMemo<EChartsOption>(() => {
    const rawSeries: { key: string; dates: string[]; values: (number | null)[] }[] = [];
    Object.entries(strategies.nav.series || {}).forEach(([key, vals]) => {
      rawSeries.push({ key, dates: strategies.nav.dates || [], values: vals });
    });
    if (strategies.etf.nav?.dates.length) {
      rawSeries.push({ key: "etf_monthly", dates: strategies.etf.nav.dates, values: strategies.etf.nav.values });
    }
    if (strategies.inc_pure.nav?.dates.length) {
      rawSeries.push({ key: "inc_pure", dates: strategies.inc_pure.nav.dates, values: strategies.inc_pure.nav.values });
    }
    const firstDates = rawSeries
      .map((s) => {
        const idx = s.values.findIndex((v) => typeof v === "number" && v > 0);
        return idx >= 0 ? s.dates[idx] : "";
      })
      .filter(Boolean);
    const commonStart = firstDates.length ? firstDates.reduce((a, b) => (a > b ? a : b)) : "";
    const minDate = align === "common" ? commonStart : align === "2019" ? "2019-01-01" : "";

    const dateSet = new Set<string>();
    rawSeries.forEach((s) =>
      s.dates.forEach((d) => {
        if (!minDate || d >= minDate) dateSet.add(d);
      }),
    );
    const allDates = Array.from(dateSet).sort();

    const c = chartColors(dark);
    const tierColor: Record<string, string> = {
      "yqcore-focus-k8": c.up,
      "yqcore-focus-k15": c.accent,
      "yqcore-breadth": c.warn,
      etf_monthly: c.down,
      inc_pure: dark ? "#a78bfa" : "#8b5cf6",
    };

    const series = rawSeries.map(({ key, dates, values }) => {
      let base: number | undefined;
      const map = new Map<string, number>();
      dates.forEach((d, i) => {
        if (minDate && d < minDate) return;
        const v = values[i];
        if (typeof v === "number" && v > 0) {
          if (base == null) base = v;
          map.set(d, Number(((v / base - 1) * 100).toFixed(2)));
        }
      });
      return {
        name: SHORT[key] || key.replace("yqcore-", ""),
        type: "line" as const,
        connectNulls: true,
        data: allDates.map((d) => (map.has(d) ? map.get(d)! : null)),
        showSymbol: false,
        lineStyle: { width: 1.8, color: tierColor[key] || TIER_COLORS[key] },
        itemStyle: { color: tierColor[key] || TIER_COLORS[key] },
      };
    });
    return {
      tooltip: { trigger: "axis", valueFormatter: (v) => (v == null ? "—" : `${v}%`) },
      legend: { top: 0, right: 0, itemWidth: 12, itemHeight: 2 },
      grid: { left: 56, right: 16, top: 30, bottom: 56 },
      xAxis: { type: "category", data: allDates, boundaryGap: false },
      yAxis: { type: "value", scale: true, axisLabel: { formatter: "{value}%" } },
      dataZoom: [
        { type: "inside", start: 0, end: 100 },
        { type: "slider", height: 18, bottom: 8, brushSelect: false },
      ],
      series,
    };
  }, [strategies, dark, align]);

  const yearlyRows = useMemo(() => {
    const rows: {
      key: string;
      label: string;
      yearly?: Record<string, number>;
      ann?: number | null;
      sharpe?: number | null;
      max_dd?: number | null;
    }[] = Object.entries(strategies.tiers).map(([key, t]) => ({
      key,
      label: SHORT[key] || key.replace("yqcore-", ""),
      yearly: t.yearly,
      ann: t.ann,
      sharpe: t.sharpe,
      max_dd: t.max_dd,
    }));
    if (strategies.etf.yearly && Object.keys(strategies.etf.yearly).length > 0) {
      rows.push({
        key: "etf_monthly",
        label: SHORT.etf_monthly,
        yearly: strategies.etf.yearly,
        ann: strategies.etf.metrics.ann,
        sharpe: strategies.etf.metrics.sharpe,
        max_dd: strategies.etf.metrics.max_dd,
      });
    }
    if (strategies.inc_pure.yearly && Object.keys(strategies.inc_pure.yearly).length > 0) {
      rows.push({
        key: "inc_pure",
        label: SHORT.inc_pure,
        yearly: strategies.inc_pure.yearly,
        ann: strategies.inc_pure.metrics.ann_ret ?? strategies.inc_pure.metrics.ann_excess_net,
        sharpe: strategies.inc_pure.metrics.sharpe,
        max_dd: strategies.inc_pure.metrics.max_dd,
      });
    }
    return rows;
  }, [strategies]);

  const years = useMemo(() => {
    const ys = new Set<string>();
    yearlyRows.forEach((r) => Object.keys(r.yearly || {}).forEach((y) => ys.add(y)));
    return Array.from(ys).sort();
  }, [yearlyRows]);

  const accountOf = (key: string) => live.accounts.find((a) => a.key === key);

  const dailyAlerts = useMemo(() => {
    const items: { key: string; level: "warning" | "critical"; tag: string; text: string; target?: string }[] = [];
    const cutGroups = new Map<string, { pct: number; ov: string; names: string[]; firstKey: string }>();

    for (const acc of live.accounts) {
      const name = SHORT[acc.key] || acc.label;
      if (acc.meta.has_pending_orders) {
        const nOrd = acc.pending_orders?.length ?? 0;
        const sig = acc.meta.pending_signal_date ? `（信号 ${String(acc.meta.pending_signal_date)}）` : "";
        items.push({
          key: `pending-${acc.key}`,
          level: "warning",
          tag: "待执行单",
          text: `${name} 明日开盘待调仓${nOrd > 0 ? ` ${nOrd} 笔` : ""}${sig}`,
          target: acc.key,
        });
      }
      const ovRaw = Number(acc.meta.overlay_weight);
      if (Number.isFinite(ovRaw) && ovRaw > 0 && ovRaw < 0.999) {
        const ovName = acc.meta.overlay ? String(acc.meta.overlay) : "风控";
        const pct = Math.round(ovRaw * 100);
        const gk = `${ovName}-${pct}`;
        const g = cutGroups.get(gk);
        if (g) g.names.push(name);
        else cutGroups.set(gk, { pct, ov: ovName, names: [name], firstKey: acc.key });
      }
      const missN = Number(acc.meta.signal_missing_n);
      const lag = Number(acc.meta.signal_lag_days);
      if (Number.isFinite(missN) && missN > 0) {
        items.push({
          key: `miss-${acc.key}`,
          level: "critical",
          tag: "信号缺日",
          text: `${name} 信号面板落后 ${missN} 个交易日`,
          target: acc.key,
        });
      } else if (Number.isFinite(lag) && lag > 3) {
        items.push({
          key: `lag-${acc.key}`,
          level: "warning",
          tag: "信号滞后",
          text: `${name} 信号止于 ${String(acc.meta.signal_panel_date ?? "—")}（滞后 ${lag} 天）`,
          target: acc.key,
        });
      }
    }

    cutGroups.forEach((g, gk) => {
      items.push({
        key: `ov-${gk}`,
        level: "warning",
        tag: "过热降仓",
        text: `${g.ov} 当前仓位 ${g.pct}%（${g.names.join(" / ")}）`,
        target: g.firstKey,
      });
    });

    return items;
  }, [live.accounts]);

  return (
    <div>
      <PageHead title="策略列表">
        <span className="meta num">
          {overview.cards.length} 个策略 · 数据截至 {String(overview.generated_at || "").slice(0, 16)}
        </span>
      </PageHead>

      {dailyAlerts.length > 0 && (
        <div className="alert-list">
          {dailyAlerts.map((a) => (
            <div
              key={a.key}
              className={`alert-item ${a.level} ${a.target ? "clickable" : ""}`}
              onClick={a.target ? () => onOpen(a.target!, "sim") : undefined}
              role={a.target ? "button" : undefined}
              tabIndex={a.target ? 0 : undefined}
            >
              <span className={`badge ${a.level}`}>{a.tag}</span>
              <span>{a.text}</span>
              {a.target && <span className="meta" style={{ marginLeft: "auto" }}>查看 →</span>}
            </div>
          ))}
        </div>
      )}

      <div className="grid-cards">
        {overview.cards.map((c) => {
          const acc = accountOf(c.key);
          const hasAcc = !!acc;
          const liveRet = typeof acc?.meta?.portfolio_ret === "number" ? acc.meta.portfolio_ret : null;
          const dayRet = latestDailyReturn(acc?.equity?.values);
          const hasPending = !!acc?.meta?.has_pending_orders;
          return (
          <div key={c.key} className="strat-card" onClick={() => onOpen(c.key)} role="button" tabIndex={0}>
            <div className="strat-card-top">
              <span className={`badge ${c.kind}`}>{kindLabel(c.kind)}</span>
              <span className="strat-card-badges">
                {hasPending && <span className="badge warning">待执行单</span>}
                {hasAcc && (
                  <span className="badge active num">
                    {dayRet != null
                      ? `今 ${fmtSignedPct(dayRet, 1)}${liveRet != null ? ` · 累 ${fmtSignedPct(liveRet, 1)}` : ""}`
                      : `模拟${liveRet != null ? ` ${fmtSignedPct(liveRet, 1)}` : ""}`}
                  </span>
                )}
              </span>
            </div>
            <div className="strat-card-title">{c.label}</div>
            <div className="strat-metrics">
              {cardMetrics(c, overview, strategies).map((m) => (
                <div key={m.label}>
                  <div className="l">{m.label}</div>
                  <div className={`v num ${m.tone || ""}`}>{m.value}</div>
                </div>
              ))}
            </div>
            <div className="strat-card-foot">
              <span className="num">{c.metrics?.window || "—"}</span>
              <span className="strat-card-actions">
                <span
                  className="strat-card-go"
                  onClick={(e) => {
                    e.stopPropagation();
                    onOpen(c.key, "backtest");
                  }}
                >
                  回测 →
                </span>
                {hasAcc && (
                  <span
                    className="strat-card-go sim"
                    onClick={(e) => {
                      e.stopPropagation();
                      onOpen(c.key, "sim");
                    }}
                  >
                    模拟交易 →
                  </span>
                )}
                <span
                  className="strat-card-go"
                  onClick={(e) => {
                    e.stopPropagation();
                    onOpen(c.key, "picks");
                  }}
                >
                  出榜 →
                </span>
              </span>
            </div>
          </div>
          );
        })}
      </div>

      <h2 className="section">全部策略累计收益</h2>
      {strategies.nav.dates.length > 0 && (
        <Panel
          extra={
            <Seg<AlignMode>
              items={[
                { key: "common", label: "公共区间对齐" },
                { key: "2019", label: "2019 起" },
                { key: "all", label: "各自全期" },
              ]}
              value={align}
              onChange={setAlign}
            />
          }
        >
          <EChart option={navOption} height={340} dark={dark} />
        </Panel>
      )}

      {years.length > 0 && (
        <Panel title="分年收益">
          <div className="table-wrap">
            <table className="dt">
              <thead>
                <tr>
                  <th>策略</th>
                  {years.map((y) => (
                    <th key={y} className="right">{y}</th>
                  ))}
                  <th className="right">年化收益</th>
                  <th className="right">Sharpe</th>
                  <th className="right">最大回撤</th>
                </tr>
              </thead>
              <tbody>
                {yearlyRows.map((r) => (
                  <tr key={r.key} className="clickable" onClick={() => onOpen(r.key)}>
                    <td style={{ fontWeight: 600 }}>{r.label}</td>
                    {years.map((y) => {
                      const val = r.yearly?.[y];
                      return (
                        <td key={y} className={`right num ${signClass(val)}`}>{fmtSignedPct(val, 1)}</td>
                      );
                    })}
                    <td className={`right num ${signClass(r.ann)}`} style={{ fontWeight: 600 }}>{fmtPct(r.ann, 1)}</td>
                    <td className="right num">{fmtNum(r.sharpe, 2)}</td>
                    <td className="right num">{fmtPct(r.max_dd == null ? null : Math.abs(r.max_dd), 1)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </Panel>
      )}
    </div>
  );
}
