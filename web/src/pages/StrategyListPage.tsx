import { useMemo } from "react";
import type { EChartsOption } from "echarts";
import { EChart } from "../components/EChart";
import { PageHead, Panel } from "../components/ui";
import type { LiveData, OverviewData, StrategiesData } from "../types";
import { fmtNum, fmtPct, fmtSignedPct, kindLabel, signClass } from "../utils/format";
import { cardMetrics } from "../utils/metrics";
import { ACCENT, DOWN, UP, WARN } from "../utils/colors";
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

export function StrategyListPage({ overview, strategies, live, dark, onOpen }: Props) {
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
    const dateSet = new Set<string>();
    rawSeries.forEach((s) => s.dates.forEach((d) => dateSet.add(d)));
    const allDates = Array.from(dateSet).sort();

    const series = rawSeries.map(({ key, dates, values }) => {
      const first = values.find((v): v is number => typeof v === "number" && v > 0);
      const map = new Map<string, number>();
      dates.forEach((d, i) => {
        const v = values[i];
        if (typeof v === "number" && v > 0 && first) map.set(d, Number(((v / first - 1) * 100).toFixed(2)));
      });
      return {
        name: SHORT[key] || key.replace("yqcore-", ""),
        type: "line" as const,
        connectNulls: true,
        data: allDates.map((d) => (map.has(d) ? map.get(d)! : null)),
        showSymbol: false,
        lineStyle: { width: 1.8, color: TIER_COLORS[key] },
        itemStyle: { color: TIER_COLORS[key] },
      };
    });
    return {
      tooltip: { trigger: "axis", valueFormatter: (v) => (v == null ? "—" : `${v}%`) },
      legend: { top: 0, right: 0, itemWidth: 12, itemHeight: 2 },
      grid: { left: 52, right: 16, top: 30, bottom: 56 },
      xAxis: { type: "category", data: allDates, boundaryGap: false },
      yAxis: { type: "value", scale: true, axisLabel: { formatter: "{value}%" } },
      dataZoom: [
        { type: "inside", start: 0, end: 100 },
        { type: "slider", height: 18, bottom: 8 },
      ],
      series,
    };
  }, [strategies]);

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

  const hasAccount = (key: string) => live.accounts.some((a) => a.key === key);

  return (
    <div>
      <PageHead title="策略列表">
        <span className="meta num">
          {overview.cards.length} 个策略 · 数据截至 {String(overview.generated_at || "").slice(0, 16)}
        </span>
      </PageHead>

      <div className="grid-cards">
        {overview.cards.map((c) => (
          <div key={c.key} className="strat-card" onClick={() => onOpen(c.key)} role="button" tabIndex={0}>
            <div className="strat-card-top">
              <span className={`badge ${c.kind}`}>{kindLabel(c.kind)}</span>
              {hasAccount(c.key) && <span className="badge active">模拟账户</span>}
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
                {hasAccount(c.key) && (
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
        ))}
      </div>

      <h2 className="section">全部策略累计收益</h2>
      {strategies.nav.dates.length > 0 && (
        <Panel extra="各自首日起归一为 0%">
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
