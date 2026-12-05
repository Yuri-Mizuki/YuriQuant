import { useMemo } from "react";
import type { EChartsOption } from "echarts";
import { EChart } from "../components/EChart";
import { PageHead, Panel } from "../components/ui";
import type { LiveData, OverviewData, StrategiesData } from "../types";
import { fmtNum, fmtPct, fmtSignedPct, kindLabel, signClass } from "../utils/format";
import { cardMetrics } from "../utils/metrics";
import { ACCENT, UP, WARN } from "../utils/colors";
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
};

const SHORT: Record<string, string> = {
  "yqcore-focus-k8": "K8",
  "yqcore-focus-k15": "K15",
  "yqcore-breadth": "Breadth",
  etf_monthly: "ETF",
  inc_pure: "增持事件",
};

export function StrategyListPage({ overview, strategies, live, dark, onOpen }: Props) {
  const navOption = useMemo<EChartsOption>(() => {
    const series = Object.entries(strategies.nav.series || {}).map(([key, vals]) => ({
      name: key.replace("yqcore-", ""),
      type: "line" as const,
      data: vals,
      showSymbol: false,
      lineStyle: { width: 1.8, color: TIER_COLORS[key] },
      itemStyle: { color: TIER_COLORS[key] },
    }));
    return {
      tooltip: { trigger: "axis" },
      legend: { top: 0, right: 0, itemWidth: 12, itemHeight: 2 },
      grid: { left: 44, right: 16, top: 30, bottom: 56 },
      xAxis: { type: "category", data: strategies.nav.dates || [], boundaryGap: false },
      yAxis: { type: "value", scale: true, name: "净值" },
      dataZoom: [
        { type: "inside", start: 0, end: 100 },
        { type: "slider", height: 18, bottom: 8 },
      ],
      series,
    };
  }, [strategies]);

  const years = useMemo(() => {
    const ys = new Set<string>();
    Object.values(strategies.tiers).forEach((t) => Object.keys(t.yearly || {}).forEach((y) => ys.add(y)));
    return Array.from(ys).sort();
  }, [strategies]);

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
                <span className="strat-card-go" onClick={() => onOpen(c.key, "backtest")}>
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
              </span>
            </div>
          </div>
        ))}
      </div>

      <h2 className="section">全部策略净值</h2>
      {strategies.nav.dates.length > 0 && (
        <Panel>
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
                {Object.entries(strategies.tiers).map(([key, t]) => (
                  <tr key={key} className="clickable" onClick={() => onOpen(key)}>
                    <td style={{ fontWeight: 600 }}>{SHORT[key] || key.replace("yqcore-", "")}</td>
                    {years.map((y) => {
                      const val = t.yearly?.[y];
                      return (
                        <td key={y} className={`right num ${signClass(val)}`}>{fmtSignedPct(val, 1)}</td>
                      );
                    })}
                    <td className={`right num ${signClass(t.ann)}`} style={{ fontWeight: 600 }}>{fmtPct(t.ann, 1)}</td>
                    <td className="right num">{fmtNum(t.sharpe, 2)}</td>
                    <td className="right num">{fmtPct(t.max_dd == null ? null : Math.abs(t.max_dd), 1)}</td>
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
