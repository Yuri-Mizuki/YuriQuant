import { useMemo } from "react";
import type { EChartsOption } from "echarts";
import { EChart } from "../components/EChart";
import { PageHead, Panel } from "../components/ui";
import type { OverviewData, StrategiesData } from "../types";
import { fmtNum, fmtPct, fmtSignedPct, kindLabel, signClass } from "../utils/format";
import { ACCENT, UP, WARN } from "../utils/colors";

interface Props {
  overview: OverviewData;
  strategies: StrategiesData;
  dark: boolean;
  onSelectStrategy: (key: string) => void;
}

export const TIER_COLORS: Record<string, string> = {
  "yqcore-focus-k8": UP,
  "yqcore-focus-k15": ACCENT,
  "yqcore-breadth": WARN,
};

export function OverviewPage({ overview, strategies, dark, onSelectStrategy }: Props) {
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
      yAxis: { type: "value", scale: true },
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

  return (
    <div>
      <PageHead title="总览">
        <span className="meta num">{String(strategies.meta.end_align || "")}</span>
      </PageHead>

      <div className="grid-cards">
        {overview.cards.map((c) => (
          <div key={c.key} className="strat-card" onClick={() => onSelectStrategy(c.key)} role="button" tabIndex={0}>
            <div>
              <span className={`badge ${c.kind}`}>{kindLabel(c.kind)}</span>
            </div>
            <div className="strat-card-title">{c.label}</div>
            <div className="strat-metrics">
              <div>
                <div className="l">{c.kind === "event" ? "净超额" : "年化"}</div>
                <div className={`v num ${signClass(c.metrics?.ann)}`}>{fmtPct(c.metrics?.ann, 1)}</div>
              </div>
              <div>
                <div className="l">{c.kind === "event" ? "t 值" : "Sharpe"}</div>
                <div className="v num">{c.kind === "event" ? fmtNum(c.metrics?.t_stat) : fmtNum(c.metrics?.sharpe)}</div>
              </div>
              <div>
                <div className="l">最大回撤</div>
                <div className="v num">{c.metrics?.max_dd != null ? fmtPct(Math.abs(c.metrics.max_dd), 1) : "—"}</div>
              </div>
            </div>
          </div>
        ))}
      </div>

      {strategies.nav.dates.length > 0 && (
        <Panel title="净值">
          <EChart option={navOption} height={360} dark={dark} />
        </Panel>
      )}

      {years.length > 0 && (
        <Panel title="分年收益">
          <div className="table-wrap">
            <table className="dt">
              <thead>
                <tr>
                  <th />
                  {years.map((y) => (
                    <th key={y} className="right">{y}</th>
                  ))}
                  <th className="right">年化</th>
                  <th className="right">Sharpe</th>
                  <th className="right">回撤</th>
                </tr>
              </thead>
              <tbody>
                {Object.entries(strategies.tiers).map(([key, t]) => (
                  <tr key={key} className="clickable" onClick={() => onSelectStrategy(key)}>
                    <td style={{ fontWeight: 600 }}>{key.replace("yqcore-", "")}</td>
                    {years.map((y) => {
                      const val = t.yearly?.[y];
                      return (
                        <td key={y} className={`right num ${signClass(val)}`}>{fmtSignedPct(val, 1)}</td>
                      );
                    })}
                    <td className={`right num ${signClass(t.ann)}`} style={{ fontWeight: 600 }}>{fmtPct(t.ann, 1)}</td>
                    <td className="right num">{fmtNum(t.sharpe)}</td>
                    <td className="right num">{fmtPct(Math.abs(t.max_dd || 0), 1)}</td>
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
