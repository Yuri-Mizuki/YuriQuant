import { useMemo, useState } from "react";
import type { EChartsOption } from "echarts";
import { EChart } from "../components/EChart";
import { MetricStrip, Panel, Seg } from "../components/ui";
import { StrategyHeader, type StrategyMode } from "../components/StrategyHeader";
import type { AttributionData, OverviewData, StrategiesData } from "../types";
import {
  alignBench,
  deriveBench,
  rangeMetricItems,
  rangeStats,
  RANGES,
  sliceDates,
  sliceRange,
  type NavBlock,
  type RangeKey,
} from "../utils/series";
import { ACCENT, DOWN, MUTED, UP } from "../utils/colors";
import { AttributionPage } from "./AttributionPage";

interface Props {
  strategyKey: string;
  overview: OverviewData;
  strategies: StrategiesData;
  attribution: AttributionData | null;
  dark: boolean;
  hasAccount: boolean;
  onMode: (m: StrategyMode) => void;
  onBack: () => void;
}

type SubTab = "perf" | "attribution";

/** 所有策略统一挂「全A等权」基准；缺全局序列时回落到归因超额反推（仅 alpha 三档有）。 */
function navBlockOf(key: string, strategies: StrategiesData, attribution: AttributionData | null): NavBlock {
  let block: NavBlock;
  if (strategies.tiers[key]) {
    block = {
      dates: strategies.nav.dates || [],
      values: strategies.nav.series?.[key] || [],
      dd: strategies.drawdown.series?.[key] || [],
    };
  } else if (key === "etf_monthly" && strategies.etf.nav) {
    block = { dates: strategies.etf.nav.dates || [], values: strategies.etf.nav.values || [], dd: strategies.etf.nav.dd || [] };
  } else if (key === "inc_pure" && strategies.inc_pure.nav) {
    block = {
      dates: strategies.inc_pure.nav.dates || [],
      values: strategies.inc_pure.nav.values || [],
      dd: strategies.inc_pure.nav.dd || [],
    };
  } else {
    return { dates: [], values: [] };
  }
  block.bench =
    alignBench(block, strategies.bench) ?? deriveBench(block, attribution?.excess?.tiers?.[key]?.excess_curve);
  return block;
}

/** 回测页面：区间可选、指标随区间重算、带基准与超额；归因/仓位是回测的解释层。 */
export function BacktestPage({ strategyKey, overview, strategies, attribution, dark, hasAccount, onMode, onBack }: Props) {
  const [sub, setSub] = useState<SubTab>("perf");
  const [range, setRange] = useState<RangeKey>("all");
  const [custom, setCustom] = useState<{ start: string; end: string } | null>(null);
  const [showBench, setShowBench] = useState(true);

  const card = overview.cards.find((c) => c.key === strategyKey);
  const hasAttribution = !!attribution?.excess?.tiers?.[strategyKey];

  const block = useMemo(() => navBlockOf(strategyKey, strategies, attribution), [strategyKey, strategies, attribution]);
  const sliced = useMemo(
    () => (custom ? sliceDates(block, custom.start, custom.end) : sliceRange(block, range)),
    [block, range, custom],
  );

  const fullStart = block.dates[0] || "";
  const fullEnd = block.dates[block.dates.length - 1] || "";
  const shownStart = custom?.start || sliced.dates[0] || fullStart;
  const shownEnd = custom?.end || sliced.dates[sliced.dates.length - 1] || fullEnd;
  const stats = useMemo(() => rangeStats(sliced.values), [sliced]);
  const benchStats = useMemo(() => (sliced.bench ? rangeStats(sliced.bench) : null), [sliced]);
  const items = useMemo(() => rangeMetricItems(stats, benchStats), [stats, benchStats]);

  const navOption = useMemo<EChartsOption>(() => {
    const pct = (v: number | null | undefined) => (v == null ? null : Number(((v - 1) * 100).toFixed(2)));
    const lines: Record<string, unknown>[] = [
      {
        name: "策略",
        type: "line",
        data: sliced.values.map(pct),
        showSymbol: false,
        lineStyle: { width: 2, color: UP },
        itemStyle: { color: UP },
        areaStyle: { color: "rgba(229,72,77,0.06)" },
      },
    ];
    if (showBench && sliced.bench) {
      lines.push({
        name: "基准 · 全A等权",
        type: "line",
        data: sliced.bench.map(pct),
        showSymbol: false,
        lineStyle: { width: 1.6, color: MUTED },
        itemStyle: { color: MUTED },
      });
      lines.push({
        name: "超额",
        type: "line",
        data: sliced.values.map((v, i) => {
          const b = sliced.bench?.[i];
          return v == null || b == null ? null : Number((((1 + v) / (1 + b) - 1) * 100).toFixed(2));
        }),
        showSymbol: false,
        lineStyle: { width: 1.4, color: ACCENT, type: "dashed" },
        itemStyle: { color: ACCENT },
      });
    }
    return {
      tooltip: { trigger: "axis", valueFormatter: (v) => `${v}%` },
      legend: { top: 0, right: 0, itemWidth: 12, itemHeight: 2 },
      grid: [
        { left: 48, right: 20, top: 30, height: "54%" },
        { left: 48, right: 20, top: "76%", height: "18%" },
      ],
      xAxis: [
        { type: "category", data: sliced.dates, boundaryGap: false, axisLabel: { show: false } },
        { type: "category", data: sliced.dates, boundaryGap: false, gridIndex: 1 },
      ],
      yAxis: [
        { type: "value", scale: true, axisLabel: { formatter: "{value}%" } },
        { type: "value", gridIndex: 1, max: 0, axisLabel: { formatter: "{value}%" } },
      ],
      series: [
        ...lines,
        {
          name: "回撤",
          type: "line",
          xAxisIndex: 1,
          yAxisIndex: 1,
          data: (sliced.dd || []).map((v) => (v == null ? null : Number((v * 100).toFixed(2)))),
          showSymbol: false,
          lineStyle: { width: 1.2, color: DOWN },
          itemStyle: { color: DOWN },
          areaStyle: { color: "rgba(48,164,108,0.16)" },
        },
      ],
    };
  }, [sliced, showBench]);

  const yearlyOption = useMemo<EChartsOption | null>(() => {
    const t = strategies.tiers[strategyKey];
    const map = t?.yearly || (strategyKey === "etf_monthly" ? strategies.etf.yearly : strategies.inc_pure.yearly);
    const entries = Object.entries(map || {}).sort(([a], [b]) => a.localeCompare(b));
    if (!entries.length) return null;
    return {
      tooltip: { trigger: "axis", valueFormatter: (v) => `${Number(v).toFixed(2)}%` },
      grid: { left: 44, right: 16, top: 16, bottom: 26 },
      xAxis: { type: "category", data: entries.map(([y]) => y) },
      yAxis: { type: "value", axisLabel: { formatter: "{value}%" } },
      series: [
        {
          type: "bar",
          barMaxWidth: 34,
          data: entries.map(([, v]) => ({
            value: Number((v * 100).toFixed(2)),
            itemStyle: { color: v >= 0 ? UP : DOWN, borderRadius: [4, 4, 0, 0] },
          })),
        },
      ],
    };
  }, [strategyKey, strategies]);

  const tabs: { key: SubTab; label: string; show: boolean }[] = [
    { key: "perf", label: "收益概述", show: true },
    { key: "attribution", label: "归因分析", show: hasAttribution },
  ];
  const visibleTabs = tabs.filter((t) => t.show);
  const active = visibleTabs.some((t) => t.key === sub) ? sub : "perf";

  return (
    <div>
      <StrategyHeader
        label={card?.label || strategyKey}
        kind={card?.kind}
        meta={card?.metrics?.window || ""}
        mode="backtest"
        hasAccount={hasAccount}
        onMode={onMode}
        onBack={onBack}
      />

      <div className="detail-body">
        <nav className="subnav">
          {visibleTabs.map((t) => (
            <button key={t.key} className={`subnav-btn ${active === t.key ? "active" : ""}`} onClick={() => setSub(t.key)}>
              {t.label}
            </button>
          ))}
        </nav>

        <div className="detail-main">
          {active === "perf" && (
            <>
              <div className="detail-toolbar">
                <Seg
                  items={RANGES}
                  value={custom ? null : range}
                  onChange={(k) => {
                    setCustom(null);
                    setRange(k);
                  }}
                />
                <div className="date-range">
                  <input
                    type="date"
                    className="select num"
                    value={shownStart}
                    min={fullStart}
                    max={shownEnd || fullEnd}
                    onChange={(e) => setCustom({ start: e.target.value, end: shownEnd })}
                  />
                  <span className="meta">至</span>
                  <input
                    type="date"
                    className="select num"
                    value={shownEnd}
                    min={shownStart || fullStart}
                    max={fullEnd}
                    onChange={(e) => setCustom({ start: shownStart, end: e.target.value })}
                  />
                  {custom && (
                    <button className="link-btn" onClick={() => setCustom(null)}>
                      重置
                    </button>
                  )}
                </div>
                {sliced.bench && (
                  <label className="check">
                    <input type="checkbox" checked={showBench} onChange={(e) => setShowBench(e.target.checked)} />
                    基准与超额
                  </label>
                )}
              </div>
              <MetricStrip items={items} cols={4} />
              <Panel title="净值 · 回撤">
                <EChart option={navOption} height={400} dark={dark} />
              </Panel>
              {yearlyOption && (
                <Panel title="分年收益">
                  <EChart option={yearlyOption} height={240} dark={dark} />
                </Panel>
              )}
            </>
          )}

          {active === "attribution" && attribution && <AttributionPage data={attribution} dark={dark} tier={strategyKey} />}
        </div>
      </div>
    </div>
  );
}
