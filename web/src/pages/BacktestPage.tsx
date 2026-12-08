import { useMemo, useState } from "react";
import type { EChartsOption } from "echarts";
import { EChart } from "../components/EChart";
import { MetricStrip, Panel, Seg } from "../components/ui";
import { StrategyHeader, type StrategyMode } from "../components/StrategyHeader";
import type { AttributionData, OverviewData, StrategiesData } from "../types";
import {
  alignBench,
  dailyReturnsPct,
  deriveBench,
  excessRiskStats,
  rangeMetricItems,
  rangeStats,
  rangeYearly,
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
  const [scale, setScale] = useState<"linear" | "log">("linear");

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
  const stats = useMemo(() => rangeStats(sliced.values, sliced.dates), [sliced]);
  const benchStats = useMemo(() => (sliced.bench ? rangeStats(sliced.bench, sliced.dates) : null), [sliced]);
  const excessRisk = useMemo(() => excessRiskStats(sliced.values, sliced.bench), [sliced]);
  const items = useMemo(() => rangeMetricItems(stats, benchStats, excessRisk), [stats, benchStats, excessRisk]);

  const navOption = useMemo<EChartsOption>(() => {
    const isLog = scale === "log";
    const fmtPoint = (v: number | null | undefined) => {
      if (v == null) return null;
      return isLog ? Number(v.toFixed(4)) : Number(((v - 1) * 100).toFixed(2));
    };
    const mddMarks: { name: string; coord: [string, number]; itemStyle: { color: string } }[] = [];
    if (stats.mddStartIdx != null && stats.mddEndIdx != null) {
      const sVal = fmtPoint(sliced.values[stats.mddStartIdx]);
      const eVal = fmtPoint(sliced.values[stats.mddEndIdx]);
      if (sVal != null) {
        mddMarks.push({
          name: "回撤起点",
          coord: [sliced.dates[stats.mddStartIdx], sVal],
          itemStyle: { color: DOWN },
        });
      }
      if (eVal != null) {
        mddMarks.push({
          name: "回撤低点",
          coord: [sliced.dates[stats.mddEndIdx], eVal],
          itemStyle: { color: DOWN },
        });
      }
    }
    const lines: Record<string, unknown>[] = [
      {
        name: "策略",
        type: "line",
        data: sliced.values.map(fmtPoint),
        showSymbol: false,
        lineStyle: { width: 2, color: UP },
        itemStyle: { color: UP },
        areaStyle: isLog ? undefined : { color: "rgba(229,72,77,0.06)" },
        markPoint: mddMarks.length
          ? { symbol: "circle", symbolSize: 7, label: { show: false }, data: mddMarks }
          : undefined,
      },
    ];
    if (showBench && sliced.bench) {
      lines.push({
        name: "基准 · 全A等权",
        type: "line",
        data: sliced.bench.map(fmtPoint),
        showSymbol: false,
        lineStyle: { width: 1.6, color: MUTED },
        itemStyle: { color: MUTED },
      });
      lines.push({
        name: "超额",
        type: "line",
        data: sliced.values.map((v, i) => {
          const b = sliced.bench?.[i];
          if (v == null || b == null || b <= 0) return null;
          const ratio = v / b;
          return isLog ? Number(ratio.toFixed(4)) : Number(((ratio - 1) * 100).toFixed(2));
        }),
        showSymbol: false,
        lineStyle: { width: 1.4, color: ACCENT, type: "dashed" },
        itemStyle: { color: ACCENT },
      });
    }
    const daily = dailyReturnsPct(sliced.values);
    return {
      tooltip: {
        trigger: "axis",
        valueFormatter: (v) => (v == null ? "—" : isLog ? `${v}` : `${v}%`),
      },
      axisPointer: { link: [{ xAxisIndex: "all" }] },
      legend: { top: 0, right: 0, itemWidth: 12, itemHeight: 2 },
      grid: [
        { left: 52, right: 20, top: 28, height: "48%" },
        { left: 52, right: 20, top: "61%", height: "14%" },
        { left: 52, right: 20, top: "80%", height: "14%" },
      ],
      xAxis: [
        { type: "category", data: sliced.dates, boundaryGap: false, axisLabel: { show: false } },
        { type: "category", data: sliced.dates, boundaryGap: false, gridIndex: 1, axisLabel: { show: false } },
        { type: "category", data: sliced.dates, boundaryGap: false, gridIndex: 2 },
      ],
      yAxis: [
        isLog
          ? { type: "log", scale: true, axisLabel: { formatter: (v: number) => `${v.toFixed(1)}x` } }
          : { type: "value", scale: true, axisLabel: { formatter: "{value}%" } },
        { type: "value", gridIndex: 1, max: 0, splitNumber: 2, axisLabel: { formatter: "{value}%" } },
        { type: "value", gridIndex: 2, splitNumber: 2, axisLabel: { formatter: "{value}%" } },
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
        {
          name: "日收益",
          type: "bar",
          xAxisIndex: 2,
          yAxisIndex: 2,
          data: daily.map((v) => ({
            value: v,
            itemStyle: { color: (v ?? 0) >= 0 ? UP : DOWN },
          })),
        },
      ],
    };
  }, [sliced, showBench, scale, stats]);

  const isSubRange = !!custom || range !== "all";
  const yearlyOption = useMemo<EChartsOption | null>(() => {
    const t = strategies.tiers[strategyKey];
    const fullMap =
      t?.yearly ??
      (strategyKey === "etf_monthly"
        ? strategies.etf.yearly
        : strategyKey === "inc_pure"
          ? strategies.inc_pure.yearly
          : {});
    const map = isSubRange ? rangeYearly(sliced.dates, sliced.values) : fullMap;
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
  }, [strategyKey, strategies, isSubRange, sliced]);

  const active: SubTab = hasAttribution ? sub : "perf";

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

      {hasAttribution && (
        <div className="detail-toolbar">
          <Seg<SubTab>
            items={[
              { key: "perf", label: "收益概述" },
              { key: "attribution", label: "归因分析" },
            ]}
            value={active}
            onChange={setSub}
          />
          {active === "attribution" && <span className="meta">归因分析基于全样本回测数据</span>}
        </div>
      )}

      {active === "perf" && (
        <>
          <MetricStrip items={items} flat />
          <Panel title="收益曲线 · 回撤 · 日收益" extra={scale === "log" ? "对数净值倍数 · 绿点为最大回撤起止" : "累计收益率 · 绿点为最大回撤起止"}>
            <div className="chart-toolbar">
              <div className="chart-toolbar-left">
                <Seg
                  items={RANGES}
                  value={custom ? null : range}
                  onChange={(k) => {
                    setCustom(null);
                    setRange(k);
                  }}
                />
                <Seg<"linear" | "log">
                  items={[
                    { key: "linear", label: "普通轴" },
                    { key: "log", label: "对数轴" },
                  ]}
                  value={scale}
                  onChange={setScale}
                />
                {sliced.bench && (
                  <label className="check">
                    <input type="checkbox" checked={showBench} onChange={(e) => setShowBench(e.target.checked)} />
                    基准与超额
                  </label>
                )}
              </div>
              <div className="chart-toolbar-right">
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
              </div>
            </div>
            <EChart option={navOption} height={480} dark={dark} />
          </Panel>
          {yearlyOption && (
            <Panel title="分年收益" extra={isSubRange ? `${shownStart} ~ ${shownEnd}` : "全样本"}>
              <EChart option={yearlyOption} height={240} dark={dark} />
            </Panel>
          )}
        </>
      )}

      {active === "attribution" && attribution && <AttributionPage data={attribution} dark={dark} tier={strategyKey} />}
    </div>
  );
}
