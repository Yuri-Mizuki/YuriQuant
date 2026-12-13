import { useMemo, useState } from "react";
import type { EChartsOption } from "echarts";
import { EChart } from "../components/EChart";
import { MetricStrip, Panel, Seg } from "../components/ui";
import { StrategyHeader, type StrategyMode } from "../components/StrategyHeader";
import type { AttributionData, OverviewData, StrategiesData } from "../types";
import {
  alignBench,
  calcCalendarPeriods,
  deriveBench,
  excessOf,
  excessRiskStats,
  rangeMetricItems,
  rangeStats,
  rangeYearly,
  RANGES,
  sliceDates,
  sliceRange,
  summarizePeriods,
  type NavBlock,
  type RangeKey,
} from "../utils/series";
import { fmtPct, fmtSignedPct, signClass } from "../utils/format";
import { chartColors } from "../utils/colors";
import { AttributionPage } from "./AttributionPage";

interface Props {
  strategyKey: string;
  overview: OverviewData;
  strategies: StrategiesData;
  attribution: AttributionData | null;
  dark: boolean;
  hasAccount: boolean;
  onMode: (m: StrategyMode) => void;
  onSelectStrategy?: (key: string) => void;
  onBack: () => void;
}

type SubTab = "perf" | "attribution";
type PeriodFreq = "month" | "week";
type PeriodField = "ret" | "excess";

const MONTHS = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12];

function heatBg(v: number | null | undefined, dark: boolean): string | undefined {
  if (v == null || !Number.isFinite(v) || v === 0) return undefined;
  const a = Math.min(0.24, Math.max(0.05, Math.abs(v) * 1.4));
  if (v > 0) return dark ? `rgba(255,99,105,${a.toFixed(3)})` : `rgba(229,72,77,${a.toFixed(3)})`;
  return dark ? `rgba(61,214,140,${a.toFixed(3)})` : `rgba(48,164,108,${a.toFixed(3)})`;
}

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
export function BacktestPage({ strategyKey, overview, strategies, attribution, dark, hasAccount, onMode, onSelectStrategy, onBack }: Props) {
  const [sub, setSub] = useState<SubTab>("perf");
  const [range, setRange] = useState<RangeKey>("all");
  const [custom, setCustom] = useState<{ start: string; end: string } | null>(null);
  const [showBench, setShowBench] = useState(true);
  const [scale, setScale] = useState<"linear" | "log">("linear");
  const [periodFreq, setPeriodFreq] = useState<PeriodFreq>("month");
  const [periodField, setPeriodField] = useState<PeriodField>("ret");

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
    const c = chartColors(dark);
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
          itemStyle: { color: c.down },
        });
      }
      if (eVal != null) {
        mddMarks.push({
          name: "回撤低点",
          coord: [sliced.dates[stats.mddEndIdx], eVal],
          itemStyle: { color: c.down },
        });
      }
    }
    const navFmt = (v: unknown) => (v == null ? "—" : isLog ? `${v}x` : `${v}%`);
    const pctFmt = (v: unknown) => (v == null ? "—" : `${v}%`);
    const lines: Record<string, unknown>[] = [
      {
        name: "策略",
        type: "line",
        data: sliced.values.map(fmtPoint),
        tooltip: { valueFormatter: navFmt },
        showSymbol: false,
        lineStyle: { width: 2, color: c.up },
        itemStyle: { color: c.up },
        areaStyle: isLog ? undefined : { color: c.upArea },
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
        tooltip: { valueFormatter: navFmt },
        showSymbol: false,
        lineStyle: { width: 1.6, color: c.muted },
        itemStyle: { color: c.muted },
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
        tooltip: { valueFormatter: navFmt },
        showSymbol: false,
        lineStyle: { width: 1.4, color: c.accent, type: "dashed" },
        itemStyle: { color: c.accent },
      });
    }
    return {
      tooltip: { trigger: "axis" },
      axisPointer: { link: [{ xAxisIndex: "all" }] },
      legend: { top: 0, right: 0, itemWidth: 12, itemHeight: 2 },
      grid: [
        { left: 60, right: 20, top: 28, height: "56%" },
        { left: 60, right: 20, top: "68%", height: "16%" },
      ],
      dataZoom: [
        { type: "inside", xAxisIndex: [0, 1], start: 0, end: 100 },
        { type: "slider", xAxisIndex: [0, 1], height: 18, bottom: 8, brushSelect: false },
      ],
      xAxis: [
        { type: "category", data: sliced.dates, boundaryGap: false, axisLabel: { show: false } },
        { type: "category", data: sliced.dates, boundaryGap: false, gridIndex: 1 },
      ],
      yAxis: [
        isLog
          ? { type: "log", scale: true, axisLabel: { formatter: (v: number) => `${v.toFixed(1)}x` } }
          : { type: "value", scale: true, axisLabel: { formatter: "{value}%" } },
        { type: "value", gridIndex: 1, max: 0, splitNumber: 2, axisLabel: { formatter: "{value}%" } },
      ],
      series: [
        ...lines,
        {
          name: "回撤",
          type: "line",
          xAxisIndex: 1,
          yAxisIndex: 1,
          data: (sliced.dd || []).map((v) => (v == null ? null : Number((v * 100).toFixed(2)))),
          tooltip: { valueFormatter: pctFmt },
          showSymbol: false,
          lineStyle: { width: 1.2, color: c.down },
          itemStyle: { color: c.down },
          areaStyle: { color: c.downArea },
        },
      ],
    };
  }, [sliced, showBench, scale, stats, dark]);

  const isSubRange = !!custom || range !== "all";
  const yearlyOption = useMemo<EChartsOption | null>(() => {
    const c = chartColors(dark);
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
      grid: { left: 48, right: 16, top: 16, bottom: 26 },
      xAxis: { type: "category", data: entries.map(([y]) => y) },
      yAxis: { type: "value", axisLabel: { formatter: "{value}%" } },
      series: [
        {
          type: "bar",
          barMaxWidth: 34,
          data: entries.map(([, v]) => ({
            value: Number((v * 100).toFixed(2)),
            itemStyle: { color: v >= 0 ? c.up : c.down, borderRadius: [4, 4, 0, 0] },
          })),
        },
      ],
    };
  }, [strategyKey, strategies, isSubRange, sliced, dark]);

  const effField: PeriodField = sliced.bench ? periodField : "ret";
  const periodItems = useMemo(
    () => calcCalendarPeriods(sliced.dates, sliced.values, sliced.bench, periodFreq),
    [sliced, periodFreq],
  );
  const periodSummary = useMemo(
    () => summarizePeriods(periodItems, effField),
    [periodItems, effField],
  );

  const monthMatrix = useMemo(() => {
    if (periodFreq !== "month") return [];
    const byYear = new Map<string, Map<number, (typeof periodItems)[number]>>();
    for (const it of periodItems) {
      let row = byYear.get(it.year);
      if (!row) {
        row = new Map();
        byYear.set(it.year, row);
      }
      row.set(it.month, it);
    }
    const portYr = rangeYearly(sliced.dates, sliced.values);
    const benchYr = sliced.bench ? rangeYearly(sliced.dates, sliced.bench) : {};
    return Array.from(byYear.entries())
      .sort(([a], [b]) => b.localeCompare(a))
      .map(([year, months]) => {
        const pY = portYr[year] ?? null;
        const bY = benchYr[year] ?? null;
        const yVal = effField === "excess" ? excessOf(pY, bY) : pY;
        return { year, months, yVal };
      });
  }, [periodFreq, periodItems, sliced, effField]);

  const weekBarOption = useMemo<EChartsOption | null>(() => {
    if (periodFreq !== "week" || !periodItems.length) return null;
    const c = chartColors(dark);
    return {
      tooltip: {
        trigger: "axis",
        valueFormatter: (v) => (v == null ? "—" : `${Number(v).toFixed(2)}%`),
      },
      grid: { left: 52, right: 16, top: 16, bottom: 52 },
      xAxis: { type: "category", data: periodItems.map((p) => p.key) },
      yAxis: { type: "value", axisLabel: { formatter: "{value}%" } },
      dataZoom: [
        { type: "inside", start: Math.max(0, 100 - Math.round((52 / Math.max(periodItems.length, 1)) * 100)), end: 100 },
        { type: "slider", height: 18, bottom: 8, brushSelect: false },
      ],
      series: [
        {
          name: effField === "excess" ? "周超额" : "周收益",
          type: "bar",
          data: periodItems.map((p) => {
            const v = effField === "excess" ? p.excess : p.ret;
            return {
              value: v == null ? null : Number((v * 100).toFixed(2)),
              itemStyle: { color: (v ?? 0) >= 0 ? c.up : c.down, borderRadius: [2, 2, 0, 0] },
            };
          }),
        },
      ],
    };
  }, [periodFreq, periodItems, effField, dark]);

  const active: SubTab = hasAttribution ? sub : "perf";

  return (
    <div>
      <StrategyHeader
        label={card?.label || strategyKey}
        strategyKey={strategyKey}
        strategies={overview.cards.map((c) => ({ key: c.key, label: c.label }))}
        kind={card?.kind}
        meta={card?.metrics?.window || ""}
        mode="backtest"
        hasAccount={hasAccount}
        onMode={onMode}
        onSelectStrategy={onSelectStrategy}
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
          <Panel title="收益曲线 · 回撤" extra={scale === "log" ? "对数净值倍数 · 绿点为最大回撤起止" : "累计收益率 · 绿点为最大回撤起止"}>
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
            <EChart option={navOption} height={420} dark={dark} />
          </Panel>
          {yearlyOption && (
            <Panel title="分年收益" extra={isSubRange ? `${shownStart} ~ ${shownEnd}` : "全样本"}>
              <EChart option={yearlyOption} height={240} dark={dark} />
            </Panel>
          )}
          {periodItems.length > 0 && (
            <Panel
              title="分期收益"
              extra={
                <div className="controls">
                  {sliced.bench && (
                    <Seg<PeriodField>
                      items={[
                        { key: "ret", label: "绝对收益" },
                        { key: "excess", label: "超额收益" },
                      ]}
                      value={effField}
                      onChange={setPeriodField}
                    />
                  )}
                  <Seg<PeriodFreq>
                    items={[
                      { key: "month", label: "月度" },
                      { key: "week", label: "周度" },
                    ]}
                    value={periodFreq}
                    onChange={setPeriodFreq}
                  />
                </div>
              }
            >
              <div className="period-summary num">
                <span>共 <strong>{periodSummary.count}</strong> {periodFreq === "month" ? "个月" : "周"}</span>
                <span>胜率 <strong>{fmtPct(periodSummary.winRate, 1)}</strong></span>
                {effField === "ret" && periodSummary.excessWinRate != null && (
                  <span>超额胜率 <strong>{fmtPct(periodSummary.excessWinRate, 1)}</strong></span>
                )}
                {periodSummary.best && (
                  <span>
                    最好 <strong className={signClass(periodSummary.best.val)}>{fmtSignedPct(periodSummary.best.val, 1)}</strong>
                    <span className="muted"> ({periodSummary.best.key})</span>
                  </span>
                )}
                {periodSummary.worst && (
                  <span>
                    最差 <strong className={signClass(periodSummary.worst.val)}>{fmtSignedPct(periodSummary.worst.val, 1)}</strong>
                    <span className="muted"> ({periodSummary.worst.key})</span>
                  </span>
                )}
                <span>最长连盈/连亏 <strong>{periodSummary.maxWinStreak} / {periodSummary.maxLoseStreak}</strong></span>
              </div>

              {periodFreq === "month" ? (
                <div className="table-wrap">
                  <table className="dt compact heat-table">
                    <thead>
                      <tr>
                        <th>年份</th>
                        {MONTHS.map((m) => (
                          <th key={m} className="right">{m}月</th>
                        ))}
                        <th className="right">全年</th>
                      </tr>
                    </thead>
                    <tbody>
                      {monthMatrix.map((row) => (
                        <tr key={row.year}>
                          <td className="num" style={{ fontWeight: 600 }}>{row.year}</td>
                          {MONTHS.map((m) => {
                            const it = row.months.get(m);
                            const v = it ? (effField === "excess" ? it.excess : it.ret) : null;
                            const tip = it
                              ? `${it.startDate} ~ ${it.endDate}\n策略 ${fmtSignedPct(it.ret, 2)}${it.benchRet != null ? ` · 基准 ${fmtSignedPct(it.benchRet, 2)} · 超额 ${fmtSignedPct(it.excess, 2)}` : ""}`
                              : undefined;
                            return (
                              <td
                                key={m}
                                className={`right num ${signClass(v)}`}
                                style={{ background: heatBg(v, dark) }}
                                title={tip}
                              >
                                {v == null ? "—" : fmtSignedPct(v, 1)}
                              </td>
                            );
                          })}
                          <td
                            className={`right num ${signClass(row.yVal)}`}
                            style={{ fontWeight: 650, background: heatBg(row.yVal, dark) }}
                          >
                            {row.yVal == null ? "—" : fmtSignedPct(row.yVal, 1)}
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              ) : (
                weekBarOption && <EChart option={weekBarOption} height={240} dark={dark} />
              )}
            </Panel>
          )}
        </>
      )}

      {active === "attribution" && attribution && <AttributionPage data={attribution} dark={dark} tier={strategyKey} />}
    </div>
  );
}
