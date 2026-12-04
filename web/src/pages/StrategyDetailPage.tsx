import { useMemo, useState } from "react";
import type { EChartsOption } from "echarts";
import { EChart } from "../components/EChart";
import { Kpi, PageHead, Panel, Seg } from "../components/ui";
import type { OverviewData, StrategiesData } from "../types";
import { fmtNum, fmtPct, fmtSignedPct, signClass } from "../utils/format";
import { DOWN, UP } from "../utils/colors";

interface Props {
  selectedKey: string;
  overview: OverviewData;
  strategies: StrategiesData;
  dark: boolean;
  onSelectStrategy: (key: string) => void;
}

type RangeKey = "all" | "5y" | "3y" | "1y";

const RANGES: { key: RangeKey; label: string }[] = [
  { key: "all", label: "全部" },
  { key: "5y", label: "5Y" },
  { key: "3y", label: "3Y" },
  { key: "1y", label: "1Y" },
];

const SHORT_KEY: Record<string, string> = {
  "yqcore-focus-k8": "K8",
  "yqcore-focus-k15": "K15",
  "yqcore-breadth": "Breadth",
  etf_monthly: "ETF",
  inc_pure: "增持事件",
};

export function StrategyDetailPage({
  selectedKey,
  overview,
  strategies,
  dark,
  onSelectStrategy,
}: Props) {
  const [range, setRange] = useState<RangeKey>("all");
  const card = overview.cards.find((c) => c.key === selectedKey) || overview.cards[0];
  const tier = strategies.tiers[selectedKey];

  const sliced = useMemo(() => {
    let dates: string[] = [];
    let navs: (number | null)[] = [];
    let dds: (number | null)[] = [];
    if (tier) {
      dates = strategies.nav.dates || [];
      navs = strategies.nav.series?.[selectedKey] || [];
      dds = strategies.drawdown.series?.[selectedKey] || [];
    } else if (selectedKey === "etf_monthly" && strategies.etf.nav) {
      dates = strategies.etf.nav.dates || [];
      navs = strategies.etf.nav.values || [];
      dds = strategies.etf.nav.dd || [];
    } else if (selectedKey === "inc_pure" && strategies.inc_pure.nav) {
      dates = strategies.inc_pure.nav.dates || [];
      navs = strategies.inc_pure.nav.values || [];
      dds = strategies.inc_pure.nav.dd || [];
    }
    if (!dates.length || !navs.length) return { dates: [], navs: [], dds: [] };
    const n = dates.length;
    const take = range === "1y" ? 252 : range === "3y" ? 756 : range === "5y" ? 1260 : n;
    const start = Math.max(0, n - take);
    const base = navs[start] || 1;
    return {
      dates: dates.slice(start),
      navs: navs.slice(start).map((v) => (v != null && base ? Number((v / base).toFixed(4)) : null)),
      dds: dds.slice(start).map((v) => (v != null ? Number((v * 100).toFixed(2)) : null)),
    };
  }, [strategies, selectedKey, range, tier]);

  const navDdOption = useMemo<EChartsOption>(
    () => ({
      tooltip: { trigger: "axis", axisPointer: { type: "cross" } },
      axisPointer: { link: [{ xAxisIndex: "all" }] },
      grid: [
        { left: 48, right: 20, top: 18, height: "56%" },
        { left: 48, right: 20, top: "74%", height: "18%" },
      ],
      xAxis: [
        { type: "category", data: sliced.dates, boundaryGap: false, axisLabel: { show: false } },
        { type: "category", data: sliced.dates, boundaryGap: false, gridIndex: 1 },
      ],
      yAxis: [
        { type: "value", scale: true },
        { type: "value", gridIndex: 1, max: 0, axisLabel: { formatter: "{value}%" } },
      ],
      series: [
        {
          name: "净值",
          type: "line",
          data: sliced.navs,
          showSymbol: false,
          lineStyle: { width: 2, color: UP },
          itemStyle: { color: UP },
          areaStyle: { color: "rgba(229,72,77,0.06)" },
        },
        {
          name: "回撤",
          type: "line",
          xAxisIndex: 1,
          yAxisIndex: 1,
          data: sliced.dds,
          showSymbol: false,
          lineStyle: { width: 1.2, color: DOWN },
          itemStyle: { color: DOWN },
          areaStyle: { color: "rgba(48,164,108,0.16)" },
        },
      ],
    }),
    [sliced],
  );

  const yearlyOption = useMemo<EChartsOption>(() => {
    const yrMap = tier
      ? tier.yearly
      : selectedKey === "etf_monthly"
        ? strategies.etf.yearly
        : strategies.inc_pure.yearly;
    const entries = Object.entries(yrMap || {}).sort(([a], [b]) => a.localeCompare(b));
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
  }, [tier, selectedKey, strategies]);

  const hasYearly =
    Object.keys((tier ? tier.yearly : selectedKey === "etf_monthly" ? strategies.etf.yearly : strategies.inc_pure.yearly) || {})
      .length > 0;

  return (
    <div>
      <PageHead title={card?.label || selectedKey}>
        <Seg
          items={overview.cards.map((c) => ({ key: c.key, label: SHORT_KEY[c.key] || c.key }))}
          value={selectedKey}
          onChange={onSelectStrategy}
        />
      </PageHead>

      {tier ? (
        <div className="grid-kpi">
          <Kpi label="年化收益" value={fmtPct(tier.ann, 1)} cls={signClass(tier.ann)} />
          <Kpi label="Sharpe" value={fmtNum(tier.sharpe)} />
          <Kpi label="最大回撤" value={fmtPct(Math.abs(tier.max_dd || 0), 1)} cls="down" />
          <Kpi label="Calmar" value={fmtNum(tier.calmar)} />
          <Kpi label="年化换手" value={fmtPct(tier.turnover, 1)} />
          <Kpi label="均持股数" value={fmtNum(tier.nhold_mean, 1)} />
        </div>
      ) : selectedKey === "etf_monthly" ? (
        <div className="grid-kpi">
          <Kpi label="年化收益" value={fmtPct(strategies.etf.metrics.ann, 1)} cls="up" />
          <Kpi label="Sharpe" value={fmtNum(strategies.etf.metrics.sharpe)} />
          <Kpi label="最大回撤" value={fmtPct(strategies.etf.metrics.max_dd, 1)} cls="down" />
          <Kpi label="信号日" value={String(strategies.etf.meta.signal_date || "—")} />
        </div>
      ) : (
        <div className="grid-kpi">
          <Kpi label="净超额" value={fmtSignedPct(strategies.inc_pure.metrics.ann_excess_net, 1)} cls="up" />
          <Kpi label="毛超额" value={fmtSignedPct(strategies.inc_pure.metrics.ann_excess_gross, 1)} cls="up" />
          <Kpi label="t 统计量" value={fmtNum(strategies.inc_pure.metrics.t_stat)} />
          <Kpi label="持有周期" value={`${strategies.inc_pure.metrics.hold_days ?? 20} 日`} />
        </div>
      )}

      {sliced.dates.length > 0 && (
        <Panel title="净值与回撤" extra={<Seg items={RANGES} value={range} onChange={setRange} />}>
          <EChart option={navDdOption} height={400} dark={dark} />
        </Panel>
      )}

      {hasYearly && (
        <Panel title="分年收益">
          <EChart option={yearlyOption} height={240} dark={dark} />
        </Panel>
      )}

      {selectedKey === "etf_monthly" && strategies.etf.signals.length > 0 && (
        <Panel title="当期配置">
          <div className="table-wrap">
            <table className="dt">
              <thead>
                <tr>
                  <th>代码</th>
                  <th>名称</th>
                  <th>类别</th>
                  <th className="right">权重</th>
                  <th className="right">目标额(万)</th>
                  <th className="right">拥挤分位</th>
                  <th className="right">折溢价</th>
                  <th>状态</th>
                </tr>
              </thead>
              <tbody>
                {strategies.etf.signals.map((r, i) => (
                  <tr key={i}>
                    <td className="num">{String(r.code ?? "")}</td>
                    <td style={{ fontWeight: 600 }}>{String(r.name ?? "")}</td>
                    <td className="muted">{String(r.category ?? "")}</td>
                    <td className="right num" style={{ fontWeight: 600 }}>{String(r.weight ?? "")}</td>
                    <td className="right num">{String(r.amount_wan ?? "")}</td>
                    <td className="right num">{String(r.crowd_pct ?? "")}</td>
                    <td className="right num">{String(r.prem20 ?? "")}</td>
                    <td><span className="badge active">{String(r.flag ?? "OK")}</span></td>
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
