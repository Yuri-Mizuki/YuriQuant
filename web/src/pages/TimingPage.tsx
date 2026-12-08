import { useMemo } from "react";
import type { EChartsOption } from "echarts";
import { EChart } from "../components/EChart";
import { MetricStrip, Panel, PageHead } from "../components/ui";
import type { TimingData } from "../types";
import { fmtNum, fmtPct } from "../utils/format";
import { ACCENT, MUTED, UP } from "../utils/colors";

interface Props {
  data: TimingData | null;
  dark: boolean;
}

export function TimingPage({ data, dark }: Props) {
  const posOption = useMemo<EChartsOption>(() => {
    const p = data?.position;
    const n = p?.dates.length || 0;
    const start = n > 500 ? Math.round((1 - 500 / n) * 100) : 0;
    return {
      tooltip: { trigger: "axis" },
      legend: { top: 0, right: 0, itemWidth: 12, itemHeight: 2 },
      grid: { left: 44, right: 52, top: 30, bottom: 56 },
      xAxis: { type: "category", data: p?.dates || [], boundaryGap: false },
      yAxis: [
        { type: "value", min: 0, max: 100, axisLabel: { formatter: "{value}%" } },
        { type: "value", scale: true, splitLine: { show: false } },
      ],
      dataZoom: [
        { type: "inside", start, end: 100 },
        { type: "slider", start, end: 100, height: 18, bottom: 8 },
      ],
      series: [
        { name: "参考仓位", type: "line", data: p?.raw || [], showSymbol: false, lineStyle: { width: 1.8, color: UP }, itemStyle: { color: UP } },
        { name: "执行仓位", type: "line", step: "end", data: p?.exec || [], showSymbol: false, lineStyle: { width: 1.5, color: ACCENT, type: "dashed" }, itemStyle: { color: ACCENT } },
        { name: "国证A指", type: "line", yAxisIndex: 1, data: p?.bench || [], showSymbol: false, lineStyle: { width: 1, color: MUTED }, itemStyle: { color: MUTED } },
      ],
    };
  }, [data]);

  const navOption = useMemo<EChartsOption>(() => {
    const v = data?.nav;
    const line = (name: string, d: (number | null)[] | undefined, color: string, w = 1.6) => ({
      name,
      type: "line" as const,
      data: d || [],
      showSymbol: false,
      lineStyle: { width: w, color },
      itemStyle: { color },
    });
    return {
      tooltip: { trigger: "axis" },
      legend: { top: 0, right: 0, itemWidth: 12, itemHeight: 2 },
      grid: { left: 44, right: 16, top: 30, bottom: 28 },
      xAxis: { type: "category", data: v?.dates || [], boundaryGap: false },
      yAxis: { type: "value", scale: true },
      series: [
        line("估值定仓位", v?.strategy, UP, 2),
        line("60/40", v?.fixed6040, ACCENT),
        line("满仓国证A指", v?.full, MUTED),
      ],
    };
  }, [data]);

  if (!data) return <div className="empty">加载中…</div>;
  if (!data.available) return <div className="empty">暂无数据</div>;

  const live = data.live_weight ?? 0;
  const d = data.decomp || {};

  return (
    <div>
      <PageHead title="市场仓位">
        <span className="meta num">{data.as_of}</span>
      </PageHead>
      <div className="meta" style={{ marginBottom: 14 }}>
        基于宏观估值、趋势与波动的独立市场仓位参考（与各股票策略自带的 overlay 风控解耦，月频执行为主口径）。
      </div>

      <div className="hero">
        <div>
          <div className="hero-label">参考仓位</div>
          <div className="hero-num num">
            {(live * 100).toFixed(0)}
            <small>%</small>
          </div>
          <div className="hero-bar">
            <span style={{ width: `${live * 100}%` }} />
          </div>
          <div className="hero-sub">
            沪深300 {(live * 100).toFixed(0)}% · 国债 {(100 - live * 100).toFixed(0)}%
          </div>
        </div>
        <div className="hero-grid" style={{ display: "block" }}>
          <MetricStrip
            cols={2}
            compact
            items={[
              { label: "估值仓位", value: fmtPct(d.w_val, 0) },
              { label: "趋势加成", value: `${d.trend != null && d.trend >= 0 ? "+" : ""}${((d.trend ?? 0) * 100).toFixed(0)}pp` },
              { label: "波动缩放", value: `×${fmtNum(d.scale, 2)}` },
              { label: "月频执行", value: fmtPct(data.exec_weight, 0) },
            ]}
          />
        </div>
      </div>

      <Panel title="历史仓位">
        <EChart option={posOption} height={360} dark={dark} />
      </Panel>

      <div className="grid-2">
        <Panel title="指标位置">
          <div className="gauges">
            {(data.indicators || []).map((i) => {
              const pos = i.pct == null ? null : (i.higher_better ? i.pct : 1 - i.pct) * 100;
              return (
                <div key={i.name} className="gauge-row">
                  <div className="gauge-head">
                    <span>{i.name}</span>
                    <span>
                      <b className="num">{i.value}</b>
                      <em>{i.status}</em>
                    </span>
                  </div>
                  <div className="gauge">{pos != null && <span style={{ left: `${pos}%` }} />}</div>
                </div>
              );
            })}
          </div>
        </Panel>
        <Panel title="回测对比">
          <EChart option={navOption} height={230} dark={dark} />
          <table className="dt compact">
            <thead>
              <tr>
                <th />
                <th className="right">年化收益</th>
                <th className="right">年化波动</th>
                <th className="right">Sharpe</th>
                <th className="right">最大回撤</th>
                <th className="right">Calmar</th>
              </tr>
            </thead>
            <tbody>
              {(data.perf || []).map((r) => (
                <tr key={r.key} className={r.key === "strategy" ? "hl" : ""}>
                  <td>{r.label}</td>
                  <td className="right num">{fmtPct(r.annual_return, 1)}</td>
                  <td className="right num">{fmtPct(r.annual_vol, 1)}</td>
                  <td className="right num">{fmtNum(r.sharpe, 2)}</td>
                  <td className="right num">{fmtPct(r.max_drawdown == null ? null : Math.abs(r.max_drawdown), 1)}</td>
                  <td className="right num">{fmtNum(r.calmar, 2)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </Panel>
      </div>
    </div>
  );
}
