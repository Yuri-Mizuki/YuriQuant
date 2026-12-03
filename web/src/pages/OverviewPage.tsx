import { useMemo } from "react";
import type { EChartsOption } from "echarts";
import { ArrowRight } from "lucide-react";
import { EChart } from "../components/EChart";
import type { OverviewData, StrategiesData } from "../types";
import { fmtNum, fmtPct, fmtSignedPct, kindLabel, signClass } from "../utils/format";

interface Props {
  overview: OverviewData;
  strategies: StrategiesData;
  dark: boolean;
  onSelectStrategy: (key: string) => void;
}

const TIER_COLORS: Record<string, string> = {
  "yqcore-focus-k8": "#dc2626",
  "yqcore-focus-k15": "#2563eb",
  "yqcore-breadth": "#0ea5e9",
};

export function OverviewPage({ overview, strategies, dark, onSelectStrategy }: Props) {
  const navOption = useMemo<EChartsOption>(() => {
    const dates = strategies.nav.dates || [];
    const series = Object.entries(strategies.nav.series || {}).map(([key, vals]) => ({
      name: strategies.tiers[key]?.tier || key,
      type: "line" as const,
      data: vals,
      showSymbol: false,
      lineStyle: { width: 2, color: TIER_COLORS[key] },
      itemStyle: { color: TIER_COLORS[key] },
    }));
    return {
      tooltip: { trigger: "axis" },
      legend: { top: 0, right: 8 },
      grid: { left: 52, right: 20, top: 36, bottom: 52 },
      xAxis: { type: "category", data: dates, boundaryGap: false },
      yAxis: { type: "value", scale: true, name: "净值" },
      dataZoom: [
        { type: "inside", start: 0, end: 100 },
        { type: "slider", height: 20, bottom: 10 },
      ],
      series,
    };
  }, [strategies]);

  const years = useMemo(() => {
    const ys = new Set<string>();
    Object.values(strategies.tiers).forEach((t) => {
      Object.keys(t.yearly || {}).forEach((y) => ys.add(y));
    });
    return Array.from(ys).sort();
  }, [strategies]);

  const activeTasks = overview.schedule.filter((t) => t.status === "active").length;

  return (
    <div>
      <div className="page-head">
        <div>
          <h1 className="page-title">策略总览</h1>
          <p className="page-sub">
            YuriQuant 统一控制台 · 口径 {strategies.meta.profile} / {strategies.meta.execution} · Overlay{" "}
            {strategies.meta.overlay || "无"} · 截至 {strategies.meta.end_align || "—"}
          </p>
        </div>
        <div className="controls">
          <span className="badge alpha">登记策略 {overview.catalog_count}</span>
          <span className="badge active">运行中任务 {activeTasks}</span>
          <span className="badge">因子库 {overview.factor_board_meta.n_cached}</span>
        </div>
      </div>

      <div className="grid-cards" style={{ marginBottom: 18 }}>
        {overview.cards.map((c) => (
          <div
            key={c.key}
            className="strat-card"
            onClick={() => onSelectStrategy(c.key)}
            role="button"
            tabIndex={0}
          >
            <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
              <span className={`badge ${c.kind}`}>{kindLabel(c.kind)}</span>
              <ArrowRight size={15} className="muted" />
            </div>
            <div style={{ fontWeight: 700, fontSize: 15.5 }}>{c.label}</div>
            <div style={{ display: "grid", gridTemplateColumns: "repeat(3, 1fr)", gap: 8 }}>
              <div>
                <div className="kpi-label">{c.kind === "event" ? "净超额" : "年化收益"}</div>
                <div className={`num ${signClass(c.metrics?.ann)}`} style={{ fontSize: 17, fontWeight: 700 }}>
                  {fmtPct(c.metrics?.ann)}
                </div>
              </div>
              <div>
                <div className="kpi-label">{c.kind === "event" ? "t 统计量" : "Sharpe"}</div>
                <div className="num" style={{ fontSize: 17, fontWeight: 700 }}>
                  {c.kind === "event" ? fmtNum(c.metrics?.t_stat) : fmtNum(c.metrics?.sharpe)}
                </div>
              </div>
              <div>
                <div className="kpi-label">最大回撤</div>
                <div className="num down" style={{ fontSize: 17, fontWeight: 700 }}>
                  {c.metrics?.max_dd != null ? fmtPct(Math.abs(c.metrics.max_dd)) : "—"}
                </div>
              </div>
            </div>
            <div className="muted" style={{ fontSize: 11.5 }}>
              {c.metrics?.note ||
                (c.metrics?.nhold_mean
                  ? `均持仓 ${c.metrics.nhold_mean.toFixed(1)} 只 · 年换手 ${fmtPct(c.metrics.turnover, 1)}`
                  : c.report_dir)}
            </div>
          </div>
        ))}
      </div>

      {strategies.nav.dates.length > 0 && (
        <div className="panel">
          <div className="panel-head">
            <h2 className="panel-title">yqcore 三档历史净值曲线对照</h2>
            <span className="muted" style={{ fontSize: 12 }}>
              点击卡片进入单策略详情与回撤分析
            </span>
          </div>
          <EChart option={navOption} height={360} dark={dark} />
        </div>
      )}

      {years.length > 0 && (
        <div className="panel">
          <div className="panel-head">
            <h2 className="panel-title">yqcore 三档分年度收益矩阵</h2>
            <span className="muted" style={{ fontSize: 12 }}>
              A 股习惯：红涨绿跌
            </span>
          </div>
          <div className="table-wrap">
            <table className="dt">
              <thead>
                <tr>
                  <th>策略档位</th>
                  {years.map((y) => (
                    <th key={y} className="right">
                      {y}
                    </th>
                  ))}
                  <th className="right">年化</th>
                  <th className="right">Sharpe</th>
                  <th className="right">最大回撤</th>
                </tr>
              </thead>
              <tbody>
                {Object.entries(strategies.tiers).map(([key, t]) => (
                  <tr key={key} className="clickable" onClick={() => onSelectStrategy(key)}>
                    <td style={{ fontWeight: 600 }}>{key}</td>
                    {years.map((y) => {
                      const val = t.yearly?.[y];
                      return (
                        <td key={y} className={`right num ${signClass(val)}`}>
                          {fmtSignedPct(val)}
                        </td>
                      );
                    })}
                    <td className={`right num ${signClass(t.ann)}`} style={{ fontWeight: 700 }}>
                      {fmtPct(t.ann)}
                    </td>
                    <td className="right num">{fmtNum(t.sharpe)}</td>
                    <td className="right num down">{fmtPct(Math.abs(t.max_dd || 0))}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      )}
    </div>
  );
}
