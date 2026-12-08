import { useMemo, useState } from "react";
import type * as echarts from "echarts";
import type { MonitoringData, OverviewData } from "../types";
import { EChart } from "../components/EChart";
import { MetricStrip, PageHead, Panel, Seg } from "../components/ui";
import type { MetricItem } from "../utils/metrics";
import { fmtNum, fmtPct, fmtSignedPct, signClass } from "../utils/format";
import { ACCENT, DOWN, UP, WARN } from "../utils/colors";

interface Props {
  overview: OverviewData;
  monitoring: MonitoringData | null;
  dark: boolean;
  onOpenFactor?: (name: string) => void;
}

type SubTab = "prod_ic" | "factor_health" | "schedule";

const LEVEL_LABEL: Record<string, string> = {
  critical: "严重",
  warning: "预警",
  normal: "正常",
};

const TASK_STATUS_LABEL: Record<string, string> = {
  active: "运行中",
  planned: "计划中",
  retired: "已停用",
};

export function OpsPage({ overview, monitoring, dark, onOpenFactor }: Props) {
  const [subTab, setSubTab] = useState<SubTab>("prod_ic");
  const [statusFilter, setStatusFilter] = useState("all");
  const [alertFilter, setAlertFilter] = useState<"all" | "critical" | "warning">("all");

  const prod = monitoring?.production_ic;
  const fh = monitoring?.factor_health;
  const tasks = overview.schedule.filter((t) => statusFilter === "all" || t.status === statusFilter);

  const icChartOption = useMemo<echarts.EChartsOption>(() => {
    const s = prod?.series;
    if (!s || !s.dates.length) return {};
    return {
      tooltip: { trigger: "axis" },
      legend: { top: 0, right: 0, itemWidth: 12, itemHeight: 2 },
      grid: { left: 44, right: 14, top: 30, bottom: 26 },
      xAxis: { type: "category", data: s.dates, boundaryGap: false },
      yAxis: { type: "value" },
      series: [
        { name: "Raw 20d", type: "line", data: s.ic_raw_ma20, showSymbol: false, lineStyle: { width: 1.2, opacity: 0.55, color: ACCENT }, itemStyle: { color: ACCENT } },
        { name: "Raw 60d", type: "line", data: s.ic_raw_ma60, showSymbol: false, lineStyle: { width: 2, color: UP }, itemStyle: { color: UP } },
        { name: "中性化 60d", type: "line", data: s.ic_neu_ma60, showSymbol: false, lineStyle: { width: 1.8, type: "dashed", color: DOWN }, itemStyle: { color: DOWN } },
      ],
    };
  }, [prod]);

  const styleChartOption = useMemo<echarts.EChartsOption>(() => {
    const s = prod?.series;
    if (!s || !s.dates.length) return {};
    return {
      tooltip: { trigger: "axis" },
      legend: { top: 0, right: 0, itemWidth: 12, itemHeight: 2 },
      grid: { left: 44, right: 14, top: 30, bottom: 26 },
      xAxis: { type: "category", data: s.dates, boundaryGap: false },
      yAxis: { type: "value" },
      series: [
        { name: "市值", type: "line", data: s.z_size || [], showSymbol: false, lineStyle: { width: 2 } },
        { name: "动量", type: "line", data: s.z_mom || [], showSymbol: false, lineStyle: { width: 1.5 } },
        { name: "波动", type: "line", data: s.z_vol || [], showSymbol: false, lineStyle: { width: 1.5 } },
        { name: "换手", type: "line", data: s.z_turn || [], showSymbol: false, lineStyle: { width: 1.5 } },
      ],
    };
  }, [prod]);

  const driftBarOption = useMemo<echarts.EChartsOption>(() => {
    const yearly = prod?.mktcap_drift_yearly || {};
    const years = Object.keys(yearly).sort();
    if (!years.length) return {};
    return {
      tooltip: { trigger: "axis" },
      grid: { left: 44, right: 14, top: 14, bottom: 26 },
      xAxis: { type: "category", data: years },
      yAxis: { type: "value" },
      series: [
        {
          name: "市值 Spearman",
          type: "bar",
          barMaxWidth: 32,
          data: years.map((y) => ({
            value: yearly[y],
            itemStyle: {
              color: yearly[y] < -0.15 ? UP : yearly[y] < 0 ? WARN : DOWN,
              borderRadius: [4, 4, 0, 0],
            },
          })),
        },
      ],
    };
  }, [prod]);

  const filteredAlerts = useMemo(() => {
    const list = fh?.top_alerts || [];
    if (alertFilter === "all") return list;
    return list.filter((a) => a.status === alertFilter);
  }, [fh, alertFilter]);

  return (
    <div>
      <PageHead title="运维监控">
        <Seg<SubTab>
          items={[
            { key: "prod_ic", label: "实盘 IC" },
            { key: "factor_health", label: "因子健康" },
            { key: "schedule", label: "定时任务" },
          ]}
          value={subTab}
          onChange={setSubTab}
        />
      </PageHead>

      {subTab === "prod_ic" && (
        !prod || !prod.available ? (
          <div className="empty">暂无实盘 IC 数据</div>
        ) : (
          <>
            {prod.alerts.length > 0 && (
              <div className="alert-list">
                {prod.alerts.map((a, idx) => (
                  <div key={idx} className={`alert-item ${a.level}`}>
                    <span className={`badge ${a.level}`}>{LEVEL_LABEL[a.level] || a.level}</span>
                    <span>{a.message}</span>
                  </div>
                ))}
              </div>
            )}

            <MetricStrip
              cols={4}
              items={[
                {
                  label: `原始 IC (${prod.window}日)`,
                  value: fmtNum(prod.kpis?.ic_raw_recent, 4),
                  tone: signClass(prod.kpis?.ic_raw_recent) as MetricItem["tone"],
                  sub: `全期 ${fmtNum(prod.kpis?.ic_raw_full, 4)} · t ${fmtNum(prod.kpis?.ic_raw_t_nw, 2)}`,
                },
                {
                  label: `中性化 IC (${prod.window}日)`,
                  value: fmtNum(prod.kpis?.ic_neutral_recent, 4),
                  tone: signClass(prod.kpis?.ic_neutral_recent) as MetricItem["tone"],
                  sub: `全期 ${fmtNum(prod.kpis?.ic_neutral_full, 4)}`,
                },
                {
                  label: `市值漂移 (${prod.window}日)`,
                  value: fmtNum(prod.kpis?.mktcap_drift_recent, 3),
                  tone: signClass(prod.kpis?.mktcap_drift_recent) as MetricItem["tone"],
                  sub: `全期 ${fmtNum(prod.kpis?.mktcap_drift_full, 3)}`,
                },
                {
                  label: `日均超额 (${prod.window}日)`,
                  value: fmtSignedPct(prod.kpis?.top_excess_recent, 2),
                  tone: signClass(prod.kpis?.top_excess_recent) as MetricItem["tone"],
                  sub: prod.latest_date,
                },
              ]}
            />

            <div className="grid-2">
              <Panel title="滚动 RankIC">
                <EChart option={icChartOption} height={280} dark={dark} />
              </Panel>
              <Panel title="组合风格暴露">
                <EChart option={styleChartOption} height={280} dark={dark} />
              </Panel>
            </div>

            <Panel title="市值漂移">
              <EChart option={driftBarOption} height={210} dark={dark} />
            </Panel>

            <Panel title="近期截面">
              <div className="table-wrap">
                <table className="dt">
                  <thead>
                    <tr>
                      <th>日期</th>
                      <th>来源</th>
                      <th className="right">持仓</th>
                      <th className="right">原始 IC</th>
                      <th className="right">中性化 IC</th>
                      <th className="right">市值漂移</th>
                      <th className="right">超额</th>
                      <th className="right">市值 z</th>
                      <th className="right">波动 z</th>
                      <th className="right">换手 z</th>
                    </tr>
                  </thead>
                  <tbody>
                    {(prod.recent || []).map((r) => (
                      <tr key={r.date}>
                        <td className="num">{r.date}</td>
                        <td><span className={`badge ${r.source === "live" ? "active" : "planned"}`}>{r.source === "live" ? "实盘" : "回填"}</span></td>
                        <td className="num right">{r.n_hold ?? "—"}</td>
                        <td className={`num right ${signClass(r.ic_raw)}`}>{fmtNum(r.ic_raw, 4)}</td>
                        <td className={`num right ${signClass(r.ic_neutral)}`}>{fmtNum(r.ic_neutral, 4)}</td>
                        <td className={`num right ${signClass(r.mktcap_spearman)}`}>{fmtNum(r.mktcap_spearman, 3)}</td>
                        <td className={`num right ${signClass(r.top_excess)}`}>{fmtSignedPct(r.top_excess, 2)}</td>
                        <td className="num right">{fmtNum(r.z_size, 2)}</td>
                        <td className="num right">{fmtNum(r.z_vol, 2)}</td>
                        <td className="num right">{fmtNum(r.z_turn, 2)}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </Panel>
          </>
        )
      )}

      {subTab === "factor_health" && (
        !fh || !fh.available ? (
          <div className="empty">暂无因子体检数据</div>
        ) : (
          <>
            <MetricStrip
              cols={4}
              items={[
                { label: "因子总数", value: String(fh.n_factors ?? "—"), sub: fh.as_of },
                { label: "严重告警", value: String(fh.n_critical ?? 0), tone: "up" },
                { label: "预警", value: String(fh.n_warning ?? 0), tone: "warn" },
                { label: "正常", value: String(fh.n_normal ?? 0), tone: "down" },
              ]}
            />

            <Panel title="来源分布">
              <div className="table-wrap">
                <table className="dt">
                  <thead>
                    <tr>
                      <th>来源族</th>
                      <th className="right">总数</th>
                      <th className="right">严重</th>
                      <th className="right">预警</th>
                      <th className="right">正常</th>
                      <th className="right">全期 |IC|</th>
                      <th className="right">60日 |IC|</th>
                      <th className="right">252日 |IC|</th>
                    </tr>
                  </thead>
                  <tbody>
                    {(fh.by_source || []).map((g) => (
                      <tr key={g.source_group}>
                        <td style={{ fontWeight: 600 }}>{g.source_group}</td>
                        <td className="num right">{g.n_total}</td>
                        <td className="num right up">{g.n_critical}</td>
                        <td className="num right warn">{g.n_warning}</td>
                        <td className="num right down">{g.n_normal}</td>
                        <td className="num right">{fmtNum(g.median_abs_ic_full, 4)}</td>
                        <td className="num right">{fmtNum(g.median_abs_ic_60d, 4)}</td>
                        <td className="num right">{fmtNum(g.median_abs_ic_252d, 4)}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </Panel>

            <Panel
              title="告警明细"
              extra={
                <div className="controls">
                  {onOpenFactor && <span className="meta">点击行查看因子详情</span>}
                  <Seg<"all" | "critical" | "warning">
                    items={[
                      { key: "all", label: "全部" },
                      { key: "critical", label: "严重" },
                      { key: "warning", label: "预警" },
                    ]}
                    value={alertFilter}
                    onChange={setAlertFilter}
                  />
                </div>
              }
            >
              <div className="table-wrap">
                <table className="dt">
                  <thead>
                    <tr>
                      <th>因子</th>
                      <th>来源</th>
                      <th>级别</th>
                      <th className="right">全期 IC</th>
                      <th className="right">60日 IC</th>
                      <th className="right">252日 IC</th>
                      <th className="right">保留率</th>
                      <th>诊断</th>
                    </tr>
                  </thead>
                  <tbody>
                    {filteredAlerts.map((a) => (
                      <tr
                        key={a.name}
                        className={onOpenFactor ? "clickable" : undefined}
                        onClick={() => onOpenFactor?.(a.name)}
                      >
                        <td className="num" style={{ fontWeight: 600 }}>{a.name}</td>
                        <td className="muted">{a.source_group}</td>
                        <td><span className={`badge ${a.status}`}>{LEVEL_LABEL[a.status] || a.status}</span></td>
                        <td className={`num right ${signClass(a.ic_full)}`}>{fmtNum(a.ic_full, 4)}</td>
                        <td className={`num right ${signClass(a.ic_60d)}`}>{fmtNum(a.ic_60d, 4)}</td>
                        <td className={`num right ${signClass(a.ic_252d)}`}>{fmtNum(a.ic_252d, 4)}</td>
                        <td className="num right">{fmtPct(a.ic_retention, 0)}</td>
                        <td style={{ whiteSpace: "normal", minWidth: 260 }}>{a.message}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </Panel>
          </>
        )
      )}

      {subTab === "schedule" && (
        <Panel
          title="计划任务"
          extra={
            <Seg
              items={[
                { key: "all", label: "全部" },
                { key: "active", label: "运行中" },
                { key: "planned", label: "计划中" },
                { key: "retired", label: "已停用" },
              ]}
              value={statusFilter}
              onChange={setStatusFilter}
            />
          }
        >
          <div className="table-wrap">
            <table className="dt">
              <thead>
                <tr>
                  <th>任务</th>
                  <th>状态</th>
                  <th>系统</th>
                  <th>周期</th>
                  <th>说明</th>
                </tr>
              </thead>
              <tbody>
                {tasks.map((t) => (
                  <tr key={t.key}>
                    <td className="num" style={{ fontWeight: 600 }}>{t.key}</td>
                    <td><span className={`badge ${t.status}`}>{TASK_STATUS_LABEL[t.status] || t.status}</span></td>
                    <td className="muted">{t.system}</td>
                    <td className="num">{t.schedule || "—"} {t.time || ""}</td>
                    <td style={{ whiteSpace: "normal", minWidth: 240 }}>{t.description}</td>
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
