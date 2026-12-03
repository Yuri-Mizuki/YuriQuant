import { useMemo, useState } from "react";
import type * as echarts from "echarts";
import type { MonitoringData, OverviewData } from "../types";
import { EChart } from "../components/EChart";
import { fmtNum, fmtPct, fmtSignedPct, signClass } from "../utils/format";

interface Props {
  overview: OverviewData;
  monitoring: MonitoringData | null;
  dark: boolean;
}

type SubTab = "prod_ic" | "factor_health" | "schedule";

export function OpsPage({ overview, monitoring, dark }: Props) {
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
      legend: { top: 0, textStyle: { fontSize: 11 } },
      grid: { left: 48, right: 16, top: 36, bottom: 28 },
      xAxis: { type: "category", data: s.dates, axisLabel: { fontSize: 11 } },
      yAxis: { type: "value", axisLabel: { fontSize: 11 } },
      series: [
        { name: "Raw IC (20d)", type: "line", data: s.ic_raw_ma20, showSymbol: false, lineStyle: { width: 1.5, opacity: 0.65 } },
        { name: "Raw IC (60d)", type: "line", data: s.ic_raw_ma60, showSymbol: false, lineStyle: { width: 2.2 } },
        { name: "五风格中性化 IC (60d)", type: "line", data: s.ic_neu_ma60, showSymbol: false, lineStyle: { width: 2.2, type: "dashed" } },
      ],
    };
  }, [prod]);

  const styleChartOption = useMemo<echarts.EChartsOption>(() => {
    const s = prod?.series;
    if (!s || !s.dates.length) return {};
    return {
      tooltip: { trigger: "axis" },
      legend: { top: 0, textStyle: { fontSize: 11 } },
      grid: { left: 48, right: 16, top: 36, bottom: 28 },
      xAxis: { type: "category", data: s.dates, axisLabel: { fontSize: 11 } },
      yAxis: { type: "value", axisLabel: { fontSize: 11 } },
      series: [
        { name: "市值 z_size", type: "line", data: s.z_size || [], showSymbol: false, lineStyle: { width: 2 } },
        { name: "动量 z_mom", type: "line", data: s.z_mom || [], showSymbol: false, lineStyle: { width: 1.5 } },
        { name: "波动 z_vol", type: "line", data: s.z_vol || [], showSymbol: false, lineStyle: { width: 1.5 } },
        { name: "换手 z_turn", type: "line", data: s.z_turn || [], showSymbol: false, lineStyle: { width: 1.5 } },
      ],
    };
  }, [prod]);

  const driftBarOption = useMemo<echarts.EChartsOption>(() => {
    const yearly = prod?.mktcap_drift_yearly || {};
    const years = Object.keys(yearly).sort();
    if (!years.length) return {};
    return {
      tooltip: { trigger: "axis" },
      grid: { left: 48, right: 16, top: 18, bottom: 28 },
      xAxis: { type: "category", data: years, axisLabel: { fontSize: 11 } },
      yAxis: { type: "value", axisLabel: { fontSize: 11 } },
      series: [
        {
          name: "信号-市值 Spearman",
          type: "bar",
          data: years.map((y) => ({
            value: yearly[y],
            itemStyle: { color: yearly[y] < -0.15 ? "#ef4444" : yearly[y] < 0 ? "#f59e0b" : "#10b981" },
          })),
          barMaxWidth: 32,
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
      <div className="page-head">
        <div>
          <h1 className="page-title">监控与运维</h1>
          <p className="page-sub">
            实盘 IC/风格漂移监控 · 因子库 IC 衰减巡检 · 盘后调度清单（数据导出：{monitoring?.generated_at || "加载中..."}）
          </p>
        </div>
        <div className="controls">
          <button className={`btn ${subTab === "prod_ic" ? "active" : ""}`} onClick={() => setSubTab("prod_ic")}>
            实盘 IC / 风格监控
            {prod?.available && <span className={`badge ${prod.status}`}>{prod.status}</span>}
          </button>
          <button className={`btn ${subTab === "factor_health" ? "active" : ""}`} onClick={() => setSubTab("factor_health")}>
            因子库健康体检
            {fh?.available && (fh.n_critical || 0) > 0 && <span className="badge critical">{fh.n_critical}</span>}
          </button>
          <button className={`btn ${subTab === "schedule" ? "active" : ""}`} onClick={() => setSubTab("schedule")}>
            计划任务 ({overview.schedule.length})
          </button>
        </div>
      </div>

      {subTab === "prod_ic" && (
        <>
          {!prod || !prod.available ? (
            <div className="panel">
              <p className="muted">
                尚未生成生产实盘 IC 台账。运行 <code>python -m scripts.reporting.monitor_production_ic</code> 后导出数据即可展示。
              </p>
            </div>
          ) : (
            <>
              {prod.alerts.length > 0 && (
                <div className="alert-list">
                  {prod.alerts.map((a, idx) => (
                    <div key={idx} className={`alert-item ${a.level}`}>
                      <span className={`badge ${a.level}`}>{a.level.toUpperCase()}</span>
                      <span>
                        <strong>[{a.rule}]</strong> {a.message}
                      </span>
                    </div>
                  ))}
                </div>
              )}

              <div className="grid-kpi">
                <div className="kpi-box">
                  <div className="kpi-label">近 {prod.window} 日 Raw IC（全期 / NW-t）</div>
                  <div className={`kpi-val num ${signClass(prod.kpis?.ic_raw_recent)}`}>
                    {fmtNum(prod.kpis?.ic_raw_recent, 4)}
                  </div>
                  <div className="muted num" style={{ fontSize: 11.5, marginTop: 2 }}>
                    全期 {fmtNum(prod.kpis?.ic_raw_full, 4)} · NW-t {fmtNum(prod.kpis?.ic_raw_t_nw, 2)}
                  </div>
                </div>
                <div className="kpi-box">
                  <div className="kpi-label">近 {prod.window} 日五风格中性化 IC</div>
                  <div className={`kpi-val num ${signClass(prod.kpis?.ic_neutral_recent)}`}>
                    {fmtNum(prod.kpis?.ic_neutral_recent, 4)}
                  </div>
                  <div className="muted num" style={{ fontSize: 11.5, marginTop: 2 }}>
                    全期 {fmtNum(prod.kpis?.ic_neutral_full, 4)}
                  </div>
                </div>
                <div className="kpi-box">
                  <div className="kpi-label">近 {prod.window} 日信号-市值漂移</div>
                  <div className={`kpi-val num ${signClass(prod.kpis?.mktcap_drift_recent)}`}>
                    {fmtNum(prod.kpis?.mktcap_drift_recent, 3)}
                  </div>
                  <div className="muted num" style={{ fontSize: 11.5, marginTop: 2 }}>
                    全期 {fmtNum(prod.kpis?.mktcap_drift_full, 3)}（负值越深=越偏微盘）
                  </div>
                </div>
                <div className="kpi-box">
                  <div className="kpi-label">最新截面 / 近 {prod.window} 日日均超额</div>
                  <div className={`kpi-val num ${signClass(prod.kpis?.top_excess_recent)}`}>
                    {fmtSignedPct(prod.kpis?.top_excess_recent, 2)}
                  </div>
                  <div className="muted num" style={{ fontSize: 11.5, marginTop: 2 }}>
                    {prod.latest_date} ({prod.latest_source}) · 共 {prod.n_days_eval} 有效日
                  </div>
                </div>
              </div>

              <div className="grid-2" style={{ marginBottom: 16 }}>
                <div className="panel">
                  <div className="panel-head">
                    <h3>滚动生产 RankIC vs 五风格中性化 IC</h3>
                    <span className="muted" style={{ fontSize: 11.5 }}>近 360 交易日</span>
                  </div>
                  <EChart option={icChartOption} height={300} dark={dark} />
                </div>
                <div className="panel">
                  <div className="panel-head">
                    <h3>组合风格暴露（20 日滚动 z-score）</h3>
                    <span className="muted" style={{ fontSize: 11.5 }}>size / mom / vol / turn</span>
                  </div>
                  <EChart option={styleChartOption} height={300} dark={dark} />
                </div>
              </div>

              <div className="panel" style={{ marginBottom: 16 }}>
                <div className="panel-head">
                  <h3>信号-市值漂移逐年演进（Spearman）</h3>
                  <span className="muted" style={{ fontSize: 11.5 }}>红牌判据：关注逐年单调下移趋势</span>
                </div>
                <EChart option={driftBarOption} height={220} dark={dark} />
              </div>

              <div className="panel">
                <div className="panel-head">
                  <h3>最近 20 个截面明细</h3>
                  <span className="muted" style={{ fontSize: 11.5 }}>reports/monitoring/production_ic_daily.csv</span>
                </div>
                <div className="table-wrap">
                  <table className="dt">
                    <thead>
                      <tr>
                        <th>预测日</th>
                        <th>来源</th>
                        <th className="right">持仓数</th>
                        <th className="right">IC Raw</th>
                        <th className="right">中性化 IC</th>
                        <th className="right">市值漂移</th>
                        <th className="right">当日超额</th>
                        <th className="right">z_size</th>
                        <th className="right">z_vol</th>
                        <th className="right">z_turn</th>
                      </tr>
                    </thead>
                    <tbody>
                      {(prod.recent || []).map((r) => (
                        <tr key={r.date}>
                          <td className="num">{r.date}</td>
                          <td><span className={`badge ${r.source === "live" ? "active" : "planned"}`}>{r.source}</span></td>
                          <td className="num right">{r.n_hold ?? "—"}</td>
                          <td className={`num right ${signClass(r.ic_raw)}`}>{fmtNum(r.ic_raw, 4)}</td>
                          <td className={`num right ${signClass(r.ic_neutral)}`}>{fmtNum(r.ic_neutral, 4)}</td>
                          <td className={`num right ${signClass(r.mktcap_spearman)}`}>{fmtNum(r.mktcap_spearman, 3)}</td>
                          <td className={`num right ${signClass(r.top_excess)}`}>{fmtSignedPct(r.top_excess, 2)}</td>
                          <td className="num right">{fmtNum(r.z_size, 3)}</td>
                          <td className="num right">{fmtNum(r.z_vol, 3)}</td>
                          <td className="num right">{fmtNum(r.z_turn, 3)}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </div>
            </>
          )}
        </>
      )}

      {subTab === "factor_health" && (
        <>
          {!fh || !fh.available ? (
            <div className="panel">
              <p className="muted">
                尚未生成因子库健康巡检结果。运行 <code>python -m scripts.reporting.monitor_factor_health</code> 后导出即可展示。
              </p>
            </div>
          ) : (
            <>
              <div className="grid-kpi">
                <div className="kpi-box">
                  <div className="kpi-label">纳管因子总数（基准日 {fh.as_of}）</div>
                  <div className="kpi-val num">{fh.n_factors}</div>
                  <div className="muted num" style={{ fontSize: 11.5, marginTop: 2 }}>
                    数据集 {fh.dataset} · 跳过 {fh.n_skipped_no_ic}
                  </div>
                </div>
                <div className="kpi-box">
                  <div className="kpi-label">严重告警（IC 方向翻转）</div>
                  <div className="kpi-val num up">{fh.n_critical}</div>
                </div>
                <div className="kpi-box">
                  <div className="kpi-label">预警（IC 保留率不足）</div>
                  <div className="kpi-val num" style={{ color: "var(--warn)" }}>{fh.n_warning}</div>
                </div>
                <div className="kpi-box">
                  <div className="kpi-label">正常健康</div>
                  <div className="kpi-val num down">{fh.n_normal}</div>
                </div>
              </div>

              <div className="panel" style={{ marginBottom: 16 }}>
                <div className="panel-head">
                  <h3>按因子来源族分布</h3>
                  <span className="muted" style={{ fontSize: 11.5 }}>全期 vs 近 {fh.window}d / {fh.window_long}d 中位 |IC|</span>
                </div>
                <div className="table-wrap">
                  <table className="dt">
                    <thead>
                      <tr>
                        <th>来源族</th>
                        <th className="right">总数</th>
                        <th className="right">Critical</th>
                        <th className="right">Warning</th>
                        <th className="right">Normal</th>
                        <th className="right">全期中位 |IC|</th>
                        <th className="right">60d 中位 |IC|</th>
                        <th className="right">252d 中位 |IC|</th>
                      </tr>
                    </thead>
                    <tbody>
                      {(fh.by_source || []).map((g) => (
                        <tr key={g.source_group}>
                          <td style={{ fontWeight: 600 }}>{g.source_group}</td>
                          <td className="num right">{g.n_total}</td>
                          <td className="num right up">{g.n_critical}</td>
                          <td className="num right" style={{ color: "var(--warn)" }}>{g.n_warning}</td>
                          <td className="num right down">{g.n_normal}</td>
                          <td className="num right">{fmtNum(g.median_abs_ic_full, 4)}</td>
                          <td className="num right">{fmtNum(g.median_abs_ic_60d, 4)}</td>
                          <td className="num right">{fmtNum(g.median_abs_ic_252d, 4)}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </div>

              <div className="panel">
                <div className="panel-head">
                  <h3>重点告警因子（按严重度 + |全期 IC| 排序）</h3>
                  <div className="controls">
                    {(["all", "critical", "warning"] as const).map((lvl) => (
                      <button
                        key={lvl}
                        className={`btn ${alertFilter === lvl ? "active" : ""}`}
                        onClick={() => setAlertFilter(lvl)}
                      >
                        {lvl === "all" ? `全部 (${(fh.top_alerts || []).length})` : lvl}
                      </button>
                    ))}
                  </div>
                </div>
                <div className="table-wrap">
                  <table className="dt">
                    <thead>
                      <tr>
                        <th>因子名</th>
                        <th>来源族</th>
                        <th>级别</th>
                        <th className="right">全期 IC</th>
                        <th className="right">60d IC</th>
                        <th className="right">252d IC</th>
                        <th className="right">保留率</th>
                        <th>诊断结论</th>
                      </tr>
                    </thead>
                    <tbody>
                      {filteredAlerts.map((a) => (
                        <tr key={a.name}>
                          <td className="num" style={{ fontWeight: 600 }}>{a.name}</td>
                          <td className="muted">{a.source_group}</td>
                          <td><span className={`badge ${a.status}`}>{a.status}</span></td>
                          <td className={`num right ${signClass(a.ic_full)}`}>{fmtNum(a.ic_full, 4)}</td>
                          <td className={`num right ${signClass(a.ic_60d)}`}>{fmtNum(a.ic_60d, 4)}</td>
                          <td className={`num right ${signClass(a.ic_252d)}`}>{fmtNum(a.ic_252d, 4)}</td>
                          <td className="num right">{fmtPct(a.ic_retention, 0)}</td>
                          <td style={{ whiteSpace: "normal", minWidth: 280 }}>{a.message}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </div>
            </>
          )}
        </>
      )}

      {subTab === "schedule" && (
        <div className="panel">
          <div className="panel-head">
            <h3>定时任务登记表（config/schedule.yaml）</h3>
            <div className="controls">
              {["all", "active", "planned", "retired"].map((s) => (
                <button
                  key={s}
                  className={`btn ${statusFilter === s ? "active" : ""}`}
                  onClick={() => setStatusFilter(s)}
                >
                  {s === "all" ? "全部" : s}
                </button>
              ))}
            </div>
          </div>
          <div className="table-wrap">
            <table className="dt">
              <thead>
                <tr>
                  <th>任务键</th>
                  <th>状态</th>
                  <th>触发系统</th>
                  <th>周期 / 时间</th>
                  <th>说明</th>
                </tr>
              </thead>
              <tbody>
                {tasks.map((t) => (
                  <tr key={t.key}>
                    <td className="num" style={{ fontWeight: 600 }}>{t.key}</td>
                    <td><span className={`badge ${t.status}`}>{t.status}</span></td>
                    <td className="muted">{t.system}</td>
                    <td className="num">{t.schedule || "—"} {t.time || ""}</td>
                    <td style={{ whiteSpace: "normal", minWidth: 260 }}>{t.description}</td>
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
