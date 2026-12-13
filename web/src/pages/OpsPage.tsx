import { useMemo, useState } from "react";
import type * as echarts from "echarts";
import type { MonitoringData, OverviewData } from "../types";
import { EChart } from "../components/EChart";
import { MetricStrip, PageHead, Panel, Seg } from "../components/ui";
import type { MetricItem } from "../utils/metrics";
import { fmtNum, fmtPct, fmtSignedPct, signClass } from "../utils/format";
import { ACCENT, MUTED, UP, WARN } from "../utils/colors";

interface Props {
  overview: OverviewData;
  monitoring: MonitoringData | null;
  dark: boolean;
  onOpenFactor?: (name: string) => void;
}

type SubTab = "prod_ic" | "factor_health";

const LEVEL_LABEL: Record<string, string> = {
  critical: "严重",
  warning: "预警",
  normal: "正常",
};

const RULE_LABEL: Record<string, string> = {
  ic_decay: "IC 衰减",
  ic_flip: "IC 反向",
  coverage: "覆盖不足",
  volatility: "波动异常",
  no_data: "无数据",
};

/** 单档 horizon 的 IC 图：20 日 / 60 日滚动均值 + 全期均值参考 + 零线。三档各自独立 y 轴。 */
function horizonOption(
  dates: string[],
  ma20: (number | null)[] | undefined,
  ma60: (number | null)[] | undefined,
  full: number | null | undefined,
  color: string,
): echarts.EChartsOption {
  if (!dates.length || !ma60 || !ma60.length) return {};
  const refs: { yAxis: number }[] = [{ yAxis: 0 }];
  if (typeof full === "number" && Number.isFinite(full)) refs.push({ yAxis: full });
  return {
    tooltip: { trigger: "axis" },
    legend: { top: 0, right: 0, itemWidth: 10, itemHeight: 2, textStyle: { fontSize: 10 } },
    grid: { left: 44, right: 10, top: 26, bottom: 18 },
    xAxis: { type: "category", data: dates, boundaryGap: false },
    yAxis: {
      type: "value",
      scale: true,
      splitNumber: 4,
      axisLabel: { fontSize: 10 },
      splitLine: { lineStyle: { opacity: 0.35 } },
    },
    series: [
      {
        name: "20 日",
        type: "line",
        data: ma20 || [],
        showSymbol: false,
        lineStyle: { width: 1, color, opacity: 0.55 },
        itemStyle: { color },
      },
      {
        name: "60 日",
        type: "line",
        data: ma60,
        showSymbol: false,
        lineStyle: { width: 2, color },
        itemStyle: { color },
        markLine: {
          silent: true,
          symbol: "none",
          label: { show: false },
          lineStyle: { color: MUTED, type: "dashed", width: 1, opacity: 0.7 },
          data: refs,
        },
      },
    ],
  };
}

export function OpsPage({ monitoring, dark, onOpenFactor }: Props) {
  const [subTab, setSubTab] = useState<SubTab>("prod_ic");
  const [alertFilter, setAlertFilter] = useState<"all" | "critical" | "warning">("all");

  const prod = monitoring?.production_ic;
  const fh = monitoring?.factor_health;
  const k = prod?.kpis;
  const s = prod?.series;

  const dates = s?.dates || [];
  const h1Ma20 = s?.ic_h1_ma20 ?? s?.ic_raw_ma20;
  const h1Ma60 = s?.ic_h1_ma60 ?? s?.ic_raw_ma60;
  const h10Ma20 = s?.ic_h10_ma20;
  const h10Ma60 = s?.ic_h10_ma60;
  const h20Ma20 = s?.ic_h20_ma20;
  const h20Ma60 = s?.ic_h20_ma60;

  const icH1 = useMemo(
    () => horizonOption(dates, h1Ma20, h1Ma60, k?.ic_raw_full, ACCENT),
    [dates, h1Ma20, h1Ma60, k],
  );
  const icH10 = useMemo(
    () => horizonOption(dates, h10Ma20, h10Ma60, k?.ic_raw_h10_full, UP),
    [dates, h10Ma20, h10Ma60, k],
  );
  const icH20 = useMemo(
    () => horizonOption(dates, h20Ma20, h20Ma60, k?.ic_raw_h20_full, WARN),
    [dates, h20Ma20, h20Ma60, k],
  );

  const styleChartOption = useMemo<echarts.EChartsOption>(() => {
    if (!s || !s.dates.length) return {};
    return {
      tooltip: { trigger: "axis" },
      legend: { top: 0, right: 0, itemWidth: 12, itemHeight: 2 },
      grid: { left: 44, right: 14, top: 30, bottom: 26 },
      xAxis: { type: "category", data: s.dates, boundaryGap: false },
      yAxis: { type: "value", splitLine: { lineStyle: { opacity: 0.35 } } },
      series: [
        { name: "市值", type: "line", data: s.z_size || [], showSymbol: false, lineStyle: { width: 2 } },
        { name: "动量", type: "line", data: s.z_mom || [], showSymbol: false, lineStyle: { width: 1.5 } },
        { name: "波动", type: "line", data: s.z_vol || [], showSymbol: false, lineStyle: { width: 1.5 } },
        { name: "换手", type: "line", data: s.z_turn || [], showSymbol: false, lineStyle: { width: 1.5 } },
        {
          type: "line",
          silent: true,
          tooltip: { show: false },
          data: [],
          markLine: {
            silent: true,
            symbol: "none",
            label: { show: false },
            lineStyle: { color: MUTED, type: "dashed", width: 1, opacity: 0.6 },
            data: [{ yAxis: 2 }, { yAxis: -2 }],
          },
        },
      ],
    };
  }, [s]);

  const driftNote = useMemo(() => {
    const yearly = prod?.mktcap_drift_yearly || {};
    const years = Object.keys(yearly).sort();
    const neg = years.filter((y) => (yearly[y] ?? 0) < 0);
    if (neg.length < 3) return "";
    return ` · ${neg[0]} 起持续为负（结构性小盘暴露，非单日异常）`;
  }, [prod]);

  const filteredAlerts = useMemo(() => {
    const list = fh?.top_alerts || [];
    if (alertFilter === "all") return list;
    return list.filter((a) => a.status === alertFilter);
  }, [fh, alertFilter]);

  const ruleCounts = useMemo(() => {
    const m: Record<string, number> = {};
    for (const a of fh?.top_alerts || []) {
      for (const r of a.rules || []) m[r] = (m[r] ?? 0) + 1;
    }
    return Object.entries(m).sort((a, b) => b[1] - a[1]);
  }, [fh]);

  const coverage = useMemo(() => {
    const total = fh?.n_factors ?? 0;
    const skipped = fh?.n_skipped_no_ic ?? 0;
    if (!total) return null;
    return { pct: (total - skipped) / total, skipped, total };
  }, [fh]);

  const retention = useMemo(() => {
    const full = k?.ic_raw_full;
    const rec = k?.ic_raw_recent;
    if (typeof full !== "number" || typeof rec !== "number" || Math.abs(full) < 1e-9) return null;
    return rec / full;
  }, [k]);

  const nAlerts = prod?.alerts?.length ?? 0;
  const statusLine = prod?.latest_date
    ? `数据截至 ${prod.latest_date} · 实盘 ${prod.n_days_live ?? 0} 个交易日 · ${
        nAlerts > 0 ? `${nAlerts} 条告警` : "无告警"
      }`
    : "暂无监控数据";

  return (
    <div>
      <PageHead title="监控">
        <Seg<SubTab>
          items={[
            { key: "prod_ic", label: "实盘 IC" },
            { key: "factor_health", label: "因子健康" },
          ]}
          value={subTab}
          onChange={setSubTab}
        />
      </PageHead>

      <div className="meta" style={{ marginBottom: 12 }}>{statusLine}</div>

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
                  label: `原始 IC · h=10 · 近${prod.window}日`,
                  value: fmtNum(k?.ic_raw_h10_recent, 4),
                  tone: signClass(k?.ic_raw_h10_recent) as MetricItem["tone"],
                  sub: `h=1 ${fmtNum(k?.ic_raw_recent, 4)} · h=20 ${fmtNum(k?.ic_raw_h20_recent, 4)}`,
                },
                {
                  label: "中性化 IC · h=10",
                  value: fmtNum(k?.ic_neutral_h10_recent, 4),
                  tone: signClass(k?.ic_neutral_h10_recent) as MetricItem["tone"],
                  sub: `h=1 ${fmtNum(k?.ic_neutral_recent, 4)} · 全期 ${fmtNum(k?.ic_neutral_h10_full, 4)}`,
                },
                {
                  label: `IC 保留率 · h=1 · 近${prod.window}日`,
                  value: retention == null ? "—" : fmtPct(retention, 0),
                  tone: retention != null && retention < 0.5 ? "warn" : "",
                  sub: `全期 ${fmtNum(k?.ic_raw_full, 4)} · 预警线 50%`,
                },
                {
                  label: "日均超额 · h=1",
                  value: fmtSignedPct(k?.top_excess_recent, 2),
                  tone: signClass(k?.top_excess_recent) as MetricItem["tone"],
                  sub: "毛口径 · 不含成本",
                },
              ]}
            />

            <div className="grid-3">
              <Panel title="h=1 日频（衰减探针）" extra={<span className="meta">截至 {s?.ic_h1_last_date ?? prod.latest_date}</span>}>
                <EChart option={icH1} height={300} dark={dark} />
              </Panel>
              <Panel title="h=10 双周（10 交易日）" extra={<span className="meta">截至 {s?.ic_h10_last_date ?? "—"}</span>}>
                <EChart option={icH10} height={300} dark={dark} />
              </Panel>
              <Panel title="h=20 月频（focus M）" extra={<span className="meta">截至 {s?.ic_h20_last_date ?? "—"}</span>}>
                <EChart option={icH20} height={300} dark={dark} />
              </Panel>
            </div>
            <div className="meta" style={{ marginTop: -6, marginBottom: 12 }}>
              h=10 / h=20 需要未来 10 / 20 个交易日收益，曲线右端天然滞后于最新信号日。
            </div>

            <Panel title="组合风格暴露">
              <EChart option={styleChartOption} height={250} dark={dark} />
              <div className="meta" style={{ marginTop: 6 }}>
                市值漂移 近{prod.window}日 {fmtNum(k?.mktcap_drift_recent, 3)} · 全期{" "}
                {fmtNum(k?.mktcap_drift_full, 3)}
                {driftNote}
              </div>
            </Panel>

            <Panel title="近期截面">
              <div className="table-wrap">
                <table className="dt">
                  <thead>
                    <tr>
                      <th>日期</th>
                      <th className="right">持仓</th>
                      <th className="right">IC h=1</th>
                      <th className="right">IC h=10</th>
                      <th className="right">IC h=20</th>
                      <th className="right">超额</th>
                    </tr>
                  </thead>
                  <tbody>
                    {(prod.recent || []).map((r) => (
                      <tr key={r.date}>
                        <td className="num">{r.date}</td>
                        <td className="num right">{r.n_hold ?? "—"}</td>
                        <td className={`num right ${signClass(r.ic_raw)}`}>{fmtNum(r.ic_raw, 4)}</td>
                        <td className={`num right ${signClass(r.ic_raw_h10)}`}>{fmtNum(r.ic_raw_h10, 4)}</td>
                        <td className={`num right ${signClass(r.ic_raw_h20)}`}>{fmtNum(r.ic_raw_h20, 4)}</td>
                        <td className={`num right ${signClass(r.top_excess)}`}>{fmtSignedPct(r.top_excess, 2)}</td>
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
              cols={5}
              items={[
                { label: "因子总数", value: String(fh.n_factors ?? "—"), sub: fh.as_of },
                { label: "严重告警", value: String(fh.n_critical ?? 0), tone: "up" },
                { label: "预警", value: String(fh.n_warning ?? 0), tone: "warn" },
                { label: "正常", value: String(fh.n_normal ?? 0), tone: "down" },
                {
                  label: "未算出 IC",
                  value: String(fh.n_skipped_no_ic ?? 0),
                  tone: (fh.n_skipped_no_ic ?? 0) > 0 ? "warn" : "",
                  sub: coverage ? `覆盖率 ${fmtPct(coverage.pct, 0)}` : undefined,
                },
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
              {ruleCounts.length > 0 && (
                <div className="meta" style={{ marginBottom: 8 }}>
                  按规则：{ruleCounts.map(([r, n]) => `${RULE_LABEL[r] || r} ${n}`).join(" · ")}
                </div>
              )}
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
                      <th className="right">t(NW)</th>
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
                        <td className="num right">{fmtNum(a.t_nw_60d, 2)}</td>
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
    </div>
  );
}
