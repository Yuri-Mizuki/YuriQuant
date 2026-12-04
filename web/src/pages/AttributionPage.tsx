import { useMemo, useState } from "react";
import type { EChartsOption } from "echarts";
import { EChart } from "../components/EChart";
import type { AttributionData } from "../types";
import { fmtNum, fmtSignedPct, signClass } from "../utils/format";
import { UP, DOWN, ACCENT, MUTED } from "../utils/colors";
import { Kpi, Panel, PageHead, Seg } from "../components/ui";

interface Props {
  data: AttributionData | null;
  dark: boolean;
}

const TIERS = ["yqcore-focus-k8", "yqcore-focus-k15", "yqcore-breadth"];
const TIER_LABEL: Record<string, string> = {
  "yqcore-focus-k8": "K8",
  "yqcore-focus-k15": "K15",
  "yqcore-breadth": "Breadth",
};

export const STYLE_LABEL: Record<string, string> = {
  lncap: "规模",
  beta: "Beta",
  resid_vol: "残差波动",
  momentum: "动量",
  nl_size: "非线性规模",
  liquidity: "流动性",
  ep_ttm: "盈利收益率",
  btop: "账面市值比",
  growth: "成长",
  mlev: "市场杠杆",
  dtoa: "资产负债率",
  blev: "账面杠杆",
  dtop: "股息率",
};

const MODEL_LABEL: Record<string, string> = {
  市场: "市场",
  核心5风格: "+5 风格",
  全13风格: "+13 风格",
};

const pct = (v: number | null | undefined) => (v == null ? null : Number((v * 100).toFixed(2)));

export function AttributionPage({ data, dark }: Props) {
  const [tier, setTier] = useState(TIERS[0]);

  const style = data?.style[tier];
  const exposure = data?.exposure[tier];
  const excess = data?.excess.tiers?.[tier];
  const abEqw = excess?.alpha_beta.find((r) => r.bench === "全A等权");
  const bs = excess?.brinson_summary;

  const alphaOption = useMemo<EChartsOption>(() => {
    const rows = style?.models || [];
    return {
      tooltip: { trigger: "axis", valueFormatter: (v) => `${v}%` },
      grid: { left: 44, right: 12, top: 16, bottom: 28 },
      xAxis: { type: "category", data: rows.map((r) => MODEL_LABEL[r.model] || r.model) },
      yAxis: { type: "value", axisLabel: { formatter: "{value}%" } },
      series: [
        {
          type: "bar",
          barMaxWidth: 36,
          data: rows.map((r) => ({
            value: pct(r.alpha_ann),
            itemStyle: {
              color: (r.t_alpha ?? 0) > 2 ? UP : (r.alpha_ann ?? 0) >= 0 ? "rgba(229,72,77,0.35)" : DOWN,
              borderRadius: [4, 4, 0, 0],
            },
          })),
          label: {
            show: true,
            position: "top",
            fontSize: 11,
            formatter: (p) => `t ${fmtNum(rows[p.dataIndex]?.t_alpha, 1)}`,
          },
        },
      ],
    };
  }, [style]);

  const exposureOption = useMemo<EChartsOption>(() => {
    const items = [...(exposure?.items || [])].sort((a, b) => (a.z ?? 0) - (b.z ?? 0));
    return {
      tooltip: { trigger: "axis", axisPointer: { type: "shadow" } },
      grid: { left: 84, right: 20, top: 8, bottom: 24 },
      xAxis: { type: "value" },
      yAxis: { type: "category", data: items.map((i) => STYLE_LABEL[i.var] || i.var) },
      series: [
        {
          type: "bar",
          name: "z",
          barMaxWidth: 14,
          data: items.map((i) => ({
            value: i.z == null ? null : Number(i.z.toFixed(2)),
            itemStyle: { color: (i.z ?? 0) >= 0 ? UP : DOWN, borderRadius: 3 },
          })),
        },
      ],
    };
  }, [exposure]);

  const carryOption = useMemo<EChartsOption>(() => {
    const rows = style?.core_betas || [];
    return {
      tooltip: { trigger: "axis", valueFormatter: (v) => `${v}%` },
      grid: { left: 44, right: 12, top: 16, bottom: 28 },
      xAxis: { type: "category", data: rows.map((r) => STYLE_LABEL[r.factor] || r.factor) },
      yAxis: { type: "value", axisLabel: { formatter: "{value}%" } },
      series: [
        {
          type: "bar",
          barMaxWidth: 32,
          data: rows.map((r) => ({
            value: pct(r.carry_ann),
            itemStyle: { color: (r.carry_ann ?? 0) >= 0 ? UP : DOWN, borderRadius: [4, 4, 0, 0] },
          })),
        },
      ],
    };
  }, [style]);

  const excessOption = useMemo<EChartsOption>(() => {
    const c = excess?.excess_curve;
    return {
      tooltip: { trigger: "axis" },
      grid: { left: 48, right: 16, top: 16, bottom: 28 },
      xAxis: { type: "category", data: c?.dates || [], boundaryGap: false },
      yAxis: { type: "value", scale: true },
      series: [
        {
          name: "相对全A等权",
          type: "line",
          data: c?.values || [],
          showSymbol: false,
          lineStyle: { width: 2, color: UP },
          areaStyle: { color: "rgba(229,72,77,0.08)" },
        },
      ],
    };
  }, [excess]);

  const yearlyOption = useMemo<EChartsOption>(() => {
    const entries = Object.entries(excess?.excess_yearly || {}).sort(([a], [b]) => a.localeCompare(b));
    return {
      tooltip: { trigger: "axis", valueFormatter: (v) => `${v}%` },
      legend: { top: 0, right: 0, itemWidth: 10, itemHeight: 10 },
      grid: { left: 44, right: 12, top: 30, bottom: 28 },
      xAxis: { type: "category", data: entries.map(([y]) => y) },
      yAxis: { type: "value", axisLabel: { formatter: "{value}%" } },
      series: [
        { name: "组合", type: "bar", barMaxWidth: 16, data: entries.map(([, v]) => pct(v.port)), itemStyle: { color: ACCENT, borderRadius: [3, 3, 0, 0] } },
        { name: "全A等权", type: "bar", barMaxWidth: 16, data: entries.map(([, v]) => pct(v.bench)), itemStyle: { color: MUTED, borderRadius: [3, 3, 0, 0] } },
        {
          name: "超额",
          type: "line",
          data: entries.map(([, v]) => pct(v.excess)),
          symbolSize: 6,
          lineStyle: { color: UP, width: 2 },
          itemStyle: { color: UP },
        },
      ],
    };
  }, [excess]);

  const brinsonOption = useMemo<EChartsOption>(() => {
    const rows = [...(excess?.brinson_industry || [])].sort((a, b) => (a.total ?? 0) - (b.total ?? 0));
    const mk = (k: "allocation" | "selection" | "interaction", name: string, color: string) => ({
      name,
      type: "bar" as const,
      stack: "e",
      barMaxWidth: 12,
      data: rows.map((r) => pct(r[k])),
      itemStyle: { color },
    });
    return {
      tooltip: { trigger: "axis", axisPointer: { type: "shadow" }, valueFormatter: (v) => `${v}%` },
      legend: { top: 0, right: 0, itemWidth: 10, itemHeight: 10 },
      grid: { left: 72, right: 16, top: 28, bottom: 24 },
      xAxis: { type: "value", axisLabel: { formatter: "{value}%" } },
      yAxis: { type: "category", data: rows.map((r) => r.industry) },
      series: [mk("selection", "选股", UP), mk("allocation", "配置", ACCENT), mk("interaction", "交互", "#f59e0b")],
    };
  }, [excess]);

  if (!data) return <div className="empty">加载中…</div>;

  return (
    <div>
      <PageHead title="归因分析">
        <Seg items={TIERS.map((t) => ({ key: t, label: TIER_LABEL[t] }))} value={tier} onChange={setTier} />
      </PageHead>

      <div className="grid-kpi">
        <Kpi label="α · 全A等权" value={fmtSignedPct(abEqw?.alpha_annual)} cls={signClass(abEqw?.alpha_annual)} sub={`t ${fmtNum(abEqw?.alpha_t_nw, 2)}`} />
        <Kpi label="β" value={fmtNum(abEqw?.beta, 2)} sub={`R² ${fmtNum(abEqw?.r2, 2)}`} />
        <Kpi label="α · 控 5 风格" value={fmtSignedPct(style?.models[1]?.alpha_ann)} cls={signClass(style?.models[1]?.alpha_ann)} sub={`t ${fmtNum(style?.models[1]?.t_alpha, 2)}`} />
        <Kpi label="累计选股效应" value={fmtSignedPct(bs?.selection, 1)} cls={signClass(bs?.selection)} />
        <Kpi label="累计配置效应" value={fmtSignedPct(bs?.allocation, 1)} cls={signClass(bs?.allocation)} />
      </div>

      <h2 className="section">风格归因</h2>
      <div className="grid-3">
        <Panel title="年化 α · 逐步控制风格">
          <EChart option={alphaOption} height={260} dark={dark} />
        </Panel>
        <Panel title="风格收益贡献">
          <EChart option={carryOption} height={260} dark={dark} />
        </Panel>
        <Panel title="持仓风格暴露" extra={exposure ? `${exposure.date}` : undefined}>
          <EChart option={exposureOption} height={260} dark={dark} />
        </Panel>
      </div>

      <h2 className="section">超额归因</h2>
      <div className="grid-2">
        <Panel title="相对全A等权累计超额">
          <EChart option={excessOption} height={280} dark={dark} />
        </Panel>
        <Panel title="分年收益">
          <EChart option={yearlyOption} height={280} dark={dark} />
        </Panel>
      </div>
      <Panel title="行业 Brinson">
        <EChart option={brinsonOption} height={620} dark={dark} />
      </Panel>
    </div>
  );
}
