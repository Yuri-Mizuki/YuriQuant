import type { MetricItem } from "./metrics";
import { fmtNum, fmtPct, fmtSignedPct } from "./format";

export interface NavBlock {
  dates: string[];
  values: (number | null)[];
  dd?: (number | null)[];
  bench?: (number | null)[];
}

export type RangeKey = "all" | "5y" | "3y" | "1y";
export const RANGES: { key: RangeKey; label: string }[] = [
  { key: "all", label: "全部" },
  { key: "5y", label: "5Y" },
  { key: "3y", label: "3Y" },
  { key: "1y", label: "1Y" },
];

const TAKE: Record<RangeKey, number> = { all: Infinity, "5y": 1260, "3y": 756, "1y": 252 };

export function sliceRange(nav: NavBlock, range: RangeKey): NavBlock {
  const n = nav.values.length;
  if (!n) return nav;
  const start = Math.max(0, n - TAKE[range]);
  const base = nav.values[start];
  const norm = (v: number | null | undefined) => (v == null || !base ? null : Number((v / base).toFixed(6)));
  return {
    dates: nav.dates.slice(start),
    values: nav.values.slice(start).map(norm),
    dd: nav.dd?.slice(start),
    bench: nav.bench?.slice(start).map(norm),
  };
}

/** 自选区间裁切（含首尾交易日），口径与预设区间一致：都以区间首日归一。 */
export function sliceDates(nav: NavBlock, start: string, end: string): NavBlock {
  if (!nav.dates.length) return nav;
  const from = start || nav.dates[0];
  const to = end || nav.dates[nav.dates.length - 1];
  const idx = nav.dates
    .map((d, i) => ({ d, i }))
    .filter(({ d }) => d >= from && d <= to)
    .map(({ i }) => i);
  if (idx.length < 2) return nav;
  const a = idx[0];
  const b = idx[idx.length - 1] + 1;
  const base = nav.values[a];
  const norm = (v: number | null | undefined) => (v == null || !base ? null : Number((v / base).toFixed(6)));
  return {
    dates: nav.dates.slice(a, b),
    values: nav.values.slice(a, b).map(norm),
    dd: nav.dd?.slice(a, b),
    bench: nav.bench?.slice(a, b).map(norm),
  };
}

/** 区间绩效：收益/年化/波动/Sharpe/回撤/Calmar，口径与聚宽收益概述一致。 */
export function rangeStats(values: (number | null)[]): {
  ret: number | null;
  ann: number | null;
  vol: number | null;
  sharpe: number | null;
  mdd: number | null;
  calmar: number | null;
} {
  const v = values.filter((x): x is number => typeof x === "number" && Number.isFinite(x) && x > 0);
  if (v.length < 3) return { ret: null, ann: null, vol: null, sharpe: null, mdd: null, calmar: null };
  const ret = v[v.length - 1] / v[0] - 1;
  const years = v.length / 252;
  const ann = years > 0 ? Math.pow(1 + ret, 1 / years) - 1 : null;
  const rets: number[] = [];
  for (let i = 1; i < v.length; i++) rets.push(v[i] / v[i - 1] - 1);
  const mean = rets.reduce((a, b) => a + b, 0) / rets.length;
  const vol = Math.sqrt(rets.reduce((a, b) => a + (b - mean) ** 2, 0) / (rets.length - 1)) * Math.sqrt(252);
  let peak = v[0];
  let mdd = 0;
  for (const x of v) {
    peak = Math.max(peak, x);
    mdd = Math.min(mdd, x / peak - 1);
  }
  return {
    ret,
    ann,
    vol,
    sharpe: vol > 0 && ann != null ? ann / vol : null,
    mdd,
    calmar: ann != null && mdd < 0 ? ann / Math.abs(mdd) : null,
  };
}

/** 聚宽口径超额：(1+策略)/(1+基准)-1，而不是简单相减。 */
export function excessOf(portRet: number | null, benchRet: number | null): number | null {
  if (portRet == null || benchRet == null || benchRet <= -1) return null;
  return (1 + portRet) / (1 + benchRet) - 1;
}

/** 全A等权基准对齐：按日期映射（缺失前向填充），并归一到策略首个有效日。 */
export function alignBench(
  nav: NavBlock,
  bench?: { dates: string[]; values: (number | null)[] },
): (number | null)[] | undefined {
  if (!bench?.dates.length || !nav.values.length) return undefined;
  const map = new Map<string, number>();
  bench.dates.forEach((d, i) => {
    const v = bench.values[i];
    if (typeof v === "number" && v > 0) map.set(d, v);
  });
  let last: number | undefined;
  const raw: (number | null)[] = nav.dates.map((d, i) => {
    const b = map.get(d);
    if (b != null) last = b;
    const v = nav.values[i];
    return last && v ? last : null;
  });
  const first = raw.find((v) => v != null);
  if (!first) return undefined;
  return raw.map((v) => (v == null ? null : Number((v / first).toFixed(6))));
}

/** 由「相对全A等权超额比价」反推基准净值：bench = nav / ratio，并归一到同一首日。 */
export function deriveBench(nav: NavBlock, curve?: { dates: string[]; values: (number | null)[] }): (number | null)[] | undefined {
  if (!curve?.dates.length || !nav.values.length) return undefined;
  const ratio = new Map<string, number>();
  curve.dates.forEach((d, i) => {
    const v = curve.values[i];
    if (typeof v === "number" && v > 0) ratio.set(d, v);
  });
  let last: number | undefined;
  const raw: (number | null)[] = nav.dates.map((d, i) => {
    const r = ratio.get(d);
    if (r != null) last = r;
    const v = nav.values[i];
    return last && v ? v / last : null;
  });
  const first = raw.find((v) => v != null);
  if (!first) return undefined;
  return raw.map((v) => (v == null ? null : Number((v / first).toFixed(6))));
}

export function rangeMetricItems(
  stats: ReturnType<typeof rangeStats>,
  bench: ReturnType<typeof rangeStats> | null,
  label = "策略",
): MetricItem[] {
  const excess = excessOf(stats.ret, bench?.ret ?? null);
  const sign = (v: number | null) => (v == null ? "" : v > 0 ? "up" : v < 0 ? "down" : "");
  const pct1 = (v: number | null) => (v == null ? "—" : fmtSignedPct(v, 1));
  return [
    { label: `${label}收益`, value: pct1(stats.ret), tone: sign(stats.ret) as MetricItem["tone"] },
    { label: "基准收益", value: bench ? pct1(bench.ret) : "—", tone: sign(bench?.ret ?? null) as MetricItem["tone"] },
    { label: "超额收益", value: pct1(excess), tone: sign(excess) as MetricItem["tone"] },
    { label: "年化收益", value: pct1(stats.ann), tone: sign(stats.ann) as MetricItem["tone"] },
    { label: "年化波动", value: stats.vol == null ? "—" : fmtPct(stats.vol, 1) },
    { label: "Sharpe", value: fmtNum(stats.sharpe, 2) },
    { label: "最大回撤", value: stats.mdd == null ? "—" : fmtPct(Math.abs(stats.mdd), 1) },
    { label: "Calmar", value: fmtNum(stats.calmar, 2) },
  ];
}
