import type { MetricItem } from "./metrics";
import { fmtNum, fmtPct, fmtSignedPct } from "./format";

export interface NavBlock {
  dates: string[];
  values: (number | null)[];
  dd?: (number | null)[];
  bench?: (number | null)[];
}

export type RangeKey = "all" | "5y" | "3y" | "1y" | "6m" | "1m";
export const RANGES: { key: RangeKey; label: string }[] = [
  { key: "all", label: "全部" },
  { key: "5y", label: "5Y" },
  { key: "3y", label: "3Y" },
  { key: "1y", label: "1Y" },
];

export const SIM_RANGES: { key: RangeKey; label: string }[] = [
  { key: "all", label: "全部" },
  { key: "1y", label: "1年" },
  { key: "6m", label: "6个月" },
  { key: "1m", label: "1个月" },
];

const TAKE: Record<RangeKey, number> = { all: Infinity, "5y": 1260, "3y": 756, "1y": 252, "6m": 126, "1m": 21 };

function normSeries(arr: (number | null)[] | undefined): (number | null)[] | undefined {
  if (!arr) return undefined;
  const base = arr.find((v): v is number => typeof v === "number" && Number.isFinite(v) && v > 0);
  if (!base) return arr.map(() => null);
  return arr.map((v) => (v == null || !Number.isFinite(v) ? null : Number((v / base).toFixed(6))));
}

function calcDrawdown(values: (number | null)[]): (number | null)[] {
  let peak = 0;
  return values.map((v) => {
    if (v == null || !Number.isFinite(v) || v <= 0) return null;
    if (v > peak) peak = v;
    return peak > 0 ? Number((v / peak - 1).toFixed(6)) : 0;
  });
}

export function sliceRange(nav: NavBlock, range: RangeKey): NavBlock {
  const n = nav.values.length;
  if (!n) return nav;
  const start = Math.max(0, n - TAKE[range]);
  const values = normSeries(nav.values.slice(start)) || [];
  return {
    dates: nav.dates.slice(start),
    values,
    dd: start === 0 && nav.dd?.length === n ? nav.dd : calcDrawdown(values),
    bench: normSeries(nav.bench?.slice(start)),
  };
}

/** 自选区间裁切（含首尾交易日），口径与预设区间一致：策略与基准各自以区间首日归一。 */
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
  const values = normSeries(nav.values.slice(a, b)) || [];
  return {
    dates: nav.dates.slice(a, b),
    values,
    dd: calcDrawdown(values),
    bench: normSeries(nav.bench?.slice(a, b)),
  };
}

/** 按裁切后的净值序列计算分年收益，使分年柱图随时间区间联动。 */
export function rangeYearly(dates: string[], values: (number | null)[]): Record<string, number> {
  const byYear = new Map<string, { first: number; last: number }>();
  let prevLast: number | null = null;
  let prevYear = "";
  const out: Record<string, number> = {};
  for (let i = 0; i < dates.length; i++) {
    const v = values[i];
    if (typeof v !== "number" || !Number.isFinite(v) || v <= 0) continue;
    const y = dates[i].slice(0, 4);
    const rec = byYear.get(y);
    if (!rec) {
      byYear.set(y, { first: prevYear && prevLast != null ? prevLast : v, last: v });
    } else {
      rec.last = v;
    }
    prevLast = v;
    prevYear = y;
  }
  byYear.forEach(({ first, last }, y) => {
    if (first > 0) out[y] = last / first - 1;
  });
  return out;
}

/** 区间绩效：收益/年化/波动/Sharpe/回撤及区间/Calmar/日胜率。 */
export function rangeStats(
  values: (number | null)[],
  dates?: string[],
): {
  ret: number | null;
  ann: number | null;
  vol: number | null;
  sharpe: number | null;
  mdd: number | null;
  mddStart: string | null;
  mddEnd: string | null;
  mddStartIdx: number | null;
  mddEndIdx: number | null;
  calmar: number | null;
  winRate: number | null;
} {
  const pts: { idx: number; v: number }[] = [];
  values.forEach((x, idx) => {
    if (typeof x === "number" && Number.isFinite(x) && x > 0) pts.push({ idx, v: x });
  });
  if (pts.length < 3) {
    return {
      ret: null,
      ann: null,
      vol: null,
      sharpe: null,
      mdd: null,
      mddStart: null,
      mddEnd: null,
      mddStartIdx: null,
      mddEndIdx: null,
      calmar: null,
      winRate: null,
    };
  }
  const ret = pts[pts.length - 1].v / pts[0].v - 1;
  const years = (pts.length - 1) / 252;
  const ann = years > 0 ? Math.pow(1 + ret, 1 / years) - 1 : null;
  const rets: number[] = [];
  let wins = 0;
  let active = 0;
  for (let i = 1; i < pts.length; i++) {
    const r = pts[i].v / pts[i - 1].v - 1;
    rets.push(r);
    if (r !== 0) {
      active++;
      if (r > 0) wins++;
    }
  }
  const mean = rets.reduce((a, b) => a + b, 0) / rets.length;
  const vol = Math.sqrt(rets.reduce((a, b) => a + (b - mean) ** 2, 0) / (rets.length - 1)) * Math.sqrt(252);
  let peakVal = pts[0].v;
  let peakIdx = pts[0].idx;
  let mdd = 0;
  let mddStartIdx: number | null = null;
  let mddEndIdx: number | null = null;
  for (const p of pts) {
    if (p.v > peakVal) {
      peakVal = p.v;
      peakIdx = p.idx;
    }
    const dd = p.v / peakVal - 1;
    if (dd < mdd) {
      mdd = dd;
      mddStartIdx = peakIdx;
      mddEndIdx = p.idx;
    }
  }
  return {
    ret,
    ann,
    vol,
    sharpe: vol > 0 && ann != null ? ann / vol : null,
    mdd,
    mddStart: mddStartIdx != null && dates ? dates[mddStartIdx] || null : null,
    mddEnd: mddEndIdx != null && dates ? dates[mddEndIdx] || null : null,
    mddStartIdx,
    mddEndIdx,
    calmar: ann != null && mdd < 0 ? ann / Math.abs(mdd) : null,
    winRate: active > 0 ? wins / active : null,
  };
}

/** 计算相对基准的超额最大回撤与信息比率（IR）。 */
export function excessRiskStats(
  values: (number | null)[],
  bench?: (number | null)[],
): { excessMdd: number | null; infoRatio: number | null } {
  if (!bench || !bench.length) return { excessMdd: null, infoRatio: null };
  const ratios: number[] = [];
  const activeRets: number[] = [];
  let prevV: number | null = null;
  let prevB: number | null = null;
  for (let i = 0; i < values.length; i++) {
    const v = values[i];
    const b = bench[i];
    if (typeof v === "number" && Number.isFinite(v) && v > 0 && typeof b === "number" && Number.isFinite(b) && b > 0) {
      ratios.push(v / b);
      if (prevV != null && prevB != null) {
        activeRets.push(v / prevV - b / prevB);
      }
      prevV = v;
      prevB = b;
    }
  }
  if (ratios.length < 3) return { excessMdd: null, infoRatio: null };
  let peak = ratios[0];
  let excessMdd = 0;
  for (const r of ratios) {
    if (r > peak) peak = r;
    const dd = r / peak - 1;
    if (dd < excessMdd) excessMdd = dd;
  }
  let infoRatio: number | null = null;
  if (activeRets.length >= 3) {
    const mean = activeRets.reduce((a, b) => a + b, 0) / activeRets.length;
    const variance = activeRets.reduce((a, b) => a + (b - mean) ** 2, 0) / (activeRets.length - 1);
    const te = Math.sqrt(variance) * Math.sqrt(252);
    if (te > 0) infoRatio = (mean * 252) / te;
  }
  return { excessMdd, infoRatio };
}

/** 由日频净值计算每日收益率（%）。 */
export function dailyReturnsPct(values: (number | null)[]): (number | null)[] {
  let prev: number | null = null;
  return values.map((v) => {
    if (typeof v !== "number" || !Number.isFinite(v) || v <= 0) return null;
    if (prev == null) {
      prev = v;
      return 0;
    }
    const r = Number(((v / prev - 1) * 100).toFixed(2));
    prev = v;
    return r;
  });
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
  extra?: { excessMdd?: number | null; infoRatio?: number | null },
  label = "策略",
): MetricItem[] {
  const excess = excessOf(stats.ret, bench?.ret ?? null);
  const sign = (v: number | null | undefined) => (v == null ? "" : v > 0 ? "up" : v < 0 ? "down" : "");
  const pct1 = (v: number | null | undefined) => (v == null ? "—" : fmtSignedPct(v, 1));
  const mddSub = stats.mddStart && stats.mddEnd ? `${stats.mddStart.slice(2)} ~ ${stats.mddEnd.slice(2)}` : undefined;
  return [
    { label: `${label}收益`, value: pct1(stats.ret), tone: sign(stats.ret) as MetricItem["tone"] },
    { label: "策略年化", value: pct1(stats.ann), tone: sign(stats.ann) as MetricItem["tone"] },
    { label: "超额收益", value: pct1(excess), tone: sign(excess) as MetricItem["tone"] },
    { label: "基准收益", value: bench ? pct1(bench.ret) : "—", tone: sign(bench?.ret) as MetricItem["tone"] },
    { label: "夏普比率", value: fmtNum(stats.sharpe, 2) },
    { label: "最大回撤", value: stats.mdd == null ? "—" : fmtPct(Math.abs(stats.mdd), 1), sub: mddSub },
    {
      label: "超额最大回撤",
      value: extra?.excessMdd == null ? "—" : fmtPct(Math.abs(extra.excessMdd), 1),
    },
    { label: "信息比率", value: fmtNum(extra?.infoRatio, 2) },
    { label: "Calmar", value: fmtNum(stats.calmar, 2) },
    { label: "日胜率", value: stats.winRate == null ? "—" : fmtPct(stats.winRate, 1) },
    { label: "策略波动", value: stats.vol == null ? "—" : fmtPct(stats.vol, 1) },
    { label: "基准波动", value: bench?.vol == null ? "—" : fmtPct(bench.vol, 1) },
  ];
}

export interface PaperHoldingPeriod {
  idx: number;
  tradeDate: string;
  startDate: string;
  endDate: string;
  days: number;
  ret: number;
  benchRet: number | null;
  excess: number | null;
  mdd: number;
  ongoing: boolean;
}

function normIsoDate(d: string): string {
  const s = String(d || "").trim();
  if (/^\d{8}$/.test(s)) return `${s.slice(0, 4)}-${s.slice(4, 6)}-${s.slice(6, 8)}`;
  return s.slice(0, 10);
}

/** 按真实调仓成交日切分模拟盘持仓期收益（各期复利连乘严丝合缝等于累计收益）。 */
export function calcPaperHoldingPeriods(
  equity: { dates: string[]; values: (number | null)[]; bench?: (number | null)[] } | undefined,
  tradeDates: string[],
): PaperHoldingPeriod[] {
  if (!equity?.dates.length || !tradeDates.length) return [];
  const pts: { d: string; v: number; b: number | null }[] = [];
  for (let i = 0; i < equity.dates.length; i++) {
    const v = equity.values[i];
    if (typeof v === "number" && Number.isFinite(v) && v > 0) {
      const bRaw = equity.bench?.[i];
      const b = typeof bRaw === "number" && Number.isFinite(bRaw) && bRaw > 0 ? bRaw : null;
      pts.push({ d: normIsoDate(equity.dates[i]), v, b });
    }
  }
  if (pts.length < 2) return [];

  // 按日期升序去重，保留原始字符串供点击联动成交记录
  const seen = new Map<string, string>();
  for (const raw of tradeDates) {
    const iso = normIsoDate(raw);
    if (iso && !seen.has(iso)) seen.set(iso, raw);
  }
  const sorted = Array.from(seen.entries()).sort(([a], [b]) => a.localeCompare(b));

  const anchors: { iso: string; raw: string; execIdx: number }[] = [];
  for (const [iso, raw] of sorted) {
    const execIdx = pts.findIndex((p) => p.d >= iso);
    if (execIdx < 0) continue;
    if (anchors.length > 0 && anchors[anchors.length - 1].execIdx === execIdx) continue;
    anchors.push({ iso, raw, execIdx });
  }
  if (!anchors.length) return [];

  const out: PaperHoldingPeriod[] = [];
  for (let i = 0; i < anchors.length; i++) {
    const startIdx = anchors[i].execIdx;
    const endIdx = i + 1 < anchors.length ? anchors[i + 1].execIdx - 1 : pts.length - 1;
    if (endIdx < startIdx) continue;
    const prevIdx = Math.max(0, startIdx - 1);
    const baseV = pts[prevIdx].v;
    const endV = pts[endIdx].v;
    const ret = endV / baseV - 1;
    const baseB = pts[prevIdx].b;
    const endB = pts[endIdx].b;
    const benchRet = baseB != null && endB != null ? endB / baseB - 1 : null;
    let peak = pts[prevIdx].v;
    let mdd = 0;
    for (let j = prevIdx; j <= endIdx; j++) {
      if (pts[j].v > peak) peak = pts[j].v;
      const dd = pts[j].v / peak - 1;
      if (dd < mdd) mdd = dd;
    }
    out.push({
      idx: out.length + 1,
      tradeDate: anchors[i].raw,
      startDate: pts[startIdx].d,
      endDate: pts[endIdx].d,
      days: endIdx - startIdx + 1,
      ret,
      benchRet,
      excess: excessOf(ret, benchRet),
      mdd,
      ongoing: i === anchors.length - 1,
    });
  }
  return out;
}

export interface CalendarPeriodItem {
  key: string;
  year: string;
  month: number;
  startDate: string;
  endDate: string;
  ret: number;
  benchRet: number | null;
  excess: number | null;
}

function isoWeekKey(dateStr: string): string {
  const [y, m, d] = dateStr.split("-").map(Number);
  if (!y || !m || !d) return dateStr;
  const dt = new Date(Date.UTC(y, m - 1, d));
  const day = dt.getUTCDay() || 7;
  dt.setUTCDate(dt.getUTCDate() + 4 - day);
  const yearStart = new Date(Date.UTC(dt.getUTCFullYear(), 0, 1));
  const weekNo = Math.ceil(((dt.getTime() - yearStart.getTime()) / 86400000 + 1) / 7);
  return `${dt.getUTCFullYear()}-W${String(weekNo).padStart(2, "0")}`;
}

/** 按自然月或自然周切分净值序列的分期收益（与基准同口径复利链式计算）。 */
export function calcCalendarPeriods(
  dates: string[],
  values: (number | null)[],
  bench: (number | null)[] | undefined,
  freq: "month" | "week",
): CalendarPeriodItem[] {
  const groups = new Map<
    string,
    {
      year: string;
      month: number;
      startDate: string;
      endDate: string;
      baseV: number;
      lastV: number;
      baseB: number | null;
      lastB: number | null;
    }
  >();
  let prevLastV: number | null = null;
  let prevLastB: number | null = null;
  let prevKey = "";

  for (let i = 0; i < dates.length; i++) {
    const v = values[i];
    if (typeof v !== "number" || !Number.isFinite(v) || v <= 0) continue;
    const d = dates[i];
    const bRaw = bench?.[i];
    const b = typeof bRaw === "number" && Number.isFinite(bRaw) && bRaw > 0 ? bRaw : null;
    const key = freq === "month" ? d.slice(0, 7) : isoWeekKey(d);
    const rec = groups.get(key);
    if (!rec) {
      groups.set(key, {
        year: d.slice(0, 4),
        month: Number(d.slice(5, 7)) || 0,
        startDate: d,
        endDate: d,
        baseV: prevKey && prevLastV != null ? prevLastV : v,
        lastV: v,
        baseB: prevKey && prevLastB != null ? prevLastB : b,
        lastB: b,
      });
    } else {
      rec.endDate = d;
      rec.lastV = v;
      if (b != null) {
        if (rec.baseB == null) rec.baseB = b;
        rec.lastB = b;
      }
    }
    prevLastV = v;
    if (b != null) prevLastB = b;
    prevKey = key;
  }

  const out: CalendarPeriodItem[] = [];
  groups.forEach((g, key) => {
    if (g.baseV <= 0) return;
    const ret = g.lastV / g.baseV - 1;
    const benchRet = g.baseB != null && g.lastB != null && g.baseB > 0 ? g.lastB / g.baseB - 1 : null;
    out.push({
      key,
      year: g.year,
      month: g.month,
      startDate: g.startDate,
      endDate: g.endDate,
      ret,
      benchRet,
      excess: excessOf(ret, benchRet),
    });
  });
  return out;
}

export interface PeriodSummary {
  count: number;
  winRate: number | null;
  excessWinRate: number | null;
  best: { key: string; val: number } | null;
  worst: { key: string; val: number } | null;
  maxWinStreak: number;
  maxLoseStreak: number;
}

export function summarizePeriods(
  items: CalendarPeriodItem[],
  field: "ret" | "excess",
): PeriodSummary {
  let count = 0;
  let wins = 0;
  let exCount = 0;
  let exWins = 0;
  let best: { key: string; val: number } | null = null;
  let worst: { key: string; val: number } | null = null;
  let curWin = 0;
  let curLose = 0;
  let maxWinStreak = 0;
  let maxLoseStreak = 0;

  for (const it of items) {
    if (it.excess != null) {
      exCount++;
      if (it.excess > 0) exWins++;
    }
    const val = field === "excess" ? it.excess : it.ret;
    if (val == null || !Number.isFinite(val)) continue;
    count++;
    if (val > 0) {
      wins++;
      curWin++;
      curLose = 0;
      if (curWin > maxWinStreak) maxWinStreak = curWin;
    } else if (val < 0) {
      curLose++;
      curWin = 0;
      if (curLose > maxLoseStreak) maxLoseStreak = curLose;
    } else {
      curWin = 0;
      curLose = 0;
    }
    if (!best || val > best.val) best = { key: it.key, val };
    if (!worst || val < worst.val) worst = { key: it.key, val };
  }
  return {
    count,
    winRate: count > 0 ? wins / count : null,
    excessWinRate: exCount > 0 ? exWins / exCount : null,
    best,
    worst,
    maxWinStreak,
    maxLoseStreak,
  };
}
