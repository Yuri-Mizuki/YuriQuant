import { fmtNum, fmtPct, fmtSignedPct, signClass } from "./format";
import type { OverviewData, StrategiesData } from "../types";

export interface MetricItem {
  label: string;
  value: string;
  sub?: string;
  tone?: "up" | "down" | "warn" | "";
}

export interface StrategyPerf {
  ann?: number | null;
  vol?: number | null;
  sharpe?: number | null;
  max_dd?: number | null;
  calmar?: number | null;
  nav?: (number | null)[] | null;
}

export interface TradingTraits {
  excess?: number | null;
  excessT?: number | null;
  turnover?: number | null;
  nhold?: number | null;
  holdDays?: number | null;
}

const TRADING_DAYS = 252;

function clean(values?: (number | null)[] | null): number[] {
  return (values || []).filter((x): x is number => typeof x === "number" && Number.isFinite(x) && x > 0);
}

/** 近 N 个交易日的区间收益，口径统一为净值首尾比。 */
export function windowReturn(values?: (number | null)[] | null, days = TRADING_DAYS): number | null {
  const c = clean(values);
  if (c.length < 2) return null;
  const base = c[Math.max(0, c.length - 1 - days)];
  if (!base) return null;
  return c[c.length - 1] / base - 1;
}

/** 年化波动：全样本日收益标准差 × √252，与 Sharpe 同窗口。 */
export function annVol(values?: (number | null)[] | null): number | null {
  const c = clean(values);
  if (c.length < 30) return null;
  const rets: number[] = [];
  for (let i = 1; i < c.length; i++) rets.push(c[i] / c[i - 1] - 1);
  const mean = rets.reduce((a, b) => a + b, 0) / rets.length;
  const variance = rets.reduce((a, b) => a + (b - mean) ** 2, 0) / (rets.length - 1);
  return Math.sqrt(variance) * Math.sqrt(TRADING_DAYS);
}

const toneOf = (v?: number | null): "up" | "down" | "" => (signClass(v) as "up" | "down" | "") || "";
const pct1 = (v?: number | null) => (v == null ? "—" : fmtSignedPct(v, 1));
const absPct1 = (v?: number | null) => (v == null ? "—" : fmtPct(Math.abs(v), 1));

/** 六个固定绩效槽位。前 3 格是卡片摘要，全 6 格是详情页主指标。 */
export function strategyMetricItems(p: StrategyPerf): MetricItem[] {
  const vol = p.vol ?? annVol(p.nav);
  const calmar = p.calmar ?? (p.ann != null && p.max_dd ? p.ann / Math.abs(p.max_dd) : null);
  return [
    { label: "年化收益", value: pct1(p.ann), tone: toneOf(p.ann) },
    { label: "Sharpe", value: fmtNum(p.sharpe, 2) },
    { label: "最大回撤", value: absPct1(p.max_dd) },
    { label: "近一年", value: pct1(windowReturn(p.nav)), tone: toneOf(windowReturn(p.nav)) },
    { label: "年化波动", value: p.vol == null && vol == null ? "—" : fmtPct(vol, 1) },
    { label: "Calmar", value: fmtNum(calmar, 2) },
  ];
}

/** 交易特征：策略特异，缺项直接省略，不与绩效混排。 */
export function tradingMetricItems(t: TradingTraits): MetricItem[] {
  const items: (MetricItem | null)[] = [
    t.excess != null ? { label: "年化超额", value: pct1(t.excess), tone: toneOf(t.excess) } : null,
    t.excessT != null ? { label: "超额 t", value: fmtNum(t.excessT, 2) } : null,
    t.turnover != null ? { label: "年化换手", value: fmtPct(t.turnover, 1) } : null,
    t.nhold != null ? { label: "均持仓", value: `${fmtNum(t.nhold, 1)} 只` } : null,
    t.holdDays != null ? { label: "持有期", value: `${t.holdDays} 日` } : null,
  ];
  return items.filter((x): x is MetricItem => x !== null);
}

export interface CardPerf extends StrategyPerf, TradingTraits {
  window?: string | null;
  overlay?: string | null;
}

/**
 * 把所有策略的数据源归一成同一套字段。
 * 注意 inc_pure 卡片里的 metrics.ann 是净超额，真实年化在 strategies.inc_pure.metrics.ann_ret。
 */
export function perfFor(key: string, strategies: StrategiesData): CardPerf {
  const tier = strategies.tiers[key];
  if (tier) {
    return {
      ann: tier.ann,
      vol: tier.vol,
      sharpe: tier.sharpe,
      max_dd: tier.max_dd,
      calmar: tier.calmar,
      nav: strategies.nav.series?.[key],
      turnover: tier.turnover,
      nhold: tier.nhold_mean,
      window: tier.window,
      overlay: tier.overlay,
    };
  }
  if (key === "etf_monthly") {
    const m = strategies.etf.metrics;
    return {
      ann: m.ann,
      vol: m.vol,
      sharpe: m.sharpe,
      max_dd: m.max_dd,
      nav: strategies.etf.nav?.values,
      window: m.window,
    };
  }
  if (key === "inc_pure") {
    const m = strategies.inc_pure.metrics;
    return {
      ann: m.ann_ret ?? m.ann_excess_net,
      vol: annVol(strategies.inc_pure.nav?.values),
      sharpe: m.sharpe,
      max_dd: m.max_dd,
      nav: strategies.inc_pure.nav?.values,
      excess: m.ann_excess_net,
      excessT: m.t_stat,
      holdDays: m.hold_days,
      window: m.window,
    };
  }
  return {};
}

/** 总览卡片用：取固定槽位的前 3 格，保证与详情页同名同序同格式。 */
export function cardMetrics(card: { key: string }, overview: OverviewData, strategies: StrategiesData): MetricItem[] {
  const perf = perfFor(card.key, strategies);
  if (perf.ann == null && card.key && overview) {
    const m = overview.cards.find((c) => c.key === card.key)?.metrics;
    if (m) return strategyMetricItems({ ann: m.ann, sharpe: m.sharpe, max_dd: m.max_dd, vol: null }).slice(0, 3);
  }
  return strategyMetricItems(perf).slice(0, 3);
}
