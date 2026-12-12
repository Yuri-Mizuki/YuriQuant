export interface StrategyCard {
  key: string;
  label: string;
  kind: "alpha" | "etf" | "event";
  runner: string;
  report_dir: string;
  order: number;
  metrics?: {
    ann?: number | null;
    excess_ann?: number | null;
    sharpe?: number | null;
    max_dd?: number | null;
    turnover?: number | null;
    nhold_mean?: number | null;
    window?: string | null;
    overlay?: string | null;
    t_stat?: number | null;
    note?: string | null;
  };
}

export interface ScheduleTask {
  key: string;
  name: string;
  status: "active" | "planned" | "retired";
  system: string;
  time: string;
  schedule: string;
  description: string;
}

export interface OverviewData {
  generated_at: string;
  cards: StrategyCard[];
  catalog_count: number;
  factor_board_meta: {
    n_cached: number;
    data_end?: string | null;
    created_at?: string | null;
  };
  schedule: ScheduleTask[];
}

export interface TierReport {
  tier: string;
  label: string;
  overlay?: string | null;
  signal_key?: string;
  strategy?: string;
  params?: Record<string, unknown>;
  window?: string;
  n_days?: number;
  capital?: number;
  lot_size?: number;
  ann?: number;
  sharpe?: number;
  sharpe_arith?: number;
  sharpe_t_stat?: number;
  max_dd?: number;
  vol?: number;
  calmar?: number;
  turnover?: number;
  cost_bp?: number;
  nhold_mean?: number;
  nhold_min?: number;
  yearly?: Record<string, number>;
}

export interface StrategiesData {
  meta: {
    family: string;
    profile: string;
    view: string;
    execution: string;
    overlay?: string | null;
    end_align?: number | string | null;
  };
  tiers: Record<string, TierReport>;
  nav: { dates: string[]; series: Record<string, (number | null)[]> };
  drawdown: { dates: string[]; series: Record<string, (number | null)[]> };
  /** 全A等权基准净值（日频，首日归一）——所有策略共用同一基准。 */
  bench?: { dates: string[]; values: (number | null)[] };
  etf: {
    meta: Record<string, unknown>;
    signals: Record<string, unknown>[];
    candidates: Record<string, unknown>[];
    metrics: { ann?: number; sharpe?: number; max_dd?: number; vol?: number; window?: string; note?: string };
    nav?: { dates: string[]; values: (number | null)[]; dd: (number | null)[] } | null;
    yearly?: Record<string, number>;
  };
  inc_pure: {
    state: Record<string, unknown>;
    metrics: {
      ann_ret?: number;
      ann_excess_gross?: number;
      ann_excess_net?: number;
      t_stat?: number;
      sharpe?: number;
      max_dd?: number;
      hold_days?: number;
      yr_pos?: string;
      window?: string;
      note?: string;
    };
    nav?: { dates: string[]; values: (number | null)[]; dd: (number | null)[] } | null;
    yearly?: Record<string, number>;
  };
}

export interface LiveAccount {
  key: string;
  label: string;
  kind: "alpha" | "etf" | "event";
  meta: Record<string, unknown>;
  holdings: Record<string, unknown>[];
  orders?: Record<string, unknown>[];
  pending_orders?: Record<string, unknown>[];
  candidates?: Record<string, unknown>[];
  history?: {
    date: string;
    meta: Record<string, unknown>;
    holdings: Record<string, unknown>[];
    orders: Record<string, unknown>[];
  }[];
  trades?: { date: string; rows: Record<string, unknown>[] }[];
  equity?: {
    dates: string[];
    values: (number | null)[];
    dd: (number | null)[];
    /** 基准净值，与 dates 对齐、以账户首日归一为 1.0 */
    bench?: (number | null)[];
    bench_label?: string;
  };
}

export interface LiveData {
  accounts: LiveAccount[];
}

export interface StrategyPicksSnapshot {
  summary: Record<string, number | string | null | undefined>;
  rows: Record<string, unknown>[];
  industry_rank: {
    industry: string;
    n_picks: number;
    share: number;
    top_stock?: string;
  }[];
}

export interface StrategyPicks {
  key: string;
  label: string;
  kind: "alpha" | "etf" | "event";
  signal_key?: string;
  rule_summary?: string;
  dates: string[];
  by_date: Record<string, StrategyPicksSnapshot>;
}

export interface PicksData {
  by_strategy: Record<string, StrategyPicks>;
}

export interface FactorRow {
  name: string;
  family?: string;
  degenerate?: boolean;
  source?: string;
  label?: string;
  formula?: string;
  coverage?: number;
  n_days?: number;
  start?: string;
  end?: string;
  [key: string]: unknown;
}

export interface FactorsSummaryData {
  meta: { data_end?: string; created_at?: string; n_cached: number };
  families: string[];
  columns: string[];
  factors: FactorRow[];
}

export interface FactorDetailData {
  name: string;
  start?: string;
  end?: string;
  n_days?: number;
  degenerate?: boolean;
  ic: Record<string, Record<string, number | null>>;
  ic_by_h: Record<string, Record<string, Record<string, number | null>>>;
  metrics: Record<string, Record<string, Record<string, number | null>>>;
  turnover: Record<string, number | null>;
  industry_ic: Record<string, number | null>;
  curves: {
    dates: string[];
    q1_net?: (number | null)[];
    q5_net?: (number | null)[];
    q1_gross?: (number | null)[];
    q5_gross?: (number | null)[];
  };
  monthly_ic: {
    months: string[];
    ic?: (number | null)[];
    ic_h5?: (number | null)[];
    ic_h20?: (number | null)[];
  };
}

export interface MonitoringAlert {
  rule: string;
  level: "warning" | "critical";
  message: string;
}

export interface ProductionIcData {
  available: boolean;
  status: "normal" | "warning" | "critical";
  window?: number;
  latest_date?: string;
  latest_source?: string;
  n_days_total?: number;
  n_days_eval?: number;
  n_days_live?: number;
  kpis?: {
    ic_raw_full?: number | null;
    ic_raw_recent?: number | null;
    ic_raw_t_nw?: number | null;
    ic_neutral_full?: number | null;
    ic_neutral_recent?: number | null;
    top_excess_full?: number | null;
    top_excess_recent?: number | null;
    mktcap_drift_full?: number | null;
    mktcap_drift_recent?: number | null;
    primary_h?: number;
    ic_raw_h10_full?: number | null;
    ic_raw_h10_recent?: number | null;
    ic_raw_h20_full?: number | null;
    ic_raw_h20_recent?: number | null;
    ic_neutral_h10_full?: number | null;
    ic_neutral_h10_recent?: number | null;
    ic_neutral_h20_full?: number | null;
    ic_neutral_h20_recent?: number | null;
  };
  mktcap_drift_yearly?: Record<string, number>;
  alerts: MonitoringAlert[];
  series?: {
    dates: string[];
    ic_raw_ma20: (number | null)[];
    ic_raw_ma60: (number | null)[];
    ic_neu_ma20: (number | null)[];
    ic_neu_ma60: (number | null)[];
    mktcap_drift_ma20: (number | null)[];
    ic_h1_ma20?: (number | null)[];
    ic_h1_ma60?: (number | null)[];
    ic_h10_ma20?: (number | null)[];
    ic_h10_ma60?: (number | null)[];
    ic_h20_ma20?: (number | null)[];
    ic_h20_ma60?: (number | null)[];
    ic_h1_last_date?: string | null;
    ic_h10_last_date?: string | null;
    ic_h20_last_date?: string | null;
    horizons?: number[];
    z_size?: (number | null)[];
    z_mom?: (number | null)[];
    z_vol?: (number | null)[];
    z_turn?: (number | null)[];
  };
  recent?: {
    date: string;
    source: string;
    n_hold?: number | null;
    ic_raw?: number | null;
    ic_neutral?: number | null;
    ic_raw_h10?: number | null;
    ic_raw_h20?: number | null;
    mktcap_spearman?: number | null;
    top_excess?: number | null;
    z_size?: number | null;
    z_mom?: number | null;
    z_vol?: number | null;
    z_turn?: number | null;
  }[];
}

export interface FactorHealthData {
  available: boolean;
  run_date?: string;
  as_of?: string;
  dataset?: string;
  window?: number;
  window_long?: number;
  data_lag_days?: number;
  data_stale?: boolean;
  n_factors?: number;
  n_models?: number;
  n_critical?: number;
  n_warning?: number;
  n_normal?: number;
  n_skipped_no_ic?: number;
  by_source?: {
    source_group: string;
    n_total: number;
    n_critical: number;
    n_warning: number;
    n_normal: number;
    median_abs_ic_full?: number | null;
    median_abs_ic_60d?: number | null;
    median_abs_ic_252d?: number | null;
  }[];
  top_alerts?: {
    name: string;
    source_group: string;
    status: "critical" | "warning";
    ic_full?: number | null;
    ic_60d?: number | null;
    ic_252d?: number | null;
    ic_retention?: number | null;
    t_nw_60d?: number | null;
    rules: string[];
    message: string;
  }[];
}

export interface MonitoringData {
  generated_at: string;
  production_ic: ProductionIcData;
  factor_health: FactorHealthData;
}

export interface StyleModelRow {
  model: string;
  alpha_ann: number | null;
  t_alpha: number | null;
  beta_mkt: number | null;
  r2: number | null;
}

export interface ExcessTier {
  alpha_beta: {
    bench: string;
    alpha_annual: number | null;
    alpha_t_nw: number | null;
    beta: number | null;
    r2: number | null;
    n: number | null;
  }[];
  brinson_summary: {
    active_return?: number | null;
    allocation?: number | null;
    selection?: number | null;
    interaction?: number | null;
  };
  brinson_industry: {
    industry: string;
    allocation: number | null;
    selection: number | null;
    interaction: number | null;
    total: number | null;
  }[];
  excess_curve: { dates: string[]; values: (number | null)[] };
  excess_yearly: Record<string, { port: number; bench: number; excess: number }>;
}

export interface AttributionData {
  style: Record<
    string,
    {
      models: StyleModelRow[];
      core_betas: { factor: string; beta: number | null; t: number | null; carry_ann: number | null }[];
    }
  >;
  exposure: Record<
    string,
    { date: string; n_hold: number; items: { var: string; exposure: number | null; z: number | null; p: number | null }[] }
  >;
  excess: { end_align?: number; tiers?: Record<string, ExcessTier> };
}
