import type { ReactNode } from "react";
import type { MetricItem } from "../utils/metrics";

export function Kpi({ label, value, sub, cls = "" }: { label: string; value: ReactNode; sub?: ReactNode; cls?: string }) {
  return (
    <div className="kpi">
      <div className="kpi-label">{label}</div>
      <div className={`kpi-val num ${cls}`}>{value}</div>
      {sub != null && <div className="kpi-sub num">{sub}</div>}
    </div>
  );
}

/** 统一指标条：固定槽位、固定顺序、统一格式；支持卡片(card)与聚宽风格紧凑扁平栏(flat)。 */
export function MetricStrip({
  items,
  auto = false,
  cols,
  compact = false,
  flat = false,
}: {
  items: MetricItem[];
  auto?: boolean;
  cols?: number;
  compact?: boolean;
  flat?: boolean;
}) {
  if (!items.length) return null;
  return (
    <div
      className={`metric-strip ${auto ? "auto" : ""} ${cols ? `cols-${cols}` : ""} ${compact ? "compact" : ""} ${flat ? "flat" : ""}`}
    >
      {items.map((m, i) => (
        <div key={`${m.label}-${i}`} className="metric-cell">
          <div className="metric-label">{m.label}</div>
          <div className={`metric-value num ${m.tone || ""}`}>{m.value}</div>
          {m.sub && <div className="metric-sub num">{m.sub}</div>}
        </div>
      ))}
    </div>
  );
}

export function Panel({ title, extra, children }: { title?: ReactNode; extra?: ReactNode; children: ReactNode }) {
  return (
    <section className="panel">
      {(title || extra) && (
        <div className="panel-head">
          {title && <h3 className="panel-title">{title}</h3>}
          {extra && <div className="panel-extra">{extra}</div>}
        </div>
      )}
      {children}
    </section>
  );
}

export function Seg<T extends string>({
  items,
  value,
  onChange,
}: {
  items: { key: T; label: ReactNode }[];
  value: T | null;
  onChange: (k: T) => void;
}) {
  return (
    <div className="seg">
      {items.map((i) => (
        <button key={i.key} className={i.key === value ? "active" : ""} onClick={() => onChange(i.key)}>
          {i.label}
        </button>
      ))}
    </div>
  );
}

export function PageHead({ title, children }: { title: ReactNode; children?: ReactNode }) {
  return (
    <div className="page-head">
      <h1 className="page-title">{title}</h1>
      {children && <div className="controls">{children}</div>}
    </div>
  );
}
