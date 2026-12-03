export function fmtPct(v: unknown, digits = 2): string {
  if (typeof v !== "number" || Number.isNaN(v)) return "—";
  return `${(v * 100).toFixed(digits)}%`;
}

export function fmtSignedPct(v: unknown, digits = 2): string {
  if (typeof v !== "number" || Number.isNaN(v)) return "—";
  const sign = v > 0 ? "+" : "";
  return `${sign}${(v * 100).toFixed(digits)}%`;
}

export function fmtNum(v: unknown, digits = 2): string {
  if (typeof v !== "number" || Number.isNaN(v)) return "—";
  return v.toFixed(digits);
}

export function fmtMoney(v: unknown): string {
  if (typeof v !== "number" || Number.isNaN(v)) return "—";
  if (Math.abs(v) >= 1e6) return `${(v / 1e4).toFixed(1)} 万`;
  return v.toLocaleString("zh-CN", { maximumFractionDigits: 0 });
}

export function signClass(v: unknown): string {
  if (typeof v !== "number" || Number.isNaN(v) || v === 0) return "";
  return v > 0 ? "up" : "down";
}

export function kindLabel(kind: string): string {
  if (kind === "alpha") return "股票多因子";
  if (kind === "etf") return "ETF 轮动";
  if (kind === "event") return "事件驱动";
  return kind;
}
