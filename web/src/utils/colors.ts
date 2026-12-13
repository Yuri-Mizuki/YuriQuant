export const UP = "#e5484d";
export const DOWN = "#30a46c";
export const ACCENT = "#3e63dd";
export const MUTED = "#a0a7b4";
export const WARN = "#f5a524";
export const PALETTE = ["#3e63dd", "#e5484d", "#30a46c", "#f5a524", "#8e4ec6", "#12a594", "#a0a7b4"];

export function chartColors(dark: boolean) {
  return dark
    ? {
        up: "#ff6369",
        down: "#3dd68c",
        accent: "#6e8bff",
        muted: "#9ba1ad",
        warn: "#ffb224",
        upArea: "rgba(255,99,105,0.10)",
        downArea: "rgba(61,214,140,0.18)",
      }
    : {
        up: UP,
        down: DOWN,
        accent: ACCENT,
        muted: MUTED,
        warn: WARN,
        upArea: "rgba(229,72,77,0.06)",
        downArea: "rgba(48,164,108,0.16)",
      };
}
