import { useEffect, useRef } from "react";
import * as echarts from "echarts";
import { PALETTE } from "../utils/colors";

interface Props {
  option: echarts.EChartsOption;
  height?: number;
  dark?: boolean;
}

function theme(dark: boolean) {
  const text = dark ? "#9ba1ad" : "#6b7280";
  const line = dark ? "#2a2f3a" : "#eceef2";
  const axis = {
    axisLine: { show: false },
    axisTick: { show: false },
    axisLabel: { color: text, fontSize: 11 },
    splitLine: { lineStyle: { color: line, type: "dashed" as const } },
    nameTextStyle: { color: text, fontSize: 11 },
  };
  return {
    color: PALETTE,
    backgroundColor: "transparent",
    textStyle: { fontFamily: "Inter, -apple-system, 'PingFang SC', 'Microsoft YaHei', sans-serif" },
    legend: { textStyle: { color: text, fontSize: 11 }, icon: "roundRect" },
    tooltip: {
      backgroundColor: dark ? "#1b1f27" : "#ffffff",
      borderColor: dark ? "#2a2f3a" : "#eceef2",
      borderWidth: 1,
      textStyle: { color: dark ? "#e6e8eb" : "#111827", fontSize: 12 },
      extraCssText: "box-shadow:0 8px 24px rgba(0,0,0,.08);border-radius:8px;font-variant-numeric:tabular-nums;",
    },
    categoryAxis: { ...axis, axisLine: { show: true, lineStyle: { color: line } }, splitLine: { show: false } },
    valueAxis: axis,
    dataZoom: {
      brushSelect: false,
      borderColor: "transparent",
      backgroundColor: dark ? "#1b1f27" : "#f5f6f8",
      fillerColor: dark ? "rgba(62,99,221,.18)" : "rgba(62,99,221,.10)",
      handleStyle: { color: "#3e63dd", borderColor: "#3e63dd" },
      dataBackground: { lineStyle: { color: text, opacity: 0.4 }, areaStyle: { opacity: 0 } },
      textStyle: { color: text },
    },
  };
}

echarts.registerTheme("yq-light", theme(false));
echarts.registerTheme("yq-dark", theme(true));

export function EChart({ option, height = 320, dark = false }: Props) {
  const ref = useRef<HTMLDivElement>(null);
  const instRef = useRef<echarts.ECharts | null>(null);

  useEffect(() => {
    const el = ref.current;
    if (!el) return;
    const chart = echarts.init(el, dark ? "yq-dark" : "yq-light", { renderer: "canvas" });
    instRef.current = chart;
    const ro = new ResizeObserver(() => chart.resize());
    ro.observe(el);
    return () => {
      ro.disconnect();
      chart.dispose();
      instRef.current = null;
    };
  }, [dark]);

  useEffect(() => {
    instRef.current?.setOption(option, { notMerge: true });
  }, [option, dark]);

  return <div ref={ref} style={{ width: "100%", height }} />;
}
