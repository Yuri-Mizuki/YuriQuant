import { useEffect, useRef } from "react";
import * as echarts from "echarts";

interface Props {
  option: echarts.EChartsOption;
  height?: number;
  dark?: boolean;
}

export function EChart({ option, height = 340, dark = false }: Props) {
  const ref = useRef<HTMLDivElement>(null);
  const instRef = useRef<echarts.ECharts | null>(null);

  useEffect(() => {
    const el = ref.current;
    if (!el) return;
    if (instRef.current) {
      instRef.current.dispose();
    }
    const chart = echarts.init(el, dark ? "dark" : undefined, { renderer: "canvas" });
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
    const chart = instRef.current;
    if (!chart) return;
    chart.setOption(
      {
        backgroundColor: "transparent",
        ...option,
      },
      { notMerge: true },
    );
  }, [option, dark]);

  return <div ref={ref} style={{ width: "100%", height }} />;
}
