import { useMemo, useState } from "react";
import type { EChartsOption } from "echarts";
import { ArrowLeft } from "lucide-react";
import { EChart } from "../components/EChart";
import type { OverviewData, StrategiesData } from "../types";
import { fmtMoney, fmtNum, fmtPct, fmtSignedPct, signClass } from "../utils/format";

interface Props {
  selectedKey: string;
  overview: OverviewData;
  strategies: StrategiesData;
  dark: boolean;
  onSelectStrategy: (key: string) => void;
  onBack: () => void;
}

type RangeKey = "all" | "5y" | "3y" | "1y";

export function StrategyDetailPage({
  selectedKey,
  overview,
  strategies,
  dark,
  onSelectStrategy,
  onBack,
}: Props) {
  const [range, setRange] = useState<RangeKey>("all");
  const card = overview.cards.find((c) => c.key === selectedKey) || overview.cards[0];
  const tier = strategies.tiers[selectedKey];

  const sliced = useMemo(() => {
    let dates: string[] = [];
    let navs: (number | null)[] = [];
    let dds: (number | null)[] = [];
    if (tier) {
      dates = strategies.nav.dates || [];
      navs = strategies.nav.series?.[selectedKey] || [];
      dds = strategies.drawdown.series?.[selectedKey] || [];
    } else if (selectedKey === "etf_monthly" && strategies.etf.nav) {
      dates = strategies.etf.nav.dates || [];
      navs = strategies.etf.nav.values || [];
      dds = strategies.etf.nav.dd || [];
    } else if (selectedKey === "inc_pure" && strategies.inc_pure.nav) {
      dates = strategies.inc_pure.nav.dates || [];
      navs = strategies.inc_pure.nav.values || [];
      dds = strategies.inc_pure.nav.dd || [];
    }
    if (!dates.length || !navs.length) return { dates: [], navs: [], dds: [] };
    const n = dates.length;
    const take = range === "1y" ? 252 : range === "3y" ? 756 : range === "5y" ? 1260 : n;
    const start = Math.max(0, n - take);
    const base = navs[start] || 1;
    return {
      dates: dates.slice(start),
      navs: navs.slice(start).map((v) => (v != null && base ? Number((v / base).toFixed(4)) : null)),
      dds: dds.slice(start).map((v) => (v != null ? Number((v * 100).toFixed(2)) : null)),
    };
  }, [strategies, selectedKey, range, tier]);

  const navDdOption = useMemo<EChartsOption>(
    () => ({
      tooltip: { trigger: "axis", axisPointer: { type: "cross" } },
      axisPointer: { link: [{ xAxisIndex: "all" }] },
      grid: [
        { left: 58, right: 36, top: 34, height: "52%" },
        { left: 58, right: 36, top: "73%", height: "19%" },
      ],
      xAxis: [
        { type: "category", data: sliced.dates, boundaryGap: false, axisLabel: { show: false } },
        { type: "category", data: sliced.dates, boundaryGap: false, gridIndex: 1 },
      ],
      yAxis: [
        { type: "value", scale: true, name: "归一化净值" },
        { type: "value", gridIndex: 1, name: "回撤%", max: 0 },
      ],
      series: [
        {
          name: selectedKey,
          type: "line",
          data: sliced.navs,
          showSymbol: false,
          lineStyle: { width: 2, color: "#dc2626" },
          itemStyle: { color: "#dc2626" },
        },
        {
          name: "回撤%",
          type: "line",
          xAxisIndex: 1,
          yAxisIndex: 1,
          data: sliced.dds,
          showSymbol: false,
          lineStyle: { width: 1.2, color: "#16a34a" },
          areaStyle: { color: "rgba(22, 163, 74, 0.18)" },
        },
      ],
    }),
    [sliced, selectedKey],
  );

  const yearlyOption = useMemo<EChartsOption>(() => {
    const yrMap = tier
      ? tier.yearly
      : selectedKey === "etf_monthly"
        ? strategies.etf.yearly
        : strategies.inc_pure.yearly;
    const entries = Object.entries(yrMap || {}).sort(([a], [b]) => a.localeCompare(b));
    return {
      tooltip: { trigger: "axis", valueFormatter: (v) => `${Number(v).toFixed(2)}%` },
      grid: { left: 48, right: 16, top: 20, bottom: 28 },
      xAxis: { type: "category", data: entries.map(([y]) => y) },
      yAxis: { type: "value", axisLabel: { formatter: "{value}%" } },
      series: [
        {
          type: "bar",
          barMaxWidth: 38,
          data: entries.map(([, v]) => ({
            value: Number((v * 100).toFixed(2)),
            itemStyle: { color: v >= 0 ? "#dc2626" : "#16a34a", borderRadius: [4, 4, 0, 0] },
          })),
        },
      ],
    };
  }, [tier, selectedKey, strategies]);

  return (
    <div>
      <div className="page-head">
        <div>
          <div style={{ display: "flex", alignItems: "center", gap: 10 }}>
            <button className="btn btn-ghost" onClick={onBack}>
              <ArrowLeft size={15} /> 总览
            </button>
            <h1 className="page-title">{card?.label || selectedKey}</h1>
          </div>
          <p className="page-sub">生产命令：<code>{card?.runner}</code></p>
        </div>
        <div className="controls">
          {overview.cards.map((c) => (
            <button
              key={c.key}
              className={`btn ${c.key === selectedKey ? "active" : ""}`}
              onClick={() => onSelectStrategy(c.key)}
            >
              {c.key}
            </button>
          ))}
        </div>
      </div>

      {tier ? (
        <>
          <div className="banner">
            <strong>口径声明：</strong>信号 <code>{tier.signal_key}</code> · 策略 <code>{tier.strategy}</code> ·
            Overlay <code>{tier.overlay || "无"}</code> · 初始资金 {fmtMoney(tier.capital)} · 窗口 {tier.window}
          </div>

          <div className="grid-kpi">
            <div className="kpi-box">
              <div className="kpi-label">年化收益</div>
              <div className={`kpi-val num ${signClass(tier.ann)}`}>{fmtPct(tier.ann)}</div>
            </div>
            <div className="kpi-box">
              <div className="kpi-label">Sharpe（几何）</div>
              <div className="kpi-val num">{fmtNum(tier.sharpe)}</div>
            </div>
            <div className="kpi-box">
              <div className="kpi-label">最大回撤</div>
              <div className="kpi-val num down">{fmtPct(Math.abs(tier.max_dd || 0))}</div>
            </div>
            <div className="kpi-box">
              <div className="kpi-label">Calmar</div>
              <div className="kpi-val num">{fmtNum(tier.calmar)}</div>
            </div>
            <div className="kpi-box">
              <div className="kpi-label">年化换手</div>
              <div className="kpi-val num">{fmtPct(tier.turnover, 1)}</div>
            </div>
            <div className="kpi-box">
              <div className="kpi-label">平均持股数</div>
              <div className="kpi-val num">{fmtNum(tier.nhold_mean, 1)}</div>
            </div>
          </div>

          <div className="panel">
            <div className="panel-head">
              <h2 className="panel-title">净值曲线 & 同步回撤</h2>
              <div className="controls">
                {(["all", "5y", "3y", "1y"] as RangeKey[]).map((r) => (
                  <button key={r} className={`btn ${range === r ? "active" : ""}`} onClick={() => setRange(r)}>
                    {r === "all" ? "全部" : r.toUpperCase()}
                  </button>
                ))}
              </div>
            </div>
            <EChart option={navDdOption} height={420} dark={dark} />
          </div>

          <div className="panel">
            <div className="panel-head">
              <h2 className="panel-title">分年度收益柱状图</h2>
            </div>
            <EChart option={yearlyOption} height={260} dark={dark} />
          </div>
        </>
      ) : selectedKey === "etf_monthly" ? (
        <>
          <div className="banner">{strategies.etf.metrics.note}</div>
          <div className="grid-kpi">
            <div className="kpi-box">
              <div className="kpi-label">5 相位均值年化</div>
              <div className="kpi-val num up">{fmtPct(strategies.etf.metrics.ann)}</div>
            </div>
            <div className="kpi-box">
              <div className="kpi-label">Sharpe</div>
              <div className="kpi-val num">{fmtNum(strategies.etf.metrics.sharpe)}</div>
            </div>
            <div className="kpi-box">
              <div className="kpi-label">最大回撤</div>
              <div className="kpi-val num down">{fmtPct(strategies.etf.metrics.max_dd)}</div>
            </div>
            <div className="kpi-box">
              <div className="kpi-label">最新信号日</div>
              <div className="kpi-val num">{String(strategies.etf.meta.signal_date || "—")}</div>
            </div>
          </div>
          {sliced.dates.length > 0 && (
            <div className="panel">
              <div className="panel-head">
                <h2 className="panel-title">净值曲线 & 同步回撤</h2>
                <div className="controls">
                  {(["all", "5y", "3y", "1y"] as RangeKey[]).map((r) => (
                    <button key={r} className={`btn ${range === r ? "active" : ""}`} onClick={() => setRange(r)}>
                      {r === "all" ? "全部" : r.toUpperCase()}
                    </button>
                  ))}
                </div>
              </div>
              <EChart option={navDdOption} height={400} dark={dark} />
            </div>
          )}
          {Object.keys(strategies.etf.yearly || {}).length > 0 && (
            <div className="panel">
              <div className="panel-head"><h2 className="panel-title">分年度收益柱状图</h2></div>
              <EChart option={yearlyOption} height={240} dark={dark} />
            </div>
          )}
          <div className="panel">
            <div className="panel-head">
              <h2 className="panel-title">当期 ETF 信号板</h2>
            </div>
            <div className="table-wrap">
              <table className="dt">
                <thead>
                  <tr>
                    <th>代码</th>
                    <th>名称</th>
                    <th>类别</th>
                    <th className="right">权重</th>
                    <th className="right">目标额(万)</th>
                    <th className="right">拥挤分位</th>
                    <th className="right">折溢价</th>
                    <th>状态</th>
                  </tr>
                </thead>
                <tbody>
                  {strategies.etf.signals.map((r, i) => (
                    <tr key={i}>
                      <td className="num">{String(r.code ?? "")}</td>
                      <td style={{ fontWeight: 600 }}>{String(r.name ?? "")}</td>
                      <td>{String(r.category ?? "")}</td>
                      <td className="right num">{String(r.weight ?? "")}</td>
                      <td className="right num">{String(r.amount_wan ?? "")}</td>
                      <td className="right num">{String(r.crowd_pct ?? "")}</td>
                      <td className="right num">{String(r.prem20 ?? "")}</td>
                      <td>
                        <span className="badge active">{String(r.flag ?? "OK")}</span>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        </>
      ) : (
        <>
          <div className="banner">{strategies.inc_pure.metrics.note}</div>
          <div className="grid-kpi">
            <div className="kpi-box">
              <div className="kpi-label">扣费净超额</div>
              <div className="kpi-val num up">{fmtSignedPct(strategies.inc_pure.metrics.ann_excess_net)}</div>
            </div>
            <div className="kpi-box">
              <div className="kpi-label">毛超额</div>
              <div className="kpi-val num up">{fmtSignedPct(strategies.inc_pure.metrics.ann_excess_gross)}</div>
            </div>
            <div className="kpi-box">
              <div className="kpi-label">t 统计量</div>
              <div className="kpi-val num">{fmtNum(strategies.inc_pure.metrics.t_stat)}</div>
            </div>
            <div className="kpi-box">
              <div className="kpi-label">持有周期</div>
              <div className="kpi-val num">{strategies.inc_pure.metrics.hold_days ?? 20} 交易日</div>
            </div>
          </div>
          {sliced.dates.length > 0 && (
            <div className="panel">
              <div className="panel-head">
                <h2 className="panel-title">净值曲线 & 同步回撤</h2>
                <div className="controls">
                  {(["all", "5y", "3y", "1y"] as RangeKey[]).map((r) => (
                    <button key={r} className={`btn ${range === r ? "active" : ""}`} onClick={() => setRange(r)}>
                      {r === "all" ? "全部" : r.toUpperCase()}
                    </button>
                  ))}
                </div>
              </div>
              <EChart option={navDdOption} height={400} dark={dark} />
            </div>
          )}
          {Object.keys(strategies.inc_pure.yearly || {}).length > 0 && (
            <div className="panel">
              <div className="panel-head"><h2 className="panel-title">分年度收益柱状图</h2></div>
              <EChart option={yearlyOption} height={240} dark={dark} />
            </div>
          )}
        </>
      )}
    </div>
  );
}
