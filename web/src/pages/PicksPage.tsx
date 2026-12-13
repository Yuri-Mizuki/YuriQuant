import { useMemo, useState } from "react";
import type { EChartsOption } from "echarts";
import { EChart } from "../components/EChart";
import { MetricStrip, Panel } from "../components/ui";
import { StrategyHeader, type StrategyMode } from "../components/StrategyHeader";
import type { OverviewData, PicksData } from "../types";
import type { MetricItem } from "../utils/metrics";
import { fmtNum, fmtPct } from "../utils/format";
import { ACCENT } from "../utils/colors";

interface Props {
  strategyKey: string;
  overview: OverviewData;
  picks: PicksData;
  hasAccount: boolean;
  dark: boolean;
  onMode: (m: StrategyMode) => void;
  onSelectStrategy?: (key: string) => void;
  onBack: () => void;
}

function statusBadgeClass(status: string): string {
  if (status.includes("持仓中")) return "badge active";
  if (status === "不可买" || status.includes("剔除")) return "badge event";
  if (status === "行业上限") return "badge etf";
  if (status === "目标池" || status === "选中") return "badge alpha";
  return "badge";
}

/** 策略详情 · 打分出榜：直接消费当前策略自己的模型打分、过滤规则与实盘持仓标记。 */
export function PicksPage({ strategyKey, overview, picks, hasAccount, dark, onMode, onSelectStrategy, onBack }: Props) {
  const card = overview.cards.find((c) => c.key === strategyKey);
  const stratPicks = picks.by_strategy?.[strategyKey];

  const [date, setDate] = useState(stratPicks?.dates[0] || "");
  const [query, setQuery] = useState("");
  const [onlyTradable, setOnlyTradable] = useState(true);
  const [onlyHeld, setOnlyHeld] = useState(false);

  const effDate = stratPicks && stratPicks.by_date[date] ? date : stratPicks?.dates[0] || "";
  const snap = stratPicks?.by_date[effDate];
  const kind = stratPicks?.kind || card?.kind || "alpha";

  const rows = useMemo(() => {
    const raw = snap?.rows || [];
    const q = query.trim().toLowerCase();
    return raw.filter((r) => {
      if (kind === "alpha" && onlyTradable && r.tradable === false) return false;
      if (onlyHeld && !r.held) return false;
      if (!q) return true;
      return (
        String(r.code || "").toLowerCase().includes(q) ||
        String(r.name || "").toLowerCase().includes(q) ||
        String(r.industry_l1 || r.category || "").toLowerCase().includes(q) ||
        String(r.status || "").toLowerCase().includes(q)
      );
    });
  }, [snap, query, onlyTradable, onlyHeld, kind]);

  const indOption = useMemo<EChartsOption>(() => {
    const inds = (snap?.industry_rank || []).slice(0, 15).reverse();
    return {
      tooltip: { trigger: "axis", valueFormatter: (v) => `${v}%` },
      grid: { left: 76, right: 20, top: 8, bottom: 24 },
      xAxis: { type: "value", axisLabel: { formatter: "{value}%" } },
      yAxis: { type: "category", data: inds.map((r) => String(r.industry || "")) },
      series: [
        {
          type: "bar",
          barMaxWidth: 14,
          data: inds.map((r) => Number(((Number(r.share) || 0) * 100).toFixed(2))),
          itemStyle: { color: ACCENT, borderRadius: [0, 4, 4, 0] },
        },
      ],
    };
  }, [snap]);

  const summaryItems = useMemo<MetricItem[]>(() => {
    const s = snap?.summary || {};
    if (kind === "etf") {
      return [
        { label: "候选排名", value: `${s.n_total ?? 0} 只` },
        { label: "本期选中", value: `${s.n_selected ?? 0} 只` },
        { label: "拥挤剔除", value: `${s.n_filtered ?? 0} 只` },
        { label: "当前持仓", value: `${s.n_held ?? 0} 只` },
      ];
    }
    if (kind === "event") {
      return [
        { label: "当前持仓", value: `${s.n_held ?? 0} 只` },
        { label: "近期触发记录", value: `${s.n_total ?? 0} 条` },
        { label: "固定持有期", value: `H=${s.hold_days ?? 20} 交易日` },
        { label: "信号源", value: "巨潮增持" },
      ];
    }
    return [
      { label: "可买股票池", value: `${s.n_tradable ?? 0} / ${s.n_total ?? 0}` },
      { label: "目标池 / 缓冲", value: `${s.n_entry ?? 0} / ${s.n_buffer ?? 0}` },
      { label: "当前实盘持仓", value: `${s.n_held ?? 0} 只` },
      { label: s.n_capped ? "行业上限拦截" : "覆盖行业", value: s.n_capped ? `${s.n_capped} 只` : `${s.n_industries ?? 0} 个` },
    ];
  }, [snap, kind]);

  return (
    <div>
      <StrategyHeader
        label={card?.label || stratPicks?.label || strategyKey}
        strategyKey={strategyKey}
        strategies={overview.cards.map((c) => ({ key: c.key, label: c.label }))}
        kind={card?.kind || kind}
        meta={stratPicks?.rule_summary || undefined}
        mode="picks"
        hasAccount={hasAccount}
        onMode={onMode}
        onSelectStrategy={onSelectStrategy}
        onBack={onBack}
      />

      {!stratPicks || !snap ? (
        <div className="empty">该策略暂无打分出榜数据，请先运行盘后流水线或站点数据导出。</div>
      ) : (
        <>
          <div className="controls" style={{ marginBottom: 12 }}>
            {stratPicks.dates.length > 1 && (
              <select className="select num" value={effDate} onChange={(e) => setDate(e.target.value)}>
                {stratPicks.dates.map((d) => (
                  <option key={d} value={d}>日期 {d}</option>
                ))}
              </select>
            )}
            {stratPicks.dates.length === 1 && (
              <span className="meta num">信号日期 {effDate}</span>
            )}
            {stratPicks.signal_key && (
              <span className="meta">信号源：{stratPicks.signal_key}</span>
            )}
          </div>

          <MetricStrip items={summaryItems} cols={4} />

          <Panel
            title={kind === "etf" ? "ETF 动量打分排名" : kind === "event" ? "近期增持触发与持仓" : "模型打分排名"}
            extra={<span className="num">显示 {rows.length} 条</span>}
          >
            <div className="controls" style={{ marginBottom: 12 }}>
              <input
                className="input"
                placeholder={kind === "etf" ? "搜索代码 / 名称 / 类别 / 状态" : "搜索代码 / 名称 / 行业 / 状态"}
                value={query}
                onChange={(e) => setQuery(e.target.value)}
                style={{ width: 260 }}
              />
              {kind === "alpha" && (
                <label className="check">
                  <input type="checkbox" checked={onlyTradable} onChange={(e) => setOnlyTradable(e.target.checked)} />
                  仅可交易
                </label>
              )}
              <label className="check">
                <input type="checkbox" checked={onlyHeld} onChange={(e) => setOnlyHeld(e.target.checked)} />
                仅现持仓
              </label>
            </div>

            <div className="table-wrap" style={{ maxHeight: 540, overflowY: "auto" }}>
              {kind === "etf" ? (
                <table className="dt">
                  <thead>
                    <tr>
                      <th>#</th>
                      <th>代码</th>
                      <th>名称</th>
                      <th>类别</th>
                      <th className="right">12-1M 动量</th>
                      <th className="right">拥挤分位</th>
                      <th className="right">20日溢价</th>
                      <th>状态</th>
                    </tr>
                  </thead>
                  <tbody>
                    {rows.map((r, i) => (
                      <tr key={i}>
                        <td className="num muted">{String(r.rank ?? i + 1)}</td>
                        <td className="num">{String(r.code ?? "")}</td>
                        <td style={{ fontWeight: 600 }}>{String(r.name ?? "")}</td>
                        <td className="muted">{String(r.category ?? "")}</td>
                        <td className="right num">{String(r.mom12_1 ?? "—")}</td>
                        <td className="right num">{String(r.crowd_pct ?? "—")}</td>
                        <td className="right num">{String(r.prem20 ?? "—")}</td>
                        <td>
                          <span className={statusBadgeClass(String(r.status || ""))}>
                            {String(r.status || "候选")}
                          </span>
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              ) : kind === "event" ? (
                <table className="dt">
                  <thead>
                    <tr>
                      <th>触发日</th>
                      <th>代码</th>
                      <th>名称</th>
                      <th className="right">增持强度</th>
                      <th className="right">参考价</th>
                      <th>预计卖出日</th>
                      <th>状态</th>
                    </tr>
                  </thead>
                  <tbody>
                    {rows.map((r, i) => (
                      <tr key={i}>
                        <td className="num">{String(r.date ?? "")}</td>
                        <td className="num">{String(r.code ?? "")}</td>
                        <td style={{ fontWeight: 600 }}>{String(r.name ?? "")}</td>
                        <td className="right num">{fmtNum(r.strength, 3)}</td>
                        <td className="right num">{fmtNum(r.px_ref, 2)}</td>
                        <td className="num muted">{String(r.sell_date ?? "—")}</td>
                        <td>
                          <span className={statusBadgeClass(String(r.status || ""))}>
                            {String(r.status || "已触发")}
                          </span>
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              ) : (
                <table className="dt">
                  <thead>
                    <tr>
                      <th>#</th>
                      <th>代码</th>
                      <th>名称</th>
                      <th>行业</th>
                      <th className="right">打分</th>
                      <th className="right">分位</th>
                      <th>状态</th>
                    </tr>
                  </thead>
                  <tbody>
                    {rows.map((r, i) => (
                      <tr key={i}>
                        <td className="num muted">{String(r.rank ?? i + 1)}</td>
                        <td className="num">{String(r.code ?? "")}</td>
                        <td style={{ fontWeight: 600 }}>{String(r.name ?? "")}</td>
                        <td className="muted">{String(r.industry_l1 ?? "")}</td>
                        <td className="right num">{fmtNum(r.score, 4)}</td>
                        <td className="right num">{fmtPct(r.pct_rank, 1)}</td>
                        <td>
                          <span className={statusBadgeClass(String(r.status || ""))}>
                            {String(r.status || "候补")}
                          </span>
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              )}
            </div>
          </Panel>

          {(snap.industry_rank || []).length > 0 && (
            <Panel
              title={kind === "etf" ? "类别分布" : "行业分布"}
              extra={kind === "etf" ? "候选池类别占比" : "目标/缓冲池 Top 15 行业占比"}
            >
              <EChart option={indOption} height={320} dark={dark} />
            </Panel>
          )}
        </>
      )}
    </div>
  );
}
