import { useMemo, useState } from "react";
import type { EChartsOption } from "echarts";
import { EChart } from "../components/EChart";
import { MetricStrip, PageHead, Panel, Seg } from "../components/ui";
import type { PicksData } from "../types";
import type { MetricItem } from "../utils/metrics";
import { fmtNum, fmtPct } from "../utils/format";
import { ACCENT } from "../utils/colors";

interface Props {
  picks: PicksData;
  dark: boolean;
}

const SHORT_TRACK: Record<string, string> = {
  defv: "广度 · Breadth",
  solo_f50: "集中 · K8 / K15",
};

export function PicksPage({ picks, dark }: Props) {
  const [trackKey, setTrackKey] = useState(picks.tracks[0]?.key || "");
  const track = picks.tracks.find((t) => t.key === trackKey) || picks.tracks[0];
  const [date, setDate] = useState(track?.dates[0] || "");
  const [query, setQuery] = useState("");
  const [onlyTradable, setOnlyTradable] = useState(true);

  const effDate = track && track.by_date[date] ? date : track?.dates[0] || "";
  const snap = track?.by_date[effDate];

  const rows = useMemo(() => {
    const raw = snap?.picks || [];
    const q = query.trim().toLowerCase();
    return raw.filter((r) => {
      if (onlyTradable && r.tradable === false) return false;
      if (!q) return true;
      return (
        String(r.code || "").toLowerCase().includes(q) ||
        String(r.name || "").toLowerCase().includes(q) ||
        String(r.industry_l1 || "").toLowerCase().includes(q)
      );
    });
  }, [snap, query, onlyTradable]);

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
          data: inds.map((r) => Number(((Number(r.top_frac_share) || 0) * 100).toFixed(2))),
          itemStyle: { color: ACCENT, borderRadius: [0, 4, 4, 0] },
        },
      ],
    };
  }, [snap]);

  const summaryItems = useMemo<MetricItem[]>(() => {
    const all = snap?.picks || [];
    const tradable = all.filter((r) => r.tradable !== false).length;
    const inPool = all.filter((r) => r.tradable !== false && r.buffer_hold).length;
    const inds = new Set(all.map((r) => String(r.industry_l1 || "")).filter(Boolean)).size;
    return [
      { label: "出榜总数", value: `${all.length} 只` },
      { label: "可交易", value: `${tradable} 只` },
      { label: "缓冲区在池", value: `${inPool} 只` },
      { label: "覆盖行业", value: `${inds} 个` },
    ];
  }, [snap]);

  if (!track) return <div className="empty">暂无出榜数据</div>;

  return (
    <div>
      <PageHead title="本期出榜">
        {picks.tracks.length > 1 && (
          <Seg
            items={picks.tracks.map((t) => ({ key: t.key, label: SHORT_TRACK[t.key] || t.label }))}
            value={track.key}
            onChange={(k) => {
              const next = picks.tracks.find((t) => t.key === k);
              setTrackKey(k);
              setDate(next?.dates[0] || "");
            }}
          />
        )}
        <select className="select num" value={effDate} onChange={(e) => setDate(e.target.value)}>
          {track.dates.map((d) => (
            <option key={d} value={d}>{d}</option>
          ))}
        </select>
      </PageHead>

      <MetricStrip items={summaryItems} cols={4} />

      <Panel title="个股排名" extra={<span className="num">显示 {rows.length} 只</span>}>
        <div className="controls" style={{ marginBottom: 12 }}>
          <input
            className="input"
            placeholder="搜索代码 / 名称 / 行业"
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            style={{ width: 260 }}
          />
          <label className="check">
            <input type="checkbox" checked={onlyTradable} onChange={(e) => setOnlyTradable(e.target.checked)} />
            仅可交易
          </label>
        </div>
        <div className="table-wrap" style={{ maxHeight: 520, overflowY: "auto" }}>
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
                    {r.tradable === false ? (
                      <span className="badge event">{String(r.flag || "不可买")}</span>
                    ) : r.buffer_hold ? (
                      <span className="badge active">在池</span>
                    ) : (
                      <span className="badge">候选</span>
                    )}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </Panel>

      <Panel title="行业分布" extra="Top 15 行业占比">
        <EChart option={indOption} height={320} dark={dark} />
      </Panel>
    </div>
  );
}
