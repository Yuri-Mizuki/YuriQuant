import { useMemo, useState } from "react";
import type { EChartsOption } from "echarts";
import { EChart } from "../components/EChart";
import type { PicksData } from "../types";
import { fmtNum, fmtPct } from "../utils/format";

interface Props {
  picks: PicksData;
  dark: boolean;
}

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
      tooltip: { trigger: "axis" },
      grid: { left: 82, right: 24, top: 10, bottom: 26 },
      xAxis: { type: "value", axisLabel: { formatter: "{value}%" } },
      yAxis: { type: "category", data: inds.map((r) => String(r.industry || "")) },
      series: [
        {
          name: "Top 分位占比",
          type: "bar",
          data: inds.map((r) => Number(((Number(r.top_frac_share) || 0) * 100).toFixed(2))),
          itemStyle: { color: "#2563eb", borderRadius: [0, 4, 4, 0] },
        },
      ],
    };
  }, [snap]);

  if (!track) {
    return (
      <div className="panel">
        <p className="muted">暂无出榜数据。</p>
      </div>
    );
  }

  return (
    <div>
      <div className="page-head">
        <div>
          <h1 className="page-title">本期出榜</h1>
          <p className="page-sub">全 A 每日模型推理排名、可交易过滤与申万一级行业热度</p>
        </div>
        <div className="controls">
          {picks.tracks.map((t) => (
            <button
              key={t.key}
              className={`btn ${t.key === track.key ? "active" : ""}`}
              onClick={() => {
                setTrackKey(t.key);
                setDate(t.dates[0] || "");
              }}
            >
              {t.label}
            </button>
          ))}
          <select className="select num" value={effDate} onChange={(e) => setDate(e.target.value)}>
            {track.dates.map((d) => (
              <option key={d} value={d}>
                {d}
              </option>
            ))}
          </select>
        </div>
      </div>

      <div className="grid-2">
        <div className="panel">
          <div className="panel-head">
            <h2 className="panel-title">申万一级行业 Top 分位占比（前 15）</h2>
          </div>
          <EChart option={indOption} height={360} dark={dark} />
        </div>

        <div className="panel">
          <div className="panel-head">
            <h2 className="panel-title">出榜筛选</h2>
            <span className="muted" style={{ fontSize: 12 }}>
              显示 {rows.length} / {snap?.picks.length || 0} 条（前 120 名）
            </span>
          </div>
          <div className="controls" style={{ marginBottom: 12 }}>
            <input
              className="input"
              placeholder="搜代码 / 股票名 / 行业..."
              value={query}
              onChange={(e) => setQuery(e.target.value)}
              style={{ flex: 1, minWidth: 180 }}
            />
            <label style={{ display: "inline-flex", alignItems: "center", gap: 6, fontSize: 12.5 }}>
              <input
                type="checkbox"
                checked={onlyTradable}
                onChange={(e) => setOnlyTradable(e.target.checked)}
              />
              仅看可交易
            </label>
          </div>
          <div className="table-wrap" style={{ maxHeight: 315, overflowY: "auto" }}>
            <table className="dt">
              <thead>
                <tr>
                  <th>排名</th>
                  <th>代码</th>
                  <th>名称</th>
                  <th>一级行业</th>
                  <th className="right">打分</th>
                  <th className="right">分位</th>
                  <th>状态</th>
                </tr>
              </thead>
              <tbody>
                {rows.map((r, i) => (
                  <tr key={i}>
                    <td className="num muted">#{String(r.rank ?? i + 1)}</td>
                    <td className="num">{String(r.code ?? "")}</td>
                    <td style={{ fontWeight: 600 }}>{String(r.name ?? "")}</td>
                    <td>{String(r.industry_l1 ?? "")}</td>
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
        </div>
      </div>
    </div>
  );
}
