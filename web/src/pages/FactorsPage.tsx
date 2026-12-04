import { useEffect, useMemo, useState } from "react";
import type { EChartsOption } from "echarts";
import { X } from "lucide-react";
import { EChart } from "../components/EChart";
import { Kpi, PageHead, Panel, Seg } from "../components/ui";
import type { FactorDetailData, FactorRow, FactorsSummaryData } from "../types";
import { fmtNum, fmtPct, fmtSignedPct, signClass } from "../utils/format";
import { DOWN, UP } from "../utils/colors";

interface Props {
  data: FactorsSummaryData | null;
  dark: boolean;
}

type WinKey = "all" | "5y" | "3y" | "1y";

const WINS: { key: WinKey; label: string }[] = [
  { key: "all", label: "全部" },
  { key: "5y", label: "5Y" },
  { key: "3y", label: "3Y" },
  { key: "1y", label: "1Y" },
];

export function FactorsPage({ data, dark }: Props) {
  const [win, setWin] = useState<WinKey>("all");
  const [family, setFamily] = useState("ALL");
  const [query, setQuery] = useState("");
  const [sortCol, setSortCol] = useState<string>("ic_ir");
  const [sortAsc, setSortAsc] = useState(false);
  const [page, setPage] = useState(0);
  const [selected, setSelected] = useState<FactorRow | null>(null);
  const [detail, setDetail] = useState<FactorDetailData | null>(null);
  const [loadingDetail, setLoadingDetail] = useState(false);

  const PAGE_SIZE = 50;

  useEffect(() => {
    if (!selected) {
      setDetail(null);
      return;
    }
    let alive = true;
    setLoadingDetail(true);
    fetch(`/data/factors/${encodeURIComponent(selected.name)}.json`)
      .then((r) => (r.ok ? r.json() : null))
      .then((d) => {
        if (alive) setDetail(d);
      })
      .catch(() => {
        if (alive) setDetail(null);
      })
      .finally(() => {
        if (alive) setLoadingDetail(false);
      });
    return () => {
      alive = false;
    };
  }, [selected]);

  const metricKey = (col: string) => {
    if (col === "ic_mean") return `ic_${win}_ic_mean`;
    if (col === "ic_ir") return `ic_${win}_ic_ir`;
    if (col === "ic_t") return `ic_${win}_ic_t`;
    if (col === "q5_ann") return `q5_net_${win}_ann`;
    if (col === "q1_ann") return `q1_net_${win}_ann`;
    if (col === "q5_sharpe") return `q5_net_${win}_sharpe`;
    return col;
  };

  const filtered = useMemo(() => {
    if (!data) return [];
    const q = query.trim().toLowerCase();
    const list = data.factors.filter((f) => {
      if (family !== "ALL" && (f.family || "其他") !== family) return false;
      if (!q) return true;
      return (
        f.name.toLowerCase().includes(q) ||
        String(f.label || "").toLowerCase().includes(q) ||
        String(f.formula || "").toLowerCase().includes(q)
      );
    });
    const k = metricKey(sortCol);
    return [...list].sort((a, b) => {
      const av = a[k];
      const bv = b[k];
      const an = typeof av === "number" ? av : -Infinity;
      const bn = typeof bv === "number" ? bv : -Infinity;
      return sortAsc ? an - bn : bn - an;
    });
  }, [data, family, query, sortCol, sortAsc, win]);

  const pageRows = filtered.slice(page * PAGE_SIZE, (page + 1) * PAGE_SIZE);
  const totalPages = Math.max(1, Math.ceil(filtered.length / PAGE_SIZE));

  const onSort = (col: string) => {
    if (sortCol === col) setSortAsc(!sortAsc);
    else {
      setSortCol(col);
      setSortAsc(false);
    }
    setPage(0);
  };

  const navOption = useMemo<EChartsOption>(() => {
    const c = detail?.curves;
    return {
      tooltip: { trigger: "axis" },
      legend: { top: 0, right: 0, itemWidth: 12, itemHeight: 2 },
      grid: { left: 44, right: 14, top: 28, bottom: 26 },
      xAxis: { type: "category", data: c?.dates || [], boundaryGap: false },
      yAxis: { type: "value", scale: true },
      series: [
        { name: "Q5", type: "line", data: c?.q5_net || [], showSymbol: false, lineStyle: { color: UP, width: 1.8 }, itemStyle: { color: UP } },
        { name: "Q1", type: "line", data: c?.q1_net || [], showSymbol: false, lineStyle: { color: DOWN, width: 1.8 }, itemStyle: { color: DOWN } },
      ],
    };
  }, [detail]);

  const icOption = useMemo<EChartsOption>(() => {
    const m = detail?.monthly_ic;
    const vals = m?.ic || [];
    return {
      tooltip: { trigger: "axis" },
      grid: { left: 44, right: 14, top: 14, bottom: 26 },
      xAxis: { type: "category", data: m?.months || [] },
      yAxis: { type: "value" },
      series: [
        {
          type: "bar",
          data: vals.map((v) => ({
            value: v != null ? Number(v.toFixed(4)) : null,
            itemStyle: { color: (v || 0) >= 0 ? UP : DOWN },
          })),
        },
      ],
    };
  }, [detail]);

  const indIcOption = useMemo<EChartsOption>(() => {
    const entries = Object.entries(detail?.industry_ic || {})
      .filter(([, v]) => typeof v === "number")
      .sort((a, b) => (a[1] as number) - (b[1] as number));
    return {
      tooltip: { trigger: "axis" },
      grid: { left: 72, right: 14, top: 8, bottom: 22 },
      xAxis: { type: "value" },
      yAxis: { type: "category", data: entries.map(([k]) => k) },
      series: [
        {
          type: "bar",
          barMaxWidth: 12,
          data: entries.map(([, v]) => ({
            value: Number((v as number).toFixed(4)),
            itemStyle: { color: (v as number) >= 0 ? UP : DOWN, borderRadius: 2 },
          })),
        },
      ],
    };
  }, [detail]);

  if (!data) return <div className="empty">加载中…</div>;

  const arrow = (c: string) => (sortCol === c ? (sortAsc ? " ↑" : " ↓") : "");

  return (
    <div>
      <PageHead title="因子看板">
        <span className="meta num">{filtered.length} / {data.meta.n_cached}</span>
        <Seg
          items={WINS}
          value={win}
          onChange={(w) => {
            setWin(w);
            setPage(0);
          }}
        />
      </PageHead>

      <Panel>
        <div className="controls" style={{ marginBottom: 12 }}>
          <input
            className="input"
            placeholder="搜索名称 / 标签 / 公式"
            value={query}
            onChange={(e) => {
              setQuery(e.target.value);
              setPage(0);
            }}
            style={{ width: 260 }}
          />
        </div>

        <div className="chip-row">
          <button
            className={`chip ${family === "ALL" ? "active" : ""}`}
            onClick={() => {
              setFamily("ALL");
              setPage(0);
            }}
          >
            全部
          </button>
          {data.families.map((fam) => (
            <button
              key={fam}
              className={`chip ${family === fam ? "active" : ""}`}
              onClick={() => {
                setFamily(fam);
                setPage(0);
              }}
            >
              {fam}
            </button>
          ))}
        </div>

        <div className="table-wrap">
          <table className="dt">
            <thead>
              <tr>
                <th>因子</th>
                <th>族</th>
                <th>标签</th>
                <th className="right sortable" onClick={() => onSort("coverage")}>覆盖{arrow("coverage")}</th>
                <th className="right sortable" onClick={() => onSort("ic_mean")}>IC{arrow("ic_mean")}</th>
                <th className="right sortable" onClick={() => onSort("ic_ir")}>ICIR{arrow("ic_ir")}</th>
                <th className="right sortable" onClick={() => onSort("ic_t")}>NW-t{arrow("ic_t")}</th>
                <th className="right sortable" onClick={() => onSort("q5_ann")}>Q5{arrow("q5_ann")}</th>
                <th className="right sortable" onClick={() => onSort("q1_ann")}>Q1{arrow("q1_ann")}</th>
                <th className="right sortable" onClick={() => onSort("q5_sharpe")}>Sharpe{arrow("q5_sharpe")}</th>
              </tr>
            </thead>
            <tbody>
              {pageRows.map((f) => {
                const ic = f[metricKey("ic_mean")];
                const ir = f[metricKey("ic_ir")];
                const t = f[metricKey("ic_t")];
                const q5 = f[metricKey("q5_ann")];
                const q1 = f[metricKey("q1_ann")];
                const q5s = f[metricKey("q5_sharpe")];
                return (
                  <tr key={f.name} className="clickable" onClick={() => setSelected(f)}>
                    <td className="num" style={{ fontWeight: 600 }}>{f.name}</td>
                    <td><span className="badge">{f.family || "其他"}</span></td>
                    <td className="muted">{String(f.label || "—").slice(0, 18)}</td>
                    <td className="right num">{fmtPct(f.coverage, 0)}</td>
                    <td className={`right num ${signClass(ic)}`}>{fmtNum(ic, 4)}</td>
                    <td className={`right num ${signClass(ir)}`}>{fmtNum(ir, 2)}</td>
                    <td className={`right num ${signClass(t)}`}>{fmtNum(t, 2)}</td>
                    <td className={`right num ${signClass(q5)}`}>{fmtSignedPct(q5, 1)}</td>
                    <td className={`right num ${signClass(q1)}`}>{fmtSignedPct(q1, 1)}</td>
                    <td className="right num">{fmtNum(q5s, 2)}</td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>

        <div className="controls" style={{ justifyContent: "space-between", marginTop: 14 }}>
          <span className="meta num">{page + 1} / {totalPages}</span>
          <div className="controls">
            <button className="btn" disabled={page <= 0} onClick={() => setPage((p) => Math.max(0, p - 1))}>
              上一页
            </button>
            <button
              className="btn"
              disabled={page + 1 >= totalPages}
              onClick={() => setPage((p) => Math.min(totalPages - 1, p + 1))}
            >
              下一页
            </button>
          </div>
        </div>
      </Panel>

      {selected && (
        <div className="drawer-backdrop" onClick={() => setSelected(null)}>
          <div className="drawer" onClick={(e) => e.stopPropagation()}>
            <div className="panel-head" style={{ marginBottom: 16 }}>
              <div>
                <h2 style={{ margin: 0, fontSize: 18 }} className="num">{selected.name}</h2>
                <div className="meta">{selected.family || "其他"} · {selected.label || "—"}</div>
              </div>
              <button className="icon-btn" onClick={() => setSelected(null)} aria-label="close">
                <X size={16} />
              </button>
            </div>

            {selected.formula && (
              <div style={{ marginBottom: 16 }}>
                <div className="formula-box">{String(selected.formula)}</div>
              </div>
            )}

            {loadingDetail ? (
              <div className="empty">加载中…</div>
            ) : detail ? (
              <>
                <div className="grid-kpi">
                  <Kpi label="IC 均值" value={fmtNum(detail.ic?.all?.ic_mean, 4)} cls={signClass(detail.ic?.all?.ic_mean)} />
                  <Kpi label="ICIR" value={fmtNum(detail.ic?.all?.ic_ir, 2)} />
                  <Kpi label="NW-t" value={fmtNum(detail.ic?.all?.ic_t, 2)} />
                  <Kpi label="交易日" value={detail.n_days ?? "—"} />
                </div>

                <Panel title="Q5 vs Q1 净值">
                  <EChart option={navOption} height={240} dark={dark} />
                </Panel>

                <Panel title="月度 RankIC">
                  <EChart option={icOption} height={200} dark={dark} />
                </Panel>

                {Object.keys(detail.industry_ic || {}).length > 0 && (
                  <Panel title="行业 IC">
                    <EChart option={indIcOption} height={340} dark={dark} />
                  </Panel>
                )}
              </>
            ) : (
              <div className="empty">暂无曲线数据</div>
            )}
          </div>
        </div>
      )}
    </div>
  );
}
