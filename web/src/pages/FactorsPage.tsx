import { useEffect, useMemo, useState } from "react";
import type { EChartsOption } from "echarts";
import { X } from "lucide-react";
import { EChart } from "../components/EChart";
import type { FactorDetailData, FactorRow, FactorsSummaryData } from "../types";
import { fmtNum, fmtPct, fmtSignedPct, signClass } from "../utils/format";

interface Props {
  data: FactorsSummaryData | null;
  dark: boolean;
}

type WinKey = "all" | "5y" | "3y" | "1y";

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
    if (col === "q1_sharpe") return `q1_net_${win}_sharpe`;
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
      legend: { top: 0 },
      grid: { left: 48, right: 16, top: 32, bottom: 28 },
      xAxis: { type: "category", data: c?.dates || [], boundaryGap: false },
      yAxis: { type: "value", scale: true },
      series: [
        { name: "Q5 净值(多头)", type: "line", data: c?.q5_net || [], showSymbol: false, lineStyle: { color: "#dc2626", width: 2 } },
        { name: "Q1 净值(空头)", type: "line", data: c?.q1_net || [], showSymbol: false, lineStyle: { color: "#16a34a", width: 2 } },
      ],
    };
  }, [detail]);

  const icOption = useMemo<EChartsOption>(() => {
    const m = detail?.monthly_ic;
    const vals = m?.ic || [];
    return {
      tooltip: { trigger: "axis" },
      grid: { left: 48, right: 16, top: 18, bottom: 28 },
      xAxis: { type: "category", data: m?.months || [] },
      yAxis: { type: "value" },
      series: [
        {
          name: "月均 RankIC",
          type: "bar",
          data: vals.map((v) => ({
            value: v != null ? Number(v.toFixed(4)) : null,
            itemStyle: { color: (v || 0) >= 0 ? "#dc2626" : "#16a34a" },
          })),
        },
      ],
    };
  }, [detail]);

  const indIcOption = useMemo<EChartsOption>(() => {
    const entries = Object.entries(detail?.industry_ic || {})
      .filter(([, v]) => typeof v === "number")
      .sort((a, b) => (b[1] as number) - (a[1] as number));
    return {
      tooltip: { trigger: "axis" },
      grid: { left: 74, right: 16, top: 10, bottom: 24 },
      xAxis: { type: "value" },
      yAxis: { type: "category", data: entries.map(([k]) => k).reverse() },
      series: [
        {
          type: "bar",
          data: entries
            .map(([, v]) => ({
              value: Number((v as number).toFixed(4)),
              itemStyle: { color: (v as number) >= 0 ? "#dc2626" : "#16a34a" },
            }))
            .reverse(),
        },
      ],
    };
  }, [detail]);

  if (!data) {
    return (
      <div className="panel">
        <p className="muted">正在加载因子库数据...</p>
      </div>
    );
  }

  return (
    <div>
      <div className="page-head">
        <div>
          <h1 className="page-title">因子看板</h1>
          <p className="page-sub">
            共 {data.meta.n_cached} 个因子 · 截止 {data.meta.data_end || "—"} · 点击任意行实时展开净值与 IC 曲线
          </p>
        </div>
        <div className="controls">
          {(["all", "5y", "3y", "1y"] as WinKey[]).map((w) => (
            <button
              key={w}
              className={`btn ${win === w ? "active" : ""}`}
              onClick={() => {
                setWin(w);
                setPage(0);
              }}
            >
              {w === "all" ? "全区间" : w.toUpperCase()}
            </button>
          ))}
        </div>
      </div>

      <div className="panel">
        <div className="controls" style={{ marginBottom: 12 }}>
          <input
            className="input"
            placeholder="搜索因子名 / 中文标签 / 公式..."
            value={query}
            onChange={(e) => {
              setQuery(e.target.value);
              setPage(0);
            }}
            style={{ width: 280 }}
          />
          <span className="muted" style={{ fontSize: 12 }}>
            匹配 {filtered.length} 个因子
          </span>
        </div>

        <div className="chip-row">
          <button
            className={`chip ${family === "ALL" ? "active" : ""}`}
            onClick={() => {
              setFamily("ALL");
              setPage(0);
            }}
          >
            全部 ({data.factors.length})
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
                <th>因子名</th>
                <th>逻辑族</th>
                <th>中文名</th>
                <th className="right sortable" onClick={() => onSort("coverage")}>
                  覆盖率
                </th>
                <th className="right sortable" onClick={() => onSort("ic_mean")}>
                  IC 均值 {sortCol === "ic_mean" ? (sortAsc ? "↑" : "↓") : ""}
                </th>
                <th className="right sortable" onClick={() => onSort("ic_ir")}>
                  ICIR {sortCol === "ic_ir" ? (sortAsc ? "↑" : "↓") : ""}
                </th>
                <th className="right sortable" onClick={() => onSort("ic_t")}>
                  NW-t {sortCol === "ic_t" ? (sortAsc ? "↑" : "↓") : ""}
                </th>
                <th className="right sortable" onClick={() => onSort("q5_ann")}>
                  Q5 年化 {sortCol === "q5_ann" ? (sortAsc ? "↑" : "↓") : ""}
                </th>
                <th className="right sortable" onClick={() => onSort("q1_ann")}>
                  Q1 年化 {sortCol === "q1_ann" ? (sortAsc ? "↑" : "↓") : ""}
                </th>
                <th className="right sortable" onClick={() => onSort("q5_sharpe")}>
                  Q5 Sharpe {sortCol === "q5_sharpe" ? (sortAsc ? "↑" : "↓") : ""}
                </th>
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
                    <td className="num" style={{ fontWeight: 600 }}>
                      {f.name}
                    </td>
                    <td>
                      <span className="badge">{f.family || "其他"}</span>
                    </td>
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

        <div className="controls" style={{ justifyContent: "space-between", marginTop: 12 }}>
          <span className="muted" style={{ fontSize: 12 }}>
            第 {page + 1} / {totalPages} 页
          </span>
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
      </div>

      {selected && (
        <div className="drawer-backdrop" onClick={() => setSelected(null)}>
          <div className="drawer" onClick={(e) => e.stopPropagation()}>
            <div className="panel-head" style={{ marginBottom: 14 }}>
              <div>
                <h2 style={{ margin: 0, fontSize: 18 }} className="num">
                  {selected.name}
                </h2>
                <div className="muted" style={{ fontSize: 12.5 }}>
                  {selected.family || "其他"} · {selected.label || "—"} · 来源 {selected.source || "—"}
                </div>
              </div>
              <button className="btn" onClick={() => setSelected(null)}>
                <X size={15} /> 关闭
              </button>
            </div>

            {selected.formula && (
              <div style={{ marginBottom: 14 }}>
                <div className="kpi-label">公式 / 定义</div>
                <div className="formula-box">{String(selected.formula)}</div>
              </div>
            )}

            {loadingDetail ? (
              <p className="muted">正在加载单因子净值与 IC 序列...</p>
            ) : detail ? (
              <>
                <div className="grid-kpi">
                  <div className="kpi-box">
                    <div className="kpi-label">全期 IC 均值</div>
                    <div className={`kpi-val num ${signClass(detail.ic?.all?.ic_mean)}`}>
                      {fmtNum(detail.ic?.all?.ic_mean, 4)}
                    </div>
                  </div>
                  <div className="kpi-box">
                    <div className="kpi-label">全期 ICIR</div>
                    <div className="kpi-val num">{fmtNum(detail.ic?.all?.ic_ir, 2)}</div>
                  </div>
                  <div className="kpi-box">
                    <div className="kpi-label">全期 NW-t</div>
                    <div className="kpi-val num">{fmtNum(detail.ic?.all?.ic_t, 2)}</div>
                  </div>
                  <div className="kpi-box">
                    <div className="kpi-label">有效交易日</div>
                    <div className="kpi-val num">{detail.n_days ?? "—"}</div>
                  </div>
                </div>

                <div className="panel">
                  <h3 className="panel-title" style={{ marginBottom: 8 }}>
                    Q5（高分组）vs Q1（低分组）扣费净值曲线
                  </h3>
                  <EChart option={navOption} height={260} dark={dark} />
                </div>

                <div className="panel">
                  <h3 className="panel-title" style={{ marginBottom: 8 }}>
                    月度 RankIC 分布
                  </h3>
                  <EChart option={icOption} height={220} dark={dark} />
                </div>

                {Object.keys(detail.industry_ic || {}).length > 0 && (
                  <div className="panel">
                    <h3 className="panel-title" style={{ marginBottom: 8 }}>
                      分行业 IC 分布
                    </h3>
                    <EChart option={indIcOption} height={320} dark={dark} />
                  </div>
                )}
              </>
            ) : (
              <p className="muted">
                未能加载单因子详情（需通过 <code>python -m scripts.reporting.serve</code> 或{" "}
                <code>export_site_data --with-factor-details</code> 提供）。
              </p>
            )}
          </div>
        </div>
      )}
    </div>
  );
}
