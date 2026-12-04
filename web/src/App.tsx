import { useEffect, useState } from "react";
import {
  Activity,
  BarChart3,
  Briefcase,
  Gauge,
  Layers,
  ListChecks,
  Moon,
  PieChart,
  ShieldCheck,
  Sun,
} from "lucide-react";
import type {
  AttributionData,
  FactorsSummaryData,
  LiveData,
  MonitoringData,
  OverviewData,
  PicksData,
  StrategiesData,
  TimingData,
} from "./types";
import { OverviewPage } from "./pages/OverviewPage";
import { StrategyDetailPage } from "./pages/StrategyDetailPage";
import { LivePage } from "./pages/LivePage";
import { PicksPage } from "./pages/PicksPage";
import { FactorsPage } from "./pages/FactorsPage";
import { OpsPage } from "./pages/OpsPage";
import { AttributionPage } from "./pages/AttributionPage";
import { TimingPage } from "./pages/TimingPage";

type Tab = "overview" | "detail" | "attribution" | "timing" | "live" | "picks" | "factors" | "ops";

const NAV: { group: string; items: { key: Tab; label: string; icon: typeof BarChart3 }[] }[] = [
  {
    group: "策略",
    items: [
      { key: "overview", label: "总览", icon: BarChart3 },
      { key: "detail", label: "回测", icon: Activity },
      { key: "attribution", label: "归因", icon: PieChart },
      { key: "timing", label: "估值仓位", icon: Gauge },
    ],
  },
  {
    group: "交易",
    items: [
      { key: "live", label: "持仓", icon: Briefcase },
      { key: "picks", label: "出榜", icon: ListChecks },
    ],
  },
  {
    group: "研究",
    items: [
      { key: "factors", label: "因子", icon: Layers },
      { key: "ops", label: "监控", icon: ShieldCheck },
    ],
  },
];

function useLazy<T>(url: string, active: boolean, onErr: (e: string) => void) {
  const [data, setData] = useState<T | null>(null);
  useEffect(() => {
    if (active && !data) {
      fetch(url)
        .then((r) => r.json())
        .then(setData)
        .catch((e) => onErr(String(e)));
    }
  }, [active, data, url, onErr]);
  return data;
}

export function App() {
  const [tab, setTab] = useState<Tab>("overview");
  const [selectedStrategy, setSelectedStrategy] = useState("yqcore-focus-k8");
  const [dark, setDark] = useState(() => localStorage.getItem("yq-theme") === "dark");

  const [overview, setOverview] = useState<OverviewData | null>(null);
  const [strategies, setStrategies] = useState<StrategiesData | null>(null);
  const [live, setLive] = useState<LiveData | null>(null);
  const [picks, setPicks] = useState<PicksData | null>(null);
  const [err, setErr] = useState<string | null>(null);

  const factors = useLazy<FactorsSummaryData>("/data/factors_summary.json", tab === "factors", setErr);
  const monitoring = useLazy<MonitoringData>("/data/monitoring.json", tab === "ops", setErr);
  const attribution = useLazy<AttributionData>("/data/attribution.json", tab === "attribution", setErr);
  const timing = useLazy<TimingData>("/data/timing.json", tab === "timing", setErr);

  useEffect(() => {
    document.documentElement.dataset.theme = dark ? "dark" : "light";
    localStorage.setItem("yq-theme", dark ? "dark" : "light");
  }, [dark]);

  useEffect(() => {
    Promise.all(
      ["overview", "strategies", "live", "picks"].map((n) => fetch(`/data/${n}.json`).then((r) => r.json())),
    )
      .then(([ov, st, lv, pk]) => {
        setOverview(ov);
        setStrategies(st);
        setLive(lv);
        setPicks(pk);
      })
      .catch((e) => setErr(String(e)));
  }, []);

  const openStrategy = (key: string) => {
    setSelectedStrategy(key);
    setTab("detail");
  };

  return (
    <div className="shell">
      <aside className="sidebar">
        <div className="brand">
          <div className="brand-mark">YQ</div>
          <div className="brand-title">YuriQuant</div>
        </div>

        <nav className="nav">
          {NAV.map((g) => (
            <div key={g.group} className="nav-group">
              <div className="nav-group-label">{g.group}</div>
              {g.items.map(({ key, label, icon: Icon }) => (
                <button key={key} className={`nav-btn ${tab === key ? "active" : ""}`} onClick={() => setTab(key)}>
                  <Icon size={16} strokeWidth={1.8} /> {label}
                </button>
              ))}
            </div>
          ))}
        </nav>

        <div className="sidebar-footer">
          <span className="num">{overview?.generated_at?.slice(0, 16) || ""}</span>
          <button className="icon-btn" onClick={() => setDark((d) => !d)} aria-label="theme">
            {dark ? <Sun size={15} /> : <Moon size={15} />}
          </button>
        </div>
      </aside>

      <main className="main">
        {err && <div className="banner">加载失败：{err}</div>}
        {!overview || !strategies || !live || !picks ? (
          <div className="empty">加载中…</div>
        ) : (
          <>
            {tab === "overview" && (
              <OverviewPage overview={overview} strategies={strategies} dark={dark} onSelectStrategy={openStrategy} />
            )}
            {tab === "detail" && (
              <StrategyDetailPage
                selectedKey={selectedStrategy}
                overview={overview}
                strategies={strategies}
                dark={dark}
                onSelectStrategy={setSelectedStrategy}
              />
            )}
            {tab === "attribution" && <AttributionPage data={attribution} dark={dark} />}
            {tab === "timing" && <TimingPage data={timing} dark={dark} />}
            {tab === "live" && <LivePage live={live} />}
            {tab === "picks" && <PicksPage picks={picks} dark={dark} />}
            {tab === "factors" && <FactorsPage data={factors} dark={dark} />}
            {tab === "ops" && <OpsPage overview={overview} monitoring={monitoring} dark={dark} />}
          </>
        )}
      </main>
    </div>
  );
}
