import { useEffect, useState } from "react";
import { BarChart3, Gauge, Layers, ListChecks, Moon, ShieldCheck, Sun } from "lucide-react";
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
import { StrategyListPage } from "./pages/StrategyListPage";
import { BacktestPage } from "./pages/BacktestPage";
import { SimTradingPage } from "./pages/SimTradingPage";
import { PicksPage } from "./pages/PicksPage";
import { FactorsPage } from "./pages/FactorsPage";
import { OpsPage } from "./pages/OpsPage";
import { TimingPage } from "./pages/TimingPage";
import type { StrategyMode } from "./components/StrategyHeader";

type Tab = "list" | "backtest" | "sim" | "picks" | "factors" | "position" | "ops";

const NAV: { key: Tab; label: string; icon: typeof BarChart3 }[] = [
  { key: "list", label: "策略", icon: BarChart3 },
  { key: "picks", label: "出榜", icon: ListChecks },
  { key: "factors", label: "因子", icon: Layers },
  { key: "position", label: "仓位", icon: Gauge },
  { key: "ops", label: "运维", icon: ShieldCheck },
];

const STRATEGY_TABS: Tab[] = ["list", "backtest", "sim"];

function fetchJson<T>(url: string): Promise<T> {
  return fetch(url).then((r) => {
    if (!r.ok) throw new Error(`HTTP ${r.status}: ${url}`);
    return r.json();
  });
}

function useLazy<T>(url: string, active: boolean, onErr: (e: string) => void) {
  const [data, setData] = useState<T | null>(null);
  useEffect(() => {
    if (active && !data) {
      fetchJson<T>(url)
        .then(setData)
        .catch((e) => onErr(String(e)));
    }
  }, [active, data, url, onErr]);
  return data;
}

export function App() {
  const [tab, setTab] = useState<Tab>("list");
  const [selectedStrategy, setSelectedStrategy] = useState("yqcore-focus-k8");
  const [focusFactor, setFocusFactor] = useState<string | null>(null);
  const [dark, setDark] = useState(() => localStorage.getItem("yq-theme") === "dark");

  const [overview, setOverview] = useState<OverviewData | null>(null);
  const [strategies, setStrategies] = useState<StrategiesData | null>(null);
  const [live, setLive] = useState<LiveData | null>(null);
  const [picks, setPicks] = useState<PicksData | null>(null);
  const [err, setErr] = useState<string | null>(null);

  const factors = useLazy<FactorsSummaryData>("/data/factors_summary.json", tab === "factors", setErr);
  const monitoring = useLazy<MonitoringData>("/data/monitoring.json", tab === "ops", setErr);
  const attribution = useLazy<AttributionData>("/data/attribution.json", tab === "backtest", setErr);
  const timing = useLazy<TimingData>("/data/timing.json", tab === "position", setErr);

  useEffect(() => {
    document.documentElement.dataset.theme = dark ? "dark" : "light";
    localStorage.setItem("yq-theme", dark ? "dark" : "light");
  }, [dark]);

  useEffect(() => {
    Promise.all(
      ["overview", "strategies", "live", "picks"].map((n) => fetchJson<unknown>(`/data/${n}.json`)),
    )
      .then(([ov, st, lv, pk]) => {
        setOverview(ov as OverviewData);
        setStrategies(st as StrategiesData);
        setLive(lv as LiveData);
        setPicks(pk as PicksData);
      })
      .catch((e) => setErr(String(e)));
  }, []);

  const openStrategy = (key: string, target: StrategyMode = "backtest") => {
    setSelectedStrategy(key);
    setTab(target === "sim" ? "sim" : "backtest");
  };

  const switchMode = (m: StrategyMode) => {
    setTab(m === "sim" ? "sim" : "backtest");
  };

  const openFactor = (name: string) => {
    setFocusFactor(name);
    setTab("factors");
  };

  const account = live?.accounts.find((a) => a.key === selectedStrategy);
  const baseReady = !!overview && !!strategies && !!live;
  const needsBase = STRATEGY_TABS.includes(tab);

  return (
    <div className="shell">
      <aside className="sidebar">
        <div className="brand">
          <div className="brand-mark">YQ</div>
          <div className="brand-title">YuriQuant</div>
        </div>

        <nav className="nav">
          {NAV.map(({ key, label, icon: Icon }) => (
            <button
              key={key}
              className={`nav-btn ${tab === key || (STRATEGY_TABS.includes(tab) && key === "list") ? "active" : ""}`}
              onClick={() => setTab(key)}
            >
              <Icon size={16} strokeWidth={1.8} /> {label}
            </button>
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
        {needsBase && !baseReady ? (
          <div className="empty">加载中…</div>
        ) : tab === "picks" && !picks ? (
          <div className="empty">加载中…</div>
        ) : (
          <>
            {tab === "list" && overview && strategies && live && (
              <StrategyListPage
                overview={overview}
                strategies={strategies}
                live={live}
                dark={dark}
                onOpen={openStrategy}
              />
            )}
            {tab === "backtest" && overview && strategies && live && (
              <BacktestPage
                strategyKey={selectedStrategy}
                overview={overview}
                strategies={strategies}
                attribution={attribution}
                dark={dark}
                hasAccount={!!account}
                onMode={switchMode}
                onBack={() => setTab("list")}
              />
            )}
            {tab === "sim" && overview && live && (
              account ? (
                <SimTradingPage
                  key={`${selectedStrategy}-sim`}
                  strategyKey={selectedStrategy}
                  account={account}
                  overview={overview}
                  dark={dark}
                  onMode={switchMode}
                  onBack={() => setTab("list")}
                />
              ) : (
                <div className="empty">该策略暂无模拟交易账本快照，请先运行对应纸面脚本。</div>
              )
            )}
            {tab === "picks" && picks && <PicksPage picks={picks} dark={dark} />}
            {tab === "factors" && (
              <FactorsPage data={factors} dark={dark} initialFactor={focusFactor} onConsumeInitial={() => setFocusFactor(null)} />
            )}
            {tab === "position" && <TimingPage data={timing} dark={dark} />}
            {tab === "ops" && overview && (
              <OpsPage overview={overview} monitoring={monitoring} dark={dark} onOpenFactor={openFactor} />
            )}
          </>
        )}
      </main>
    </div>
  );
}
