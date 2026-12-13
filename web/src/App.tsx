import { useEffect, useState } from "react";
import { BarChart3, Layers, Moon, ShieldCheck, Sun } from "lucide-react";
import type {
  AttributionData,
  FactorsSummaryData,
  LiveData,
  MonitoringData,
  OverviewData,
  PicksData,
  StrategiesData,
} from "./types";
import { StrategyListPage } from "./pages/StrategyListPage";
import { BacktestPage } from "./pages/BacktestPage";
import { SimTradingPage } from "./pages/SimTradingPage";
import { PicksPage } from "./pages/PicksPage";
import { FactorsPage } from "./pages/FactorsPage";
import { OpsPage } from "./pages/OpsPage";
import type { StrategyMode } from "./components/StrategyHeader";

type Tab = "list" | "backtest" | "sim" | "picks" | "factors" | "ops";

const NAV: { key: Tab; label: string; icon: typeof BarChart3 }[] = [
  { key: "list", label: "策略", icon: BarChart3 },
  { key: "factors", label: "因子", icon: Layers },
  { key: "ops", label: "监控", icon: ShieldCheck },
];

const STRATEGY_TABS: Tab[] = ["list", "backtest", "sim", "picks"];
const VALID_TABS: Tab[] = ["list", "backtest", "sim", "picks", "factors", "ops"];
const DETAIL_TABS: Tab[] = ["backtest", "sim", "picks"];

const SHORT_LABEL: Record<string, string> = {
  "yqcore-focus-k8": "K8 小资金",
  "yqcore-focus-k15": "K15 集中",
  "yqcore-breadth": "Breadth 广度",
  etf_monthly: "ETF 轮动",
  inc_pure: "增持事件",
};

function parseHash(): { tab: Tab; strategy: string } {
  const raw = window.location.hash.replace(/^#\/?/, "");
  const [seg0, seg1] = raw.split("/");
  const tab: Tab = VALID_TABS.includes(seg0 as Tab) ? (seg0 as Tab) : "list";
  const strategy = seg1 ? decodeURIComponent(seg1) : "yqcore-focus-k8";
  return { tab, strategy };
}

function buildHash(tab: Tab, strategy: string): string {
  return DETAIL_TABS.includes(tab) ? `#/${tab}/${encodeURIComponent(strategy)}` : `#/${tab}`;
}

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
  const initial = parseHash();
  const [tab, setTab] = useState<Tab>(initial.tab);
  const [selectedStrategy, setSelectedStrategy] = useState(initial.strategy);
  const [focusFactor, setFocusFactor] = useState<string | null>(null);
  const [dark, setDark] = useState(() => localStorage.getItem("yq-theme") === "dark");

  const [overview, setOverview] = useState<OverviewData | null>(null);
  const [strategies, setStrategies] = useState<StrategiesData | null>(null);
  const [live, setLive] = useState<LiveData | null>(null);
  const [err, setErr] = useState<string | null>(null);

  const picks = useLazy<PicksData>("/data/picks.json", tab === "picks", setErr);
  const factors = useLazy<FactorsSummaryData>("/data/factors_summary.json", tab === "factors", setErr);
  const monitoring = useLazy<MonitoringData>("/data/monitoring.json", tab === "ops", setErr);
  const attribution = useLazy<AttributionData>("/data/attribution.json", tab === "backtest", setErr);

  useEffect(() => {
    document.documentElement.dataset.theme = dark ? "dark" : "light";
    localStorage.setItem("yq-theme", dark ? "dark" : "light");
  }, [dark]);

  useEffect(() => {
    Promise.all(
      ["overview", "strategies", "live"].map((n) => fetchJson<unknown>(`/data/${n}.json`)),
    )
      .then(([ov, st, lv]) => {
        setOverview(ov as OverviewData);
        setStrategies(st as StrategiesData);
        setLive(lv as LiveData);
      })
      .catch((e) => setErr(String(e)));
  }, []);

  useEffect(() => {
    const next = buildHash(tab, selectedStrategy);
    if (window.location.hash !== next) {
      window.history.pushState(null, "", next);
    }
  }, [tab, selectedStrategy]);

  useEffect(() => {
    const onHash = () => {
      const parsed = parseHash();
      setTab(parsed.tab);
      if (DETAIL_TABS.includes(parsed.tab)) {
        setSelectedStrategy(parsed.strategy);
      }
    };
    window.addEventListener("hashchange", onHash);
    window.addEventListener("popstate", onHash);
    return () => {
      window.removeEventListener("hashchange", onHash);
      window.removeEventListener("popstate", onHash);
    };
  }, []);

  const openStrategy = (key: string, target: StrategyMode = "backtest") => {
    setSelectedStrategy(key);
    setTab(target);
  };

  const selectStrategy = (key: string) => {
    setSelectedStrategy(key);
    if (DETAIL_TABS.includes(tab)) {
      if (tab === "sim" && !live?.accounts.some((a) => a.key === key)) {
        setTab("backtest");
      }
    } else {
      setTab("backtest");
    }
  };

  const switchMode = (m: StrategyMode) => {
    setTab(m);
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
          <div className="nav-group">
            {NAV.map(({ key, label, icon: Icon }) => (
              <button
                key={key}
                className={`nav-btn ${tab === key || (STRATEGY_TABS.includes(tab) && key === "list") ? "active" : ""}`}
                onClick={() => setTab(key)}
              >
                <Icon size={16} strokeWidth={1.8} /> {label}
              </button>
            ))}
          </div>
          {overview && overview.cards.length > 0 && (
            <div className="nav-group nav-strategies">
              <div className="nav-group-label">快捷切换</div>
              {overview.cards.map((c) => (
                <button
                  key={c.key}
                  className={`nav-sub-btn ${DETAIL_TABS.includes(tab) && selectedStrategy === c.key ? "active" : ""}`}
                  onClick={() => selectStrategy(c.key)}
                >
                  {SHORT_LABEL[c.key] || c.label}
                </button>
              ))}
            </div>
          )}
        </nav>

        <div className="sidebar-footer">
          <div className="footer-meta">
            <span className="num">{overview?.generated_at?.slice(0, 16) || ""}</span>
            <span title="前端构建时间；与 dist 目录一致说明已是最新产物">build {__BUILD_TIME__}</span>
          </div>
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
                onSelectStrategy={selectStrategy}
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
                  onSelectStrategy={selectStrategy}
                  onBack={() => setTab("list")}
                />
              ) : (
                <div className="empty">该策略暂无模拟交易账本快照，请先运行对应纸面脚本。</div>
              )
            )}
            {tab === "picks" && overview && picks && (
              <PicksPage
                key={`${selectedStrategy}-picks`}
                strategyKey={selectedStrategy}
                overview={overview}
                picks={picks}
                hasAccount={!!account}
                dark={dark}
                onMode={switchMode}
                onSelectStrategy={selectStrategy}
                onBack={() => setTab("list")}
              />
            )}
            {tab === "factors" && (
              <FactorsPage data={factors} dark={dark} initialFactor={focusFactor} onConsumeInitial={() => setFocusFactor(null)} />
            )}
            {tab === "ops" && overview && (
              <OpsPage overview={overview} monitoring={monitoring} dark={dark} onOpenFactor={openFactor} />
            )}
          </>
        )}
      </main>
    </div>
  );
}
