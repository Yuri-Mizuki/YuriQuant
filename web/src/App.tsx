import { useEffect, useState } from "react";
import {
  Activity,
  BarChart3,
  Briefcase,
  Clock,
  Layers,
  ListChecks,
  Moon,
  Sun,
} from "lucide-react";
import type {
  FactorsSummaryData,
  LiveData,
  MonitoringData,
  OverviewData,
  PicksData,
  StrategiesData,
} from "./types";
import { OverviewPage } from "./pages/OverviewPage";
import { StrategyDetailPage } from "./pages/StrategyDetailPage";
import { LivePage } from "./pages/LivePage";
import { PicksPage } from "./pages/PicksPage";
import { FactorsPage } from "./pages/FactorsPage";
import { OpsPage } from "./pages/OpsPage";

type Tab = "overview" | "detail" | "live" | "picks" | "factors" | "ops";

export function App() {
  const [tab, setTab] = useState<Tab>("overview");
  const [selectedStrategy, setSelectedStrategy] = useState("yqcore-focus-k8");
  const [dark, setDark] = useState(false);

  const [overview, setOverview] = useState<OverviewData | null>(null);
  const [strategies, setStrategies] = useState<StrategiesData | null>(null);
  const [live, setLive] = useState<LiveData | null>(null);
  const [picks, setPicks] = useState<PicksData | null>(null);
  const [factors, setFactors] = useState<FactorsSummaryData | null>(null);
  const [monitoring, setMonitoring] = useState<MonitoringData | null>(null);
  const [err, setErr] = useState<string | null>(null);

  useEffect(() => {
    document.documentElement.dataset.theme = dark ? "dark" : "light";
  }, [dark]);

  useEffect(() => {
    Promise.all([
      fetch("/data/overview.json").then((r) => r.json()),
      fetch("/data/strategies.json").then((r) => r.json()),
      fetch("/data/live.json").then((r) => r.json()),
      fetch("/data/picks.json").then((r) => r.json()),
    ])
      .then(([ov, st, lv, pk]) => {
        setOverview(ov);
        setStrategies(st);
        setLive(lv);
        setPicks(pk);
      })
      .catch((e) => setErr(String(e)));
  }, []);

  // 按需加载 2.7MB 因子汇总表，首屏零阻塞
  useEffect(() => {
    if (tab === "factors" && !factors) {
      fetch("/data/factors_summary.json")
        .then((r) => r.json())
        .then(setFactors)
        .catch((e) => setErr(String(e)));
    }
    if (tab === "ops" && !monitoring) {
      fetch("/data/monitoring.json")
        .then((r) => r.json())
        .then(setMonitoring)
        .catch((e) => setErr(String(e)));
    }
  }, [tab, factors, monitoring]);

  const openStrategy = (key: string) => {
    setSelectedStrategy(key);
    setTab("detail");
  };

  return (
    <div className="shell">
      <aside className="sidebar">
        <div className="brand">
          <div className="brand-mark">YQ</div>
          <div>
            <div className="brand-title">YuriQuant</div>
            <div className="brand-sub">量化控制台</div>
          </div>
        </div>

        <nav className="nav">
          <button className={`nav-btn ${tab === "overview" ? "active" : ""}`} onClick={() => setTab("overview")}>
            <BarChart3 size={16} /> 策略总览
          </button>
          <button className={`nav-btn ${tab === "detail" ? "active" : ""}`} onClick={() => setTab("detail")}>
            <Activity size={16} /> 回测详情
          </button>
          <button className={`nav-btn ${tab === "live" ? "active" : ""}`} onClick={() => setTab("live")}>
            <Briefcase size={16} /> 模拟持仓
          </button>
          <button className={`nav-btn ${tab === "picks" ? "active" : ""}`} onClick={() => setTab("picks")}>
            <ListChecks size={16} /> 本期出榜
          </button>
          <button className={`nav-btn ${tab === "factors" ? "active" : ""}`} onClick={() => setTab("factors")}>
            <Layers size={16} /> 因子看板
          </button>
          <button className={`nav-btn ${tab === "ops" ? "active" : ""}`} onClick={() => setTab("ops")}>
            <Clock size={16} /> 监控运维
          </button>
        </nav>

        <div className="sidebar-footer">
          <button className="btn" onClick={() => setDark((d) => !d)}>
            {dark ? <Sun size={14} /> : <Moon size={14} />}
            {dark ? "切换浅色主题" : "切换深色主题"}
          </button>
          <div className="num">数据导出：{overview?.generated_at || "—"}</div>
        </div>
      </aside>

      <main className="main">
        {err && <div className="banner">加载数据失败：{err}</div>}
        {!overview || !strategies || !live || !picks ? (
          <div className="panel">
            <p className="muted">正在载入 YuriQuant 控制台数据...</p>
          </div>
        ) : (
          <>
            {tab === "overview" && (
              <OverviewPage
                overview={overview}
                strategies={strategies}
                dark={dark}
                onSelectStrategy={openStrategy}
              />
            )}
            {tab === "detail" && (
              <StrategyDetailPage
                selectedKey={selectedStrategy}
                overview={overview}
                strategies={strategies}
                dark={dark}
                onSelectStrategy={setSelectedStrategy}
                onBack={() => setTab("overview")}
              />
            )}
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
