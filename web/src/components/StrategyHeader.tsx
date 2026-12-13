import { Seg } from "./ui";
import { kindLabel } from "../utils/format";

export type StrategyMode = "backtest" | "sim" | "picks";

interface Props {
  label: string;
  strategyKey?: string;
  strategies?: { key: string; label: string }[];
  kind?: string;
  meta?: string;
  mode: StrategyMode;
  hasAccount: boolean;
  onMode: (m: StrategyMode) => void;
  onSelectStrategy?: (key: string) => void;
  onBack: () => void;
}

/** 策略详情页头：回测 / 模拟交易 / 打分出榜 同属当前策略，在这里直接切换。 */
export function StrategyHeader({
  label,
  strategyKey,
  strategies,
  kind,
  meta,
  mode,
  hasAccount,
  onMode,
  onSelectStrategy,
  onBack,
}: Props) {
  return (
    <div className="detail-head">
      <button className="link-btn" onClick={onBack}>
        ← 策略列表
      </button>

      <div className="detail-title">
        {strategies && strategies.length > 1 && strategyKey && onSelectStrategy ? (
          <select
            className="select detail-select"
            value={strategyKey}
            onChange={(e) => onSelectStrategy(e.target.value)}
            aria-label="切换策略"
          >
            {strategies.map((s) => (
              <option key={s.key} value={s.key}>
                {s.label}
              </option>
            ))}
          </select>
        ) : (
          <h1 className="page-title">{label}</h1>
        )}
        {kind && <span className={`badge ${kind}`}>{kindLabel(kind)}</span>}
      </div>

      <div className="detail-modes">
        <Seg
          items={[
            { key: "backtest" as const, label: "回测" },
            { key: "sim" as const, label: "模拟交易" },
            { key: "picks" as const, label: "打分出榜" },
          ]}
          value={mode}
          onChange={(m) => {
            if (m === "sim" && !hasAccount) return;
            onMode(m);
          }}
        />
        {!hasAccount && <span className="meta">未开模拟仓</span>}
      </div>

      {meta && <span className="meta num" style={{ marginLeft: "auto" }}>{meta}</span>}
    </div>
  );
}
