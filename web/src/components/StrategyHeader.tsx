import { Seg } from "./ui";
import { kindLabel } from "../utils/format";

export type StrategyMode = "backtest" | "sim";

interface Props {
  label: string;
  kind?: string;
  meta?: string;
  mode: StrategyMode;
  hasAccount: boolean;
  onMode: (m: StrategyMode) => void;
  onBack: () => void;
}

/** 策略详情页头：回测 / 模拟交易 是两个独立功能，在这里切换页面而不是切子页签。 */
export function StrategyHeader({ label, kind, meta, mode, hasAccount, onMode, onBack }: Props) {
  return (
    <div className="detail-head">
      <button className="link-btn" onClick={onBack}>
        ← 策略列表
      </button>

      <div className="detail-title">
        <h1 className="page-title">{label}</h1>
        {kind && <span className={`badge ${kind}`}>{kindLabel(kind)}</span>}
      </div>

      <div className="detail-modes">
        <Seg
          items={[
            { key: "backtest" as const, label: "回测" },
            { key: "sim" as const, label: "模拟交易" },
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
