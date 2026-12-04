import { useState } from "react";
import { Kpi, PageHead, Panel, Seg } from "../components/ui";
import type { LiveData } from "../types";
import { fmtMoney, fmtPct, fmtSignedPct, signClass } from "../utils/format";

interface Props {
  live: LiveData;
}

const SHORT_ACC: Record<string, string> = {
  "yqcore-focus-k8": "K8",
  etf_monthly: "ETF",
  inc_pure: "增持事件",
};

export function LivePage({ live }: Props) {
  const [activeKey, setActiveKey] = useState(live.accounts[0]?.key || "");
  const acc = live.accounts.find((a) => a.key === activeKey) || live.accounts[0];

  if (!acc) return <div className="empty">暂无持仓数据</div>;

  return (
    <div>
      <PageHead title="模拟持仓">
        <Seg
          items={live.accounts.map((a) => ({ key: a.key, label: SHORT_ACC[a.key] || a.label }))}
          value={acc.key}
          onChange={setActiveKey}
        />
      </PageHead>

      {acc.kind === "alpha" && (
        <>
          <div className="grid-kpi">
            <Kpi label="建仓日" value={String(acc.meta.exec_date || "—")} />
            <Kpi label="重估日" value={String(acc.meta.mark_date || "—")} />
            <Kpi
              label="本期收益"
              value={fmtSignedPct(acc.meta.portfolio_ret)}
              cls={signClass(acc.meta.portfolio_ret)}
            />
            <Kpi label="本金" value={fmtMoney(acc.meta.capital)} sub={`现金 ${fmtPct(acc.meta.cash_ratio, 1)}`} />
            <Kpi label="持仓" value={`${String(acc.meta.n_holdings ?? acc.holdings.length)} 只`} />
          </div>

          <Panel title="持仓明细">
            <div className="table-wrap">
              <table className="dt">
                <thead>
                  <tr>
                    <th>#</th>
                    <th>代码</th>
                    <th>名称</th>
                    <th>行业</th>
                    <th className="right">股数</th>
                    <th className="right">成交价</th>
                    <th className="right">最新价</th>
                    <th className="right">市值</th>
                    <th className="right">权重</th>
                    <th className="right">收益</th>
                    <th className="right">盈亏</th>
                  </tr>
                </thead>
                <tbody>
                  {acc.holdings.map((h, i) => (
                    <tr key={i}>
                      <td className="num muted">{String(h.rank ?? i + 1)}</td>
                      <td className="num">{String(h.code ?? "")}</td>
                      <td style={{ fontWeight: 600 }}>{String(h.name ?? "")}</td>
                      <td className="muted">{String(h.industry ?? "")}</td>
                      <td className="right num">{String(h.shares ?? "")}</td>
                      <td className="right num">{typeof h.open_exec === "number" ? h.open_exec.toFixed(2) : "—"}</td>
                      <td className="right num">{typeof h.last_close === "number" ? h.last_close.toFixed(2) : "—"}</td>
                      <td className="right num">{fmtMoney(h.mv)}</td>
                      <td className="right num">{fmtPct(h.weight_actual, 1)}</td>
                      <td className={`right num ${signClass(h.ret_since_exec)}`} style={{ fontWeight: 600 }}>
                        {fmtSignedPct(h.ret_since_exec)}
                      </td>
                      <td className={`right num ${signClass(h.pnl)}`}>{fmtMoney(h.pnl)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </Panel>
        </>
      )}

      {acc.kind === "etf" && (
        <>
          <div className="grid-kpi">
            <Kpi label="信号日" value={String(acc.meta.signal_date || "—")} />
            <Kpi label="调仓日" value={String(acc.meta.asof_rebalance || "—")} />
            <Kpi label="持仓" value={`${acc.holdings.length} 只`} />
            <Kpi label="ETF 池" value={`${String(acc.meta.pool_size || 50)} 只`} />
          </div>
          <Panel title="目标配置">
            <div className="table-wrap">
              <table className="dt">
                <thead>
                  <tr>
                    <th>代码</th>
                    <th>名称</th>
                    <th>类别</th>
                    <th className="right">权重</th>
                    <th className="right">金额(万)</th>
                    <th className="right">日均额(亿)</th>
                    <th className="right">拥挤度</th>
                    <th className="right">折溢价</th>
                    <th>状态</th>
                  </tr>
                </thead>
                <tbody>
                  {acc.holdings.map((h, i) => (
                    <tr key={i}>
                      <td className="num">{String(h.code ?? "")}</td>
                      <td style={{ fontWeight: 600 }}>{String(h.name ?? "")}</td>
                      <td className="muted">{String(h.category ?? "")}</td>
                      <td className="right num" style={{ fontWeight: 600 }}>{String(h.weight ?? "")}</td>
                      <td className="right num">{String(h.amount_wan ?? "")}</td>
                      <td className="right num">{String(h.amt60_yi ?? "")}</td>
                      <td className="right num">{String(h.crowd_pct ?? "")}</td>
                      <td className="right num">{String(h.prem20 ?? "")}</td>
                      <td><span className="badge active">{String(h.flag ?? "OK")}</span></td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </Panel>
        </>
      )}

      {acc.kind === "event" && (
        <>
          <div className="grid-kpi">
            <Kpi label="更新日" value={String(acc.meta.asof || "—")} />
            <Kpi label="总本金" value={fmtMoney(acc.meta.capital)} />
            <Kpi label="现金" value={fmtMoney(acc.meta.cash)} />
            <Kpi label="在途持仓" value={`${String(acc.meta.n_positions ?? acc.holdings.length)} 只`} />
          </div>
          <Panel title="在途持仓">
            <div className="table-wrap">
              <table className="dt">
                <thead>
                  <tr>
                    <th>代码</th>
                    <th>名称</th>
                    <th>买入日</th>
                    <th>卖出日</th>
                    <th className="right">股数</th>
                    <th className="right">参考价</th>
                    <th className="right">增持强度</th>
                  </tr>
                </thead>
                <tbody>
                  {acc.holdings.map((h, i) => (
                    <tr key={i}>
                      <td className="num">{String(h.code ?? "")}</td>
                      <td style={{ fontWeight: 600 }}>{String(h.name ?? "")}</td>
                      <td className="num">{String(h.buy_date ?? "")}</td>
                      <td className="num">{String(h.sell_date ?? "")}</td>
                      <td className="right num">{String(h.shares ?? "")}</td>
                      <td className="right num">{typeof h.price === "number" ? h.price.toFixed(2) : "—"}</td>
                      <td className="right num up">{typeof h.strength === "number" ? h.strength.toFixed(2) : "—"}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </Panel>
        </>
      )}
    </div>
  );
}
