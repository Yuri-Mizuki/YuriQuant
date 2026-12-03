import { useState } from "react";
import type { LiveData } from "../types";
import { fmtMoney, fmtPct, fmtSignedPct, kindLabel, signClass } from "../utils/format";

interface Props {
  live: LiveData;
}

export function LivePage({ live }: Props) {
  const [activeKey, setActiveKey] = useState(live.accounts[0]?.key || "");
  const acc = live.accounts.find((a) => a.key === activeKey) || live.accounts[0];

  if (!acc) {
    return (
      <div className="panel">
        <p className="muted">暂无模拟持仓账户数据。</p>
      </div>
    );
  }

  return (
    <div>
      <div className="page-head">
        <div>
          <h1 className="page-title">模拟持仓</h1>
          <p className="page-sub">已开立的纸面实盘账户实时持仓与最新重估水位</p>
        </div>
        <div className="controls">
          {live.accounts.map((a) => (
            <button
              key={a.key}
              className={`btn ${a.key === acc.key ? "active" : ""}`}
              onClick={() => setActiveKey(a.key)}
            >
              {a.label}
            </button>
          ))}
        </div>
      </div>

      {acc.kind === "alpha" && (
        <>
          <div className="grid-kpi">
            <div className="kpi-box">
              <div className="kpi-label">信号日 / 建仓日</div>
              <div className="kpi-val num" style={{ fontSize: 16 }}>
                {String(acc.meta.signal_date || "—")} / {String(acc.meta.exec_date || "—")}
              </div>
            </div>
            <div className="kpi-box">
              <div className="kpi-label">最新重估日</div>
              <div className="kpi-val num" style={{ fontSize: 16 }}>
                {String(acc.meta.mark_date || "—")}
              </div>
            </div>
            <div className="kpi-box">
              <div className="kpi-label">本期组合收益</div>
              <div className={`kpi-val num ${signClass(acc.meta.portfolio_ret)}`}>
                {fmtSignedPct(acc.meta.portfolio_ret)}
              </div>
            </div>
            <div className="kpi-box">
              <div className="kpi-label">本金 / 现金占比</div>
              <div className="kpi-val num" style={{ fontSize: 16 }}>
                {fmtMoney(acc.meta.capital)} · {fmtPct(acc.meta.cash_ratio, 1)}
              </div>
            </div>
            <div className="kpi-box">
              <div className="kpi-label">持仓只数</div>
              <div className="kpi-val num">{String(acc.meta.n_holdings ?? acc.holdings.length)}</div>
            </div>
          </div>

          <div className="panel">
            <div className="panel-head">
              <h2 className="panel-title">当前持仓明细</h2>
              <span className={`badge ${acc.kind}`}>{kindLabel(acc.kind)}</span>
            </div>
            <div className="table-wrap">
              <table className="dt">
                <thead>
                  <tr>
                    <th>排名</th>
                    <th>代码</th>
                    <th>名称</th>
                    <th>行业</th>
                    <th className="right">股数</th>
                    <th className="right">成交价</th>
                    <th className="right">最新价</th>
                    <th className="right">市值</th>
                    <th className="right">实际权重</th>
                    <th className="right">区间收益</th>
                    <th className="right">盈亏(元)</th>
                  </tr>
                </thead>
                <tbody>
                  {acc.holdings.map((h, i) => (
                    <tr key={i}>
                      <td className="num muted">#{String(h.rank ?? "")}</td>
                      <td className="num">{String(h.code ?? "")}</td>
                      <td style={{ fontWeight: 600 }}>{String(h.name ?? "")}</td>
                      <td>{String(h.industry ?? "")}</td>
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
          </div>
        </>
      )}

      {acc.kind === "etf" && (
        <div className="panel">
          <div className="panel-head">
            <h2 className="panel-title">
              ETF 目标配置（信号日 {String(acc.meta.signal_date || "—")} · 调仓日{" "}
              {String(acc.meta.asof_rebalance || "—")}）
            </h2>
            <span className="badge etf">池规模 {String(acc.meta.pool_size || 50)}</span>
          </div>
          <div className="table-wrap">
            <table className="dt">
              <thead>
                <tr>
                  <th>代码</th>
                  <th>名称</th>
                  <th>类别</th>
                  <th className="right">目标权重</th>
                  <th className="right">金额(万)</th>
                  <th className="right">60日日均额(亿)</th>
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
                    <td>{String(h.category ?? "")}</td>
                    <td className="right num" style={{ fontWeight: 700 }}>{String(h.weight ?? "")}</td>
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
        </div>
      )}

      {acc.kind === "event" && (
        <>
          <div className="grid-kpi">
            <div className="kpi-box">
              <div className="kpi-label">更新日期</div>
              <div className="kpi-val num" style={{ fontSize: 16 }}>{String(acc.meta.asof || "—")}</div>
            </div>
            <div className="kpi-box">
              <div className="kpi-label">总本金</div>
              <div className="kpi-val num">{fmtMoney(acc.meta.capital)}</div>
            </div>
            <div className="kpi-box">
              <div className="kpi-label">剩余现金</div>
              <div className="kpi-val num">{fmtMoney(acc.meta.cash)}</div>
            </div>
            <div className="kpi-box">
              <div className="kpi-label">在途事件持仓</div>
              <div className="kpi-val num">{String(acc.meta.n_positions ?? acc.holdings.length)}</div>
            </div>
          </div>
          <div className="panel">
            <div className="panel-head">
              <h2 className="panel-title">董监高增持在途持仓</h2>
            </div>
            <div className="table-wrap">
              <table className="dt">
                <thead>
                  <tr>
                    <th>代码</th>
                    <th>名称</th>
                    <th>买入日</th>
                    <th>计划卖出日</th>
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
          </div>
        </>
      )}
    </div>
  );
}
