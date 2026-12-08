"""yqcore-focus-k8 生产入口：出榜 / 看持仓，两个独立子命令

- ``rank``（出榜）：每日盘后调用 ``scripts.pipelines.alla_daily_rank``；
- ``holdings``（看持仓）：默认**只读**查询持久化增量账本（``reports/yqcore/live/paper/``），
  显式传 ``--commit`` 时调用 ``scripts.live.paper_run`` 推进账本到最新交易日。

用法
----
    # 功能一：出榜（每天盘后）
    python -m scripts.live.yqcore rank
    python -m scripts.live.yqcore rank --date 20261109
    python -m scripts.live.yqcore rank --preset dingban

    # 功能二：看持仓（默认只读，不写文件）
    python -m scripts.live.yqcore holdings
    python -m scripts.live.yqcore holdings --all
    python -m scripts.live.yqcore holdings --date 20261204

    # 推进纸面账本（有副作用）
    python -m scripts.live.yqcore holdings --commit
    python -m scripts.live.yqcore holdings --commit --capital 100000
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
PAPER_DIR = ROOT / "reports" / "yqcore" / "live" / "paper"
DEFAULT_TIER = "yqcore-focus-k8"


def _run(module: str, argv: list[str], label: str) -> int:
    """以子进程跑子功能（两个既有脚本各有独立 CLI，不重复实现其逻辑）。"""
    cmd = [sys.executable, "-m", module, *argv]
    print(f"[{label}] {' '.join(cmd)}\n", flush=True)
    return subprocess.call(cmd, cwd=str(ROOT))


def tier_paper_dir(tier: str = DEFAULT_TIER, paper_dir: Path | None = None) -> Path:
    """与 ``paper_run._tier_out_dir`` 严格一致：K8 落根目录，其余档位落 ``<paper_dir>/<tier>``。"""
    base = paper_dir or PAPER_DIR
    return base if tier == DEFAULT_TIER else (base / tier)


def list_snapshots(paper_dir: Path | None = None, tier: str = DEFAULT_TIER) -> list[str]:
    """返回持久化纸面账本已落盘的快照日期（YYYYMMDD，升序）。"""
    d = tier_paper_dir(tier, paper_dir)
    if not d.exists():
        return []
    prefix = f"paper_{tier}_"
    out = []
    for p in d.glob(f"{prefix}*.json"):
        ds = p.stem[len(prefix):]
        if len(ds) == 8 and ds.isdigit():
            out.append(ds)
    return sorted(out)


def load_snapshot(ds: str, paper_dir: Path | None = None,
                  tier: str = DEFAULT_TIER) -> tuple[dict, pd.DataFrame]:
    """只读加载指定快照日的元信息与持仓表。"""
    d = tier_paper_dir(tier, paper_dir)
    meta_p = d / f"paper_{tier}_{ds}.json"
    hold_p = d / f"holdings_{ds}.csv"
    if not meta_p.exists() and not hold_p.exists():
        raise FileNotFoundError(f"没有 {ds} 这一期的纸面快照：{d}")
    meta = json.loads(meta_p.read_text(encoding="utf-8")) if meta_p.exists() else {}
    df = pd.read_csv(hold_p, dtype={"code": str}) if hold_p.exists() else pd.DataFrame()
    return meta, df


# ---------------------------------------------------------------------------
# 功能一：出榜
# ---------------------------------------------------------------------------
def cmd_rank(args: argparse.Namespace) -> int:
    argv: list[str] = []
    if args.date:
        argv += ["--date", args.date]
    argv += ["--preset", args.preset]
    if args.out_tag:
        argv += ["--out-tag", args.out_tag]
    if args.log_file:
        argv += ["--log-file", args.log_file]
    if args.strict_status:
        argv += ["--strict-status"]
    return _run("scripts.pipelines.alla_daily_rank", argv, "rank")


# ---------------------------------------------------------------------------
# 功能二：看持仓 / 推进账本
# ---------------------------------------------------------------------------
def cmd_holdings(args: argparse.Namespace) -> int:
    if args.commit:
        argv: list[str] = ["--tier", args.tier]
        if args.date:
            argv += ["--asof", args.date]
        if args.capital is not None:
            argv += ["--capital", str(args.capital)]
        if args.overlay is not None:
            argv += ["--overlay", args.overlay]
        return _run("scripts.live.paper_run", argv, "holdings --commit")

    # 默认只读查询持久化纸面账本快照
    snaps = list_snapshots(tier=args.tier)
    if not snaps:
        print(f"未找到 {args.tier} 纸面账本快照（{tier_paper_dir(args.tier)}）；"
              f"请先运行 `python -m scripts.live.yqcore holdings --tier {args.tier} --commit`",
              file=sys.stderr)
        return 1

    if args.all:
        print(f"{args.tier} 纸面快照一览（共 {len(snaps)} 期）：")
        for ds in snaps[-30:]:
            meta, _ = load_snapshot(ds, tier=args.tier)
            ret = meta.get("portfolio_ret")
            ret_s = f"{ret * 100:+.2f}%" if isinstance(ret, (int, float)) else "—"
            eq = meta.get("equity")
            eq_s = f"{eq:,.0f}" if isinstance(eq, (int, float)) else "—"
            print(f"  {ds}  权益={eq_s:>10s}  持仓={meta.get('n_holdings', '—')}只  累计={ret_s}")
        return 0

    ds = args.date or snaps[-1]
    meta, df = load_snapshot(ds, tier=args.tier)
    print(f"[{args.tier}] 快照日 {meta.get('asof', ds)} | 信号日 {meta.get('signal_date') or '—'} "
          f"| 最后成交 {meta.get('exec_date') or '—'} | 权益 {meta.get('equity', '—')} "
          f"| 现金 {meta.get('cash', '—')}")
    if df.empty:
        print("（当前空仓）")
    else:
        print(df.to_string(index=False))
    return 0


# ---------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="yqcore",
        description="yqcore-focus-k8 生产入口（出榜 / 看持仓，两功能独立）",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    sub = ap.add_subparsers(dest="cmd", required=True)

    r = sub.add_parser("rank", help="功能一：出榜（每日，落盘 ranking_<ds>.csv）")
    r.add_argument("--date", default=None, metavar="YYYYMMDD",
                   help="预测日；缺省 = 缓存最新交易日（出榜不拉数，数据由 daily_close 负责）")
    r.add_argument("--preset", default="dingban,focus",
                   help="口径预设，逗号分隔（缺省 = 出齐两份榜：_defv + _solo）")
    r.add_argument("--out-tag", default=None, help="产物目录后缀，如 _solo")
    r.add_argument("--log-file", default=None, help="日志文件路径")
    r.add_argument("--strict-status", action="store_true",
                   help="状态表断更时中止出榜而非降级")
    r.set_defaults(func=cmd_rank)

    h = sub.add_parser("holdings", help="功能二：看持仓（默认只读，--commit 推进纸面账本）")
    h.add_argument("--tier", default=DEFAULT_TIER, help="策略档位（默认 yqcore-focus-k8）")
    h.add_argument("--date", default=None, metavar="YYYYMMDD",
                   help="快照日或推进目标日；缺省 = 最新一期")
    h.add_argument("--all", action="store_true", help="列出全部快照期次一览")
    h.add_argument("--commit", action="store_true",
                   help="推进纸面账本（调用 scripts.live.paper_run）")
    h.add_argument("--capital", type=float, default=None, help="--commit 时初始资金")
    h.add_argument("--overlay", default=None, help="--commit 时覆盖 overlay 规则")
    h.set_defaults(func=cmd_holdings)

    return ap


def main() -> None:
    args = build_parser().parse_args()
    raise SystemExit(args.func(args))


if __name__ == "__main__":
    main()
