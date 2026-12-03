"""定版因子库健康度巡检 CLI（输出 JSON 供统一前端 web/ 展示）。

用法::

    # 默认秒级：只扫因子看板缓存 IC 序列，落盘 reports/monitoring/factor_health.json
    python -m scripts.reporting.monitor_factor_health

    # 给告警因子补面板覆盖率与单调性
    python -m scripts.reporting.monitor_factor_health --panel-mode alerted
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from scripts.common.cli_common import setup_logging  # noqa: E402

setup_logging("monitor_factor_health")

DEFAULT_DATASET = "all_a_2018_2026"


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="定版因子库健康度巡检（纯计算 + JSON 输出）")
    p.add_argument("--dataset", default=DEFAULT_DATASET)
    p.add_argument("--as-of", default=None, help="监控基准日 YYYYMMDD")
    p.add_argument("--window", type=int, default=None, help="近期短窗（默认 60d）")
    p.add_argument("--window-long", type=int, default=None, help="近期长窗（默认 252d）")
    p.add_argument("--panel-mode", default="none", choices=["none", "alerted", "all"])
    p.add_argument("--ic-source", default="auto", choices=["auto", "board", "evals"])
    p.add_argument("--board-cache", default=None)
    p.add_argument("--style-neutral-scope", default="none", choices=["none", "alerted", "all"])
    p.add_argument("--ledger-root", default=None)
    p.add_argument("--neutral-max", type=int, default=10)
    p.add_argument("--json", action="store_true", help="以 JSON 打印汇总")
    args = p.parse_args(argv)

    from monitoring.runner import run_monitoring

    summary = run_monitoring(
        dataset=args.dataset,
        window=args.window,
        window_long=args.window_long,
        as_of=args.as_of,
        ledger_root=args.ledger_root,
        style_neutral_scope=args.style_neutral_scope,
        ic_source=args.ic_source,
        board_cache_dir=args.board_cache,
        panel_mode=args.panel_mode,
        neutral_max=args.neutral_max,
    )

    if args.json:
        print(json.dumps(summary, ensure_ascii=False, indent=2, default=str))
    else:
        print(
            f"[health] 基准日 {summary['as_of']} · 纳入 {summary['n_factors']} 因子 · "
            f"critical {summary['n_critical']} · warning {summary['n_warning']} · "
            f"normal {summary['n_normal']} · 输出 {summary['json_path']}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
