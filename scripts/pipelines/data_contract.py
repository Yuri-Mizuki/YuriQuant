"""数据湖与因子库契约体检 CLI（``daily_close`` 与 ``rebuild_panel_library`` 门禁）。

用法::

    python -m scripts.pipelines.data_contract                  # 全量体检（默认）
    python -m scripts.pipelines.data_contract --mode quick     # 日更快速体检（~2s）
    python -m scripts.pipelines.data_contract --strict-selection
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from research.data_contract import run_data_contract  # noqa: E402
from scripts.common.cli_common import setup_logging  # noqa: E402

log = setup_logging("data_contract")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="数据湖与因子库契约体检")
    ap.add_argument("--mode", default="full", choices=["quick", "full"])
    ap.add_argument("--strict-selection", action="store_true",
                    help="将历史旧臂 selection 里的排除因子残留也视为 FAIL")
    ap.add_argument("--json-out", default=None, help="可选：把结果写入 JSON 文件")
    args = ap.parse_args(argv)

    checks = run_data_contract(mode=args.mode, strict_selection=args.strict_selection)
    n_fail = 0
    for c in checks:
        tag = {"ok": "OK  ", "warn": "WARN", "fail": "FAIL"}[c.status]
        fn = {"ok": log.info, "warn": log.warning, "fail": log.error}[c.status]
        fn("[%s] %-26s | %s", tag, c.name, c.detail)
        if c.status == "fail":
            n_fail += 1

    if args.json_out:
        out_p = Path(args.json_out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "generated_at": datetime.now().isoformat(timespec="seconds"),
            "mode": args.mode,
            "ok": n_fail == 0,
            "checks": [c.to_dict() for c in checks],
        }
        out_p.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    return 1 if n_fail > 0 else 0


if __name__ == "__main__":
    raise SystemExit(main())
