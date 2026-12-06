"""统一入口 ``scripts.live.yqcore`` 的 CLI 装配与只读查询测试。

覆盖：
1. 参数解析与两个子命令独立性（不真跑出榜/推进账本子进程）；
2. 持久化纸面账本快照只读定位与读取（不落盘、代码保持字符串、缺失报错）。
"""
from __future__ import annotations

import json

import pandas as pd
import pytest

from scripts.live.yqcore import build_parser, list_snapshots, load_snapshot


def test_requires_subcommand():
    """必须显式给子命令，不允许「不带参数就默认做点什么」。"""
    with pytest.raises(SystemExit):
        build_parser().parse_args([])


def test_rank_defaults_to_both_production_presets():
    """出榜缺省一次产两份榜：breadth 吃 _defv、K8 纸面账户吃 _solo。"""
    a = build_parser().parse_args(["rank"])
    assert a.preset == "dingban,focus"
    assert a.cmd == "rank"
    assert a.func.__name__ == "cmd_rank"


def test_rank_accepts_date_and_strict_status():
    a = build_parser().parse_args(
        ["rank", "--date", "20261109", "--strict-status", "--out-tag", "_solo"])
    assert a.date == "20261109"
    assert a.strict_status is True
    assert a.out_tag == "_solo"


def test_holdings_defaults_to_readonly():
    """🚨 holdings 默认必须只读（commit=False），防止随手一查就推进账本。"""
    a = build_parser().parse_args(["holdings"])
    assert a.commit is False
    assert a.cmd == "holdings"
    assert a.func.__name__ == "cmd_holdings"


def test_holdings_commit_is_opt_in():
    a = build_parser().parse_args(["holdings", "--commit", "--date", "20261201", "--capital", "100000"])
    assert a.commit is True
    assert a.date == "20261201"
    assert a.capital == pytest.approx(100000.0)


def test_holdings_all_flag():
    assert build_parser().parse_args(["holdings", "--all"]).all is True


def test_rank_forwards_preset_verbatim():
    """预设名的合法校验在 ``alla_daily_rank`` 内做（单一真源）。"""
    a = build_parser().parse_args(["rank", "--preset", "focus"])
    assert a.preset == "focus"


def test_two_subcommands_are_distinct():
    """两个子命令各自独立：holdings 没有 --preset，rank 没有 --all。"""
    r = build_parser().parse_args(["rank"])
    h = build_parser().parse_args(["holdings"])
    assert not hasattr(r, "all")
    assert not hasattr(h, "preset")
    assert r.func is not h.func


def test_paper_snapshot_readonly_lookup(tmp_path):
    """只读读取持久化纸面账本快照：按日期升序、代码保留前导零、缺失报错且不写盘。"""
    tier = "yqcore-focus-k8"
    for ds in ("20261102", "20261204"):
        (tmp_path / f"paper_{tier}_{ds}.json").write_text(
            json.dumps({"asof": ds, "equity": 102000.0, "n_holdings": 2}),
            encoding="utf-8",
        )
        pd.DataFrame([
            {"code": "000001.SZ", "shares": 1000, "mv": 50000.0},
            {"code": "600519.SH", "shares": 100, "mv": 52000.0},
        ]).to_csv(tmp_path / f"holdings_{ds}.csv", index=False)

    before = {p.name: p.stat().st_mtime for p in tmp_path.iterdir()}
    assert list_snapshots(tmp_path, tier=tier) == ["20261102", "20261204"]
    meta, df = load_snapshot("20261204", tmp_path, tier=tier)
    assert meta["equity"] == pytest.approx(102000.0)
    assert list(df["code"]) == ["000001.SZ", "600519.SH"]
    with pytest.raises(FileNotFoundError, match="20260901"):
        load_snapshot("20260901", tmp_path, tier=tier)
    after = {p.name: p.stat().st_mtime for p in tmp_path.iterdir()}
    assert after == before
