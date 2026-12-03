"""因子可读公式提取 CLI（库层实现在 ``research.factor_lib.formula_extract``）。

用法::

    python -m scripts.factors.formula_extract --check
    python -m scripts.factors.formula_extract --show alpha191_159
    python -m scripts.factors.formula_extract --apply
"""
from __future__ import annotations

import argparse
from pathlib import Path

from data.atomic_io import write_csv_atomic
from research.factor_lib.formula_extract import (
    backfill_batch,
    formula_for,
)

__all__ = ["backfill_batch", "formula_for", "main"]


def main() -> None:
    ap = argparse.ArgumentParser(description="因子的可读公式提取（只读或回填 registry）")
    ap.add_argument("--dataset", default="all_a_2018_2026")
    ap.add_argument("--show", default="", help="打印指定因子（逗号分隔）的公式")
    ap.add_argument("--check", action="store_true", help="只统计覆盖率，不写盘")
    ap.add_argument("--apply", action="store_true", help="写回 registry.formula")
    args = ap.parse_args()

    if args.show:
        for nm in [s.strip() for s in args.show.split(",") if s.strip()]:
            f, src = formula_for(nm)
            print(f"### {nm}  [{src}]")
            print(f"  {f or '<无法提取>'}")
        return

    import pandas as pd

    from research.factor_library import FactorLibrary

    lib = FactorLibrary(dataset=args.dataset)
    base = Path(lib.root)
    if not (base / "registry.csv").exists():
        base = base / args.dataset
    reg_path = base / "registry.csv"
    reg = pd.read_csv(reg_path)

    rows = []
    for nm in reg["name"]:
        f, src = formula_for(str(nm))
        rows.append({"name": nm, "formula_new": f, "src": src})
    got = pd.DataFrame(rows)
    stat = got["src"].value_counts().to_dict()
    print(f"registry {len(reg)} 行 | ast {stat.get('ast', 0)} | "
          f"label {stat.get('label', 0)} | none {stat.get('none', 0)}")
    if "family" in reg.columns:
        print("\n按族（ast 覆盖）:")
        m = reg[["name", "family"]].merge(got, on="name")
        print(m.groupby("family")["src"].value_counts().unstack(fill_value=0).to_string())

    if args.check or not args.apply:
        print("\n（--check / 默认：不写盘；加 --apply 回填）")
        return

    import time
    old = (reg["formula"].fillna("").astype(str).str.strip()
           if "formula" in reg.columns else pd.Series([""] * len(reg)))
    # 🚨 「已有 formula 就跳过」会把**上一轮自动填的**也当手写保护起来，源码改了
    # 公式永远不更新（2026-11-13 实际踩到：第二次回填 0 行）。所以按来源分流：
    #   - ``formula_src == manual``：人写的，任何情况都不覆盖
    #   - ``formula_src ∈ {ast, label}``：脚本生成的，每跑一次都跟着源码刷新
    #   - 旧行（无 formula_src 但有 formula）：视为 manual —— 那是回填前的存量
    prev_src = (reg["formula_src"].fillna("").astype(str)
                if "formula_src" in reg.columns else pd.Series([""] * len(reg)))
    is_manual = (prev_src == "manual") | ((prev_src == "") & (old != ""))
    # 反解析失败但存量有值 ⇒ 存量就是手写（pap_* 那批），标 manual 留档
    new_src = got["src"].where(got["src"] != "none", "")
    new_src = new_src.where(~(is_manual & (new_src == "")), "manual")
    write = (~is_manual) & (got["formula_new"].fillna("") != "")
    reg["formula"] = got["formula_new"].fillna("").where(write, old)
    reg["formula_src"] = new_src.where(write | (new_src != ""), prev_src)
    reg.loc[is_manual & (reg["formula_src"].fillna("") == ""), "formula_src"] = "manual"

    changed = int((reg["formula"].fillna("") != old.fillna("")).sum())
    ts = time.strftime("%Y%m%d-%H%M%S")
    bak = reg_path.with_name(f"registry.csv.bak-formula-{ts}")
    reg.to_csv(bak, index=False, encoding="utf-8")
    write_csv_atomic(reg, reg_path)
    print(f"\n写入 {int(write.sum())} 行（其中内容变化 {changed} 行）；"
          f"保护手写 {int(is_manual.sum())} 行")
    print(f"备份 {bak.name}")
    chk = pd.read_csv(reg_path)
    print(f"复核: formula 非空 {int(chk['formula'].notna().sum())}/{len(chk)} | "
          f"来源分布 {chk['formula_src'].value_counts().to_dict()}")


if __name__ == "__main__":
    main()
