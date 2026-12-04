"""全A公开因子面板重建（alpha101/158/191/360）→ all_a_2018_2026 数据集。

背景（2026-09-01）：因子库现有面板只覆盖 HS300 2022-2025；全A 2018~now 的
多年度滚动训练实验需要全截面、全历史的公因子面板。公因子全部为量价因子，
仅需日线 + 后复权因子即可重建，不依赖财务表。

与 build_alpha_factors.py 的差异（为何单开脚本）：
- 全A ~5500 股 × 2015~now 一次进内存逐因子计算（截面算子 cs_rank/行业中性化
  要求全截面在场，不能按股票分块）；每算完一个因子立即落盘 float32，
  峰值内存 ~2-3GB/进程，而不是 compute_alphaXXX 的全量 dict（~45GB 不可行）；
- **多进程并行**（--workers N）：按因子轮转分片，各进程独立加载基础面板
  （截面语义在每个因子内部不变，分片只是因子间并行）；
- 不做逐因子四配置回测评估（重），改为预计算 4 个 horizon 的日频 IC 缓存
  （ic_h{1,5,10,20}.parquet，date×factor），供实验的特征漏斗零 IO 复用；
- 轻量 registry.csv（覆盖/IC 均值），不进正式库监控流程。

口径与 build_alpha_factors 严格一致：
- 价格一律后复权（raw × backward_factor），vwap = amount/volume × bf；
- warmup：公式最大回看 250 日，数据从 2015-01 起，面板保留 keep_from(20160701)
  之后（首日即充分预热）；
- alpha101 IndNeutralize 用申万一级行业 PIT 面板（已有全A覆盖）；
- 与 alpha101 重复的 alpha191 因子在公式层已去重（skip 集逻辑沿用）。

用法:
    python scripts/builders/build_alla_alpha_panels.py                 # 单进程
    python scripts/builders/build_alla_alpha_panels.py --workers 6     # 6 进程并行
    python scripts/builders/build_alla_alpha_panels.py --workers 6 --resume
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from data.atomic_io import write_parquet_atomic  # noqa: E402

from scripts.common.cli_common import setup_logging  # noqa: E402

log = setup_logging("build_alla_alpha")

HORIZONS = (1, 5, 10, 20)
# IC 缓存抽稀：每 3 只取 1（截面 ~1800 只），均值 IC 精度足够特征筛选用
IC_CODE_STRIDE = 3


def load_alla_panels(warmup: int):
    """读 daily_all_a + backward_factor → 后复权 AlphaData 输入面板（float32）。"""
    from config import Config
    from data.cache import DataCache
    from data.industry import IndustryClassification
    from data.offline import OfflineQuietDataSource

    cache_root = Path(str(Config.cache()["root"]))
    daily = pd.read_parquet(cache_root / "daily_all_a.parquet")
    daily.index = daily.index.set_levels(
        daily.index.levels[0].normalize(), level=0)
    w0 = pd.Timestamp(str(warmup))
    daily = daily[daily.index.get_level_values(0) >= w0]
    log.info("日线 %d 行, %d 日 × %d 股（%s ~ %s）", len(daily),
             daily.index.get_level_values(0).nunique(),
             daily.index.get_level_values(1).nunique(),
             daily.index.get_level_values(0).min().date(),
             daily.index.get_level_values(0).max().date())

    d = daily.reset_index()
    d["date"] = d["date"].dt.normalize()

    def _panel(col: str) -> pd.DataFrame:
        return d.pivot(index="date", columns="code", values=col).sort_index()

    o, hi, lo, c = _panel("open"), _panel("high"), _panel("low"), _panel("close")
    v, amt = _panel("volume"), _panel("amount")

    bf = pd.read_parquet(cache_root / "backward_factor.parquet")
    bf = bf[[x for x in c.columns if x in bf.columns]]
    f = bf.reindex(index=c.index, columns=c.columns).ffill()
    n_no_bf = int(f.iloc[-1].isna().sum())
    for pnl in (o, hi, lo, c):
        pnl[:] = (pnl.values * f.values).astype(np.float32)
    vwap = ((amt / v).replace([np.inf, -np.inf], np.nan) * f).astype(np.float32)
    log.info("后复权完成: %d 股 × %d 日（%d 股无复权因子被置 NaN）",
             c.shape[1], len(c), n_no_bf)

    industry = None
    try:
        cache = DataCache(OfflineQuietDataSource())
        industry = IndustryClassification(cache, level=1).get_industry_panel(
            list(c.columns), c.index)
        if industry.isna().all().all():
            industry = None
        else:
            log.info("行业面板: 覆盖率 %.2f", industry.notna().mean().mean())
    except Exception as e:  # noqa: BLE001
        log.warning("行业面板不可用（%s），IndNeutralize 退化为恒等", str(e)[:80])

    panels = {"open": o.astype(np.float32), "high": hi.astype(np.float32),
              "low": lo.astype(np.float32), "close": c.astype(np.float32),
              "volume": v.astype(np.float32), "amount": amt.astype(np.float32),
              "vwap": vwap}
    return panels, industry, c.astype(np.float32)


from factor.alpha_base import collect_factor_fns, registry_lookup  # noqa: E402, F401


def _worker(wid: int, n_workers: int, warmup: int, keep_from: int,
            dataset: str, resume: bool, only: list[str] | None = None):
    """worker 进程：轮转分片计算因子 → panels/*.parquet + 分片统计/IC。"""
    from config import Config
    from factor.alpha_base import SET_LABELS, AlphaData
    from stats.ic import calc_ic_series

    t0 = time.time()
    lib_root = Path(str(Config.get()["factor_library"]["root"]))
    ds_dir = lib_root / dataset
    panels_dir = ds_dir / "panels"
    parts_dir = ds_dir / "ic_parts"
    panels_dir.mkdir(parents=True, exist_ok=True)
    parts_dir.mkdir(parents=True, exist_ok=True)

    all_fns = collect_factor_fns()
    names = sorted(all_fns)
    if only:
        # 定向补算（数据延长后只补落后的面板）。与 ``--only`` 语义一致的族 builder
        # 已有此开关，alpha 族此前没有 ⇒ 只能整族重算 798 个（约 40 分钟/6 进程）。
        unknown = sorted(set(only) - set(names))
        if unknown:
            raise SystemExit(f"--only 含未注册因子 {unknown[:5]}…（共 {len(unknown)}）")
        names = [n for n in names if n in set(only)]
        log.info("[w%d] --only 定向：候选 %d 个", wid, len(names))
    mine = [n for i, n in enumerate(names) if i % n_workers == wid]

    stats_path = ds_dir / f"factor_stats_w{wid}.jsonl"
    done: set[str] = set()
    if resume and stats_path.exists():
        done = {json.loads(line)["name"]
                for line in stats_path.read_text(encoding="utf-8").splitlines()
                if line.strip()}
    todo = [n for n in mine if n not in done]
    log.info("[w%d] 分片 %d 因子, 待算 %d（resume 跳过 %d）", wid, len(mine),
             len(todo), len(done) - len(todo) if done else 0)
    if not todo:
        return

    panels_px, industry, close_adj = load_alla_panels(warmup)
    d = AlphaData(panels_px, industry=industry)
    k0 = pd.Timestamp(str(keep_from))
    close_kept = close_adj.loc[close_adj.index >= k0]
    fwd = {h: close_kept.pct_change(h, fill_method=None).shift(-h) for h in HORIZONS}
    ic_stride_codes = close_kept.columns[::IC_CODE_STRIDE]

    ic_frames: dict[int, dict[str, pd.Series]] = {h: {} for h in HORIZONS}

    def _flush():
        for h in HORIZONS:
            df = pd.DataFrame(ic_frames[h])
            if len(df):
                df.index.name = "date"
                write_parquet_atomic(df.astype(np.float32), parts_dir / f"w{wid}_h{h}.parquet")

    n_done = 0
    for i, name in enumerate(todo, 1):
        setname, reg_name = all_fns[name]
        try:
            fn = registry_lookup(setname, reg_name)
            p = fn(d)
        except Exception as e:  # noqa: BLE001
            log.warning("[w%d] 因子 %s 计算失败: %s（跳过）", wid, name, str(e)[:120])
            continue
        # 先 replace 再 astype 会漏掉 float64 巨值（astype 溢出成 float32 inf），
        # 故 astype 之后再 replace（2026-09-01 alpha101_084/alpha191_017 教训）
        p = p.loc[p.index >= k0].astype(np.float32)
        p = p.replace([np.inf, -np.inf], np.nan)
        write_parquet_atomic(p, panels_dir / f"{name}.parquet")

        cov = float(p.notna().mean().mean())
        ic_means = {}
        for h in HORIZONS:
            ic = calc_ic_series(p[ic_stride_codes], fwd[h]).astype(np.float32)
            ic_frames[h][name] = ic
            ic_means[h] = float(ic.mean())
        row = {"name": name, "set": setname,
               "label": f"{SET_LABELS.get(setname, setname)} #{name.split('_')[-1]}",
               "coverage": cov,
               **{f"ic_mean_h{h}": ic_means[h] for h in HORIZONS}}
        with stats_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
        n_done += 1
        if i % 25 == 0:
            _flush()
            log.info("[w%d] %d/%d 最近: %s cov=%.2f ic_h1=%+.4f | %.0fs",
                     wid, i, len(todo), name, cov, ic_means[1], time.time() - t0)
    _flush()
    log.info("[w%d] 完成 %d 因子, 耗时 %.0fs", wid, n_done, time.time() - t0)


def _upsert_registry(ds_dir: Path, df: pd.DataFrame) -> None:
    """把本次 run 的统计行**并入** registry（只增不减 + 补齐元数据）。

    按 ``set`` 分组调用 ``FactorLibrary.upsert_rows(fill_missing_only=False)``：

    - ``source`` 前缀必须是集名（``alpha101:builders:<ds>`` —— `extend_factor_library`
      的路由键就是它），四族的 prefix 各不相同，所以必须**逐组**传；
    - 四族 ``family`` 同为「量价」，仍走 ``family_for_set`` 而不是写死；
    - ``fill_missing_only=False`` 是刻意的：本次 run 重算了面板，统计列必须刷新。
      stats 行只带 ``name/set/label/coverage/ic_mean_h*``，所以另外 5 个元数据字段
      必须由这里显式给出，否则整行替换会把它们洗成空（旧实现的实测后果：
      alpha 798 行的 source/family/kind/maturity/frequency **100% 空白**）。
    """
    from research.factor_library import FactorLibrary, family_for_set, source_for

    lib = FactorLibrary(root=ds_dir.parent, dataset=ds_dir.name)
    if Path(lib.root).resolve() != ds_dir.resolve():
        # 不再静默退回「全量覆盖」——那条路径正是本函数要根治的问题
        raise RuntimeError(
            f"registry 库根推断不一致（{lib.root} != {ds_dir}），"
            "拒绝写入；请检查 Config['factor_library']['root']")

    for set_name, sub in df.groupby("set", dropna=False, sort=True):
        set_str = "" if pd.isna(set_name) else str(set_name).strip()
        if not set_str:
            log.warning("registry: %d 行缺少 set 列，跳过（无法确定 source 前缀）",
                        len(sub))
            continue
        stat = lib.upsert_rows(
            sub.to_dict("records"),
            source=source_for(set_str, scope=ds_dir.name),
            family=family_for_set(set_str),
            kind="raw", maturity="experimental", frequency="日频",
            set_name=set_str,
            fill_missing_only=False,  # 本次重算的统计列必须覆盖旧值
        )
        log.info("[%s] registry: %d -> %d（新增 %d, 更新 %d）", set_str,
                 stat["before"], stat["after"], stat["added"], stat["updated"])


def upsert_ic_table(out_path: Path, new_df: pd.DataFrame) -> pd.DataFrame:
    """只增不减地并入 ``ic_h{h}.parquet``（与 ``_upsert_registry`` 同纪律）。

    2026-12-03 修：旧实现直接 ``write_parquet_atomic(merged, ic_h{h}.parquet)``
    会把非 alpha 族（fundamental/holder/alt/p5 等 338 列）整批冲掉，导致
    ``ic_h*`` 从 1136 列退化成 798 列。改为保留既有表中不在本次 run 内的列，
    再与新列按日期并集对齐后原子覆写。
    """
    new_df = new_df.copy()
    new_df.index = pd.DatetimeIndex(new_df.index)
    if out_path.exists():
        old = pd.read_parquet(out_path)
        old.index = pd.DatetimeIndex(old.index)
        keep_cols = [c for c in old.columns if c not in new_df.columns]
        if keep_cols:
            idx = old.index.union(new_df.index).sort_values()
            merged = pd.concat(
                [old[keep_cols].reindex(idx), new_df.reindex(idx)], axis=1)
        else:
            merged = new_df
    else:
        merged = new_df
    merged.index.name = "date"
    write_parquet_atomic(merged.astype(np.float32), out_path)
    return merged


def _merge_outputs(dataset: str, n_workers: int = 1):
    """合并各 worker 的统计与 IC 分片 → registry.csv + ic_h{h}.parquet。

    🚨 只合并**本次 run 的 worker 分片**（`range(n_workers)`），不用通配
    `w*_h{h}.parquet`。若用通配，上一次以不同 `--workers` 运行留下的残留分片会被
    一并合并 ⇒ 同一因子出现两列 ⇒ `to_parquet` 抛
    `ValueError: Duplicate column names found`（2026-10-16 实测：06:00 的
    `--workers 6` 留下 w1..w5，13:54 改成 `--workers 1` 只覆写 w0 却含全部 798
    因子 ⇒ 合并 798 + 5 份残片 = 重复列、全链在最后一步中止、2.3h 白算）。

    🚨 registry 写入必须**只增不减**（2026-10-27 修，见 :func:`_upsert_registry`）。
    旧实现 ``pd.DataFrame(rows).drop_duplicates(...).to_csv(ds_dir/"registry.csv")``
    是**全量覆盖**，两个后果：
    ① 把非 alpha 族（fundamental/altf/evt… 共 152 个）整批冲掉。而
       ``rebuild_panel_library._steps()`` 第 2 步就是本函数 —— 若链条在它之后、
       其余 14 个 builder 之前中断（10-16 断过一次），registry 只剩 798 行、7 个族
       的元数据全丢：面板文件还在，但 coverage 过滤 / 族统计 / ``list_all()``
       都看不到它们。跑完整链条才会"自愈"（798 + 152 重登 = 950），所以一直没暴露。
    ② alpha 798 行自己的 source/family/kind 每次都被洗空。
    """
    from config import Config
    lib_root = Path(str(Config.get()["factor_library"]["root"]))
    ds_dir = lib_root / dataset

    stat_files = [p for p in (ds_dir / f"factor_stats_w{i}.jsonl"
                              for i in range(n_workers)) if p.exists()]
    rows = []
    for p in stat_files:
        for line in p.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rows.append(json.loads(line))
    if not rows:
        log.warning("无统计产出")
        return
    df = pd.DataFrame(rows).drop_duplicates(subset="name", keep="last")
    _upsert_registry(ds_dir, df)
    for h in HORIZONS:
        parts = [p for p in (ds_dir / f"ic_parts/w{i}_h{h}.parquet"
                             for i in range(n_workers)) if p.exists()]
        if not parts:
            continue
        if len(parts) != n_workers:
            log.warning("ic_h%d 仅找到 %d/%d 个 worker 分片——缺失 worker 的因子"
                        "不会进 IC 表", h, len(parts), n_workers)
        merged = pd.concat([pd.read_parquet(p) for p in parts], axis=1)
        dup = merged.columns[merged.columns.duplicated()].unique().tolist()
        if dup:
            raise RuntimeError(
                f"ic_h{h} 合并出现 {len(dup)} 个重复列（如 {dup[:3]}）——"
                f"ic_parts/ 下有非本次 run 的残留分片，清理后重跑")
        merged.index.name = "date"
        final = upsert_ic_table(ds_dir / f"ic_h{h}.parquet", merged)
        log.info("ic_h%d: 本次 %d 因子 -> 合并后共 %d 因子 × %d 日",
                 h, merged.shape[1], final.shape[1], len(final))
    log.info("本次 run: %d 因子 | IC(h1) 中位数 %.4f, |IC|>0.01 的 %d 个",
             len(df), df["ic_mean_h1"].median(),
             int((df["ic_mean_h1"].abs() > 0.01).sum()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--warmup", type=int, default=20150101, help="计算起点（含预热）")
    ap.add_argument("--keep-from", type=int, default=20160701,
                    help="面板保留起点（之后为可用因子值）")
    ap.add_argument("--dataset", default="all_a_2018_2026")
    ap.add_argument("--resume", action="store_true", help="跳过已完成的因子")
    ap.add_argument("--workers", type=int, default=1, help="并行进程数")
    ap.add_argument("--only", nargs="+", default=None,
                    help="只构建指定因子（数据延长后定向补算用）")
    args = ap.parse_args()

    t0 = time.time()
    if args.workers <= 1:
        _worker(0, 1, args.warmup, args.keep_from, args.dataset, args.resume,
                args.only)
    else:
        ctx = mp.get_context("spawn")
        procs = [ctx.Process(target=_worker_proc, name=f"alpha-w{w}",
                             args=(w, args.workers, args.warmup, args.keep_from,
                                   args.dataset, args.resume, args.only))
                 for w in range(args.workers)]
        for p in procs:
            p.start()
        for p in procs:
            p.join()
        failed = [p.name for p in procs if p.exitcode not in (0, None)]
        if failed:
            raise RuntimeError(f"worker 异常退出: {failed}")
    _merge_outputs(args.dataset, args.workers)
    log.info("全部完成, 耗时 %.0fs", time.time() - t0)


def _worker_proc(wid, n_workers, warmup, keep_from, dataset, resume,
                 only=None):
    """spawn 入口：独立进程内跑 worker（异常时非零退出）。"""
    try:
        _worker(wid, n_workers, warmup, keep_from, dataset, resume, only)
    except Exception:  # noqa: BLE001
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
