"""全A 5 分钟高频微结构因子面板（intraday 族，22 个）→ 并入 all_a_2018_2026。

数据源：``D:\\data\\parquet\\intraday\\min5_all_a_parts\\part_YYYY.parquet``（2018–2026 共 9 年，
8.7 GB，每日严格 48 根 5 分钟 bar：09:30..11:25 & 13:00..14:55）+ ``open_adj`` / ``close_adj``
（隔夜收益走后复权日线，100% 免疫除权跳变）。

实现：按年流式读取、按 20 个交易日分块将长表散射进 ``(D, N, 48)`` float32 张量，
全向量化 NumPy 计算每日 17 项高频微结构特征，再滚动 20 日 / 5 日平滑入库。
9 年 8.7 GB 全量耗时约 1~2 分钟，内存峰值 < 2 GB。

用法::

    python -m scripts.builders.build_alla_intraday_factors
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.builders import common  # noqa: E402
from scripts.common.cli_common import setup_logging  # noqa: E402

log = setup_logging("build_alla_intraday")
DATASET = "all_a_2018_2026"

#: A 股 5 分钟 K 线标准 48 个时点（HHMM）
BAR_HHMM: tuple[int, ...] = (
    930, 935, 940, 945, 950, 955, 1000, 1005, 1010, 1015, 1020, 1025,
    1030, 1035, 1040, 1045, 1050, 1055, 1100, 1105, 1110, 1115, 1120, 1125,
    1300, 1305, 1310, 1315, 1320, 1325, 1330, 1335, 1340, 1345, 1350, 1355,
    1400, 1405, 1410, 1415, 1420, 1425, 1430, 1435, 1440, 1445, 1450, 1455,
)
_HHMM_TO_BIN = np.full(1600, -1, dtype=np.int16)
for _i, _hm in enumerate(BAR_HHMM):
    _HHMM_TO_BIN[_hm] = _i

INTRADAY_LABELS: dict[str, str] = {
    "im_rv_20d": "日内5分钟已实现波动率·20日均值",
    "im_vol_of_vol_20d": "日内波动率变异系数·20日",
    "im_rsj_20d": "日内好坏波动率差(RSJ)·20日均值",
    "im_rskew_20d": "日内高频已实现偏度·20日均值",
    "im_rkurt_20d": "日内高频已实现峰度·20日均值",
    "im_ret_intra_20d": "纯日内收益累计·20日",
    "im_ret_intra_5d": "纯日内收益累计·5日",
    "im_ret_overnight_20d": "隔夜收益累计·20日(后复权)",
    "im_ret_open30_20d": "开盘30分钟收益累计·20日",
    "im_ret_close30_20d": "尾盘30分钟收益累计·20日",
    "im_am_pm_diff_20d": "上午减下午收益差累计·20日",
    "im_vwap_dev_20d": "收盘相对日内VWAP偏离·20日均值",
    "im_pv_corr_20d": "分钟价量相关性·20日均值",
    "im_pv_corr_std_20d": "分钟价量相关性波动·20日标准差",
    "im_ret_vol_corr_20d": "分钟收益与成交量相关性·20日均值",
    "im_up_vol_ratio_20d": "上涨Bar成交量占比·20日均值",
    "im_vol_open30_ratio_20d": "开盘30分钟成交量占比·20日均值",
    "im_vol_close30_ratio_20d": "尾盘30分钟成交量占比·20日均值",
    "im_vol_entropy_20d": "日内成交额分布熵·20日均值",
    "im_amihud_20d": "高频Amihud非流动性·20日均值",
    "im_smart_money_20d": "日内聪明钱VWAP偏离·20日均值",
    "im_smart_money_5d": "日内聪明钱VWAP偏离·5日均值",
}

_DAILY_KEYS: tuple[str, ...] = (
    "rv", "rsj", "rskew", "rkurt",
    "ret_intra", "ret_open30", "ret_close30", "am_pm_diff",
    "vwap_dev", "pv_corr", "ret_vol_corr",
    "up_vol_ratio", "vol_open30_ratio", "vol_close30_ratio",
    "vol_entropy", "amihud", "smart_money",
)


def _row_corr_3d(x: np.ndarray, y: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """向量化计算 ``(D, N, 48)`` 沿最后一个轴的 Pearson 相关系数（忽略 NaN）。"""
    cnt = valid.sum(axis=-1).astype(np.float64)
    x0 = np.where(valid, x, 0.0).astype(np.float64)
    y0 = np.where(valid, y, 0.0).astype(np.float64)
    mx = np.divide(x0.sum(axis=-1), cnt, out=np.zeros_like(cnt), where=cnt > 0)
    my = np.divide(y0.sum(axis=-1), cnt, out=np.zeros_like(cnt), where=cnt > 0)
    dx = np.where(valid, x0 - mx[..., None], 0.0)
    dy = np.where(valid, y0 - my[..., None], 0.0)
    num = (dx * dy).sum(axis=-1)
    den = np.sqrt((dx * dx).sum(axis=-1) * (dy * dy).sum(axis=-1))
    out = np.full(cnt.shape, np.nan, dtype=np.float32)
    ok = (cnt >= 12) & (den > 1e-12)
    out[ok] = (num[ok] / den[ok]).astype(np.float32)
    return out


def compute_block_features(
    open_: np.ndarray, C: np.ndarray, V: np.ndarray, A: np.ndarray,
) -> dict[str, np.ndarray]:
    """对 ``(D, N, 48)`` 5 分钟张量计算 17 项每日微结构特征（纯 NumPy，无前视）。"""
    D, N, B = C.shape
    valid_bar = np.isfinite(open_) & np.isfinite(C) & (open_ > 0) & (C > 0)
    bar_cnt = valid_bar.sum(axis=-1)
    tot_v = np.nansum(np.where(V > 0, V, 0.0), axis=-1)
    tot_a = np.nansum(np.where(A > 0, A, 0.0), axis=-1)
    day_ok = (bar_cnt >= 24) & (tot_v > 0) & (tot_a > 0)

    # Bar 收益（首根 close/open - 1，其余 close_b/close_{b-1} - 1，100% 同日无除权跳变）
    r = np.full((D, N, B), np.nan, dtype=np.float32)
    r[:, :, 0] = np.where(valid_bar[:, :, 0], C[:, :, 0] / open_[:, :, 0] - 1.0, np.nan)
    prev_c = C[:, :, :-1]
    ok_step = valid_bar[:, :, 1:] & np.isfinite(prev_c) & (prev_c > 0)
    r[:, :, 1:] = np.where(ok_step, C[:, :, 1:] / prev_c - 1.0, np.nan)
    r = np.clip(r, -0.25, 0.25)

    r_valid = np.isfinite(r)
    r0 = np.where(r_valid, r, 0.0).astype(np.float64)
    r2 = r0 * r0
    sum_r2 = r2.sum(axis=-1)
    n_r = r_valid.sum(axis=-1).astype(np.float64)

    # 1) 波动率与高阶矩（RV / RSJ / Skew / Kurt）
    rv = np.where(day_ok & (sum_r2 > 0), np.sqrt(sum_r2), np.nan).astype(np.float32)
    pos_r2 = np.where(r0 > 0, r2, 0.0).sum(axis=-1)
    neg_r2 = np.where(r0 < 0, r2, 0.0).sum(axis=-1)
    rsj = np.where(day_ok & (sum_r2 > 1e-12), (pos_r2 - neg_r2) / np.maximum(sum_r2, 1e-12), np.nan).astype(np.float32)
    sum_r3 = (r2 * r0).sum(axis=-1)
    sum_r4 = (r2 * r2).sum(axis=-1)
    rskew = np.where(
        day_ok & (sum_r2 > 1e-12) & (n_r >= 24),
        np.sqrt(n_r) * sum_r3 / np.maximum(sum_r2, 1e-12) ** 1.5,
        np.nan,
    ).clip(-10.0, 10.0).astype(np.float32)
    rkurt = np.where(
        day_ok & (sum_r2 > 1e-12) & (n_r >= 24),
        n_r * sum_r4 / np.maximum(sum_r2, 1e-12) ** 2,
        np.nan,
    ).clip(0.0, 50.0).astype(np.float32)

    # 2) 时段收益分解（同日无除权）
    def _seg_ret(o_arr: np.ndarray, c_arr: np.ndarray) -> np.ndarray:
        ok = day_ok & np.isfinite(o_arr) & np.isfinite(c_arr) & (o_arr > 0) & (c_arr > 0)
        return np.where(ok, c_arr / np.where(ok, o_arr, 1.0) - 1.0, np.nan).clip(-0.35, 0.35).astype(np.float32)

    ret_intra = _seg_ret(open_[:, :, 0], C[:, :, 47])
    ret_open30 = _seg_ret(open_[:, :, 0], C[:, :, 5])
    ret_close30 = _seg_ret(open_[:, :, 42], C[:, :, 47])
    ret_am = _seg_ret(open_[:, :, 0], C[:, :, 23])
    ret_pm = _seg_ret(open_[:, :, 24], C[:, :, 47])
    am_pm_diff = (ret_am - ret_pm).astype(np.float32)

    # 3) VWAP 偏离与量价耦合
    vwap_all = np.where(day_ok, tot_a / np.maximum(tot_v, 1e-12), np.nan)
    vwap_dev = np.where(
        day_ok & np.isfinite(C[:, :, 47]) & (vwap_all > 0),
        C[:, :, 47] / np.where(vwap_all > 0, vwap_all, 1.0) - 1.0,
        np.nan,
    ).clip(-0.25, 0.25).astype(np.float32)

    v_pos = np.where(np.isfinite(V) & (V >= 0), V, np.nan)
    pv_corr = _row_corr_3d(C, v_pos, valid_bar & np.isfinite(v_pos))
    ret_vol_corr = _row_corr_3d(r, v_pos, r_valid & np.isfinite(v_pos))

    v0 = np.where(np.isfinite(V) & (V > 0), V, 0.0).astype(np.float64)
    a0 = np.where(np.isfinite(A) & (A > 0), A, 0.0).astype(np.float64)
    up_vol_ratio = np.where(day_ok, np.where(r0 > 0, v0, 0.0).sum(axis=-1) / np.maximum(tot_v, 1e-12), np.nan).astype(np.float32)
    vol_open30_ratio = np.where(day_ok, v0[:, :, :6].sum(axis=-1) / np.maximum(tot_v, 1e-12), np.nan).astype(np.float32)
    vol_close30_ratio = np.where(day_ok, v0[:, :, 42:].sum(axis=-1) / np.maximum(tot_v, 1e-12), np.nan).astype(np.float32)

    # 4) 成交额熵 & 高频 Amihud
    p_a = a0 / np.maximum(tot_a[..., None], 1e-12)
    ent = -np.where(p_a > 1e-12, p_a * np.log(np.maximum(p_a, 1e-12)), 0.0).sum(axis=-1)
    vol_entropy = np.where(day_ok, ent, np.nan).astype(np.float32)

    illiq_ok = r_valid & (a0 > 0)
    illiq_cnt = illiq_ok.sum(axis=-1).astype(np.float64)
    illiq_sum = np.where(illiq_ok, np.abs(r0) / np.maximum(a0, 1.0), 0.0).sum(axis=-1)
    illiq_mean = np.divide(illiq_sum, illiq_cnt, out=np.full_like(illiq_cnt, np.nan), where=illiq_cnt > 0)
    amihud = np.where(day_ok & np.isfinite(illiq_mean), np.log1p(1e8 * np.maximum(illiq_mean, 0.0)), np.nan).astype(np.float32)

    # 5) 聪明钱因子（按 S_b = |r_b| / sqrt(V_b) 降序取前 20% 成交量的 VWAP / 全天 VWAP - 1）
    s_score = np.where(r_valid & (v0 > 0), np.abs(r0) / np.sqrt(np.maximum(v0, 1.0)), -1.0)
    order = np.argsort(-s_score, axis=-1)
    v_sorted = np.take_along_axis(v0, order, axis=-1)
    a_sorted = np.take_along_axis(a0, order, axis=-1)
    cum_v = np.cumsum(v_sorted, axis=-1)
    # 取累计量刚超过 20% 的前缀（至少含第 1 根聪明钱 bar）
    smart_mask = (cum_v - v_sorted) < (0.20 * tot_v[..., None])
    smart_v = np.where(smart_mask, v_sorted, 0.0).sum(axis=-1)
    smart_a = np.where(smart_mask, a_sorted, 0.0).sum(axis=-1)
    smart_vwap = np.where(smart_v > 0, smart_a / np.maximum(smart_v, 1e-12), np.nan)
    smart_money = np.where(
        day_ok & (smart_v > 0) & (vwap_all > 0),
        smart_vwap / np.where(vwap_all > 0, vwap_all, 1.0) - 1.0,
        np.nan,
    ).clip(-0.20, 0.20).astype(np.float32)

    return {
        "rv": rv,
        "rsj": rsj,
        "rskew": rskew,
        "rkurt": rkurt,
        "ret_intra": ret_intra,
        "ret_open30": ret_open30,
        "ret_close30": ret_close30,
        "am_pm_diff": am_pm_diff,
        "vwap_dev": vwap_dev,
        "pv_corr": pv_corr,
        "ret_vol_corr": ret_vol_corr,
        "up_vol_ratio": up_vol_ratio,
        "vol_open30_ratio": vol_open30_ratio,
        "vol_close30_ratio": vol_close30_ratio,
        "vol_entropy": vol_entropy,
        "amihud": amihud,
        "smart_money": smart_money,
    }


def _process_year_file(
    part_path: Path,
    cal_pos: dict[int, int],
    code_pos: dict[str, int],
    daily_bufs: dict[str, np.ndarray],
    block_days: int = 20,
) -> int:
    """流式读取单年 5 分钟 parquet，按 20 天分块写入预分配的 ``(T, N)`` 数组。"""
    t0 = time.time()
    df = pd.read_parquet(part_path, columns=["open", "close", "volume", "amount"])
    ts = pd.to_datetime(df.index.get_level_values(0))
    codes_raw = df.index.get_level_values(1)

    date_ns = pd.DatetimeIndex(ts.normalize()).as_unit("ns").asi8
    hhmm = (ts.hour.to_numpy(dtype=np.int16) * 100 + ts.minute.to_numpy(dtype=np.int16))
    bins = np.where((hhmm >= 0) & (hhmm < len(_HHMM_TO_BIN)), _HHMM_TO_BIN[np.clip(hhmm, 0, len(_HHMM_TO_BIN) - 1)], -1)

    # 映射股票与日期到全局矩阵下标（一次 vectorized map）
    n_codes = len(code_pos)
    c_idx = pd.Series(codes_raw).map(code_pos).fillna(-1).to_numpy(dtype=np.int32)
    uniq_dates, inv_d = np.unique(date_ns, return_inverse=True)
    d_global_map = np.array([cal_pos.get(int(d), -1) for d in uniq_dates], dtype=np.int32)
    d_global = d_global_map[inv_d]

    keep = (c_idx >= 0) & (d_global >= 0) & (bins >= 0)
    c_idx = c_idx[keep]
    d_global = d_global[keep]
    bins = bins[keep]
    o_val = df["open"].to_numpy(dtype=np.float32)[keep]
    c_val = df["close"].to_numpy(dtype=np.float32)[keep]
    v_val = df["volume"].to_numpy(dtype=np.float32)[keep]
    a_val = df["amount"].to_numpy(dtype=np.float32)[keep]
    del df, ts, codes_raw, date_ns, hhmm, keep, inv_d

    active_days = np.unique(d_global)
    n_done = 0
    for start in range(0, len(active_days), block_days):
        blk_days = active_days[start:start + block_days]
        D = len(blk_days)
        lo_d, hi_d = blk_days[0], blk_days[-1]
        sel = (d_global >= lo_d) & (d_global <= hi_d)
        dg_s = d_global[sel]
        loc_d = np.searchsorted(blk_days, dg_s)
        cc_s = c_idx[sel]
        bb_s = bins[sel]

        open_ = np.full((D, n_codes, 48), np.nan, dtype=np.float32)
        C = np.full((D, n_codes, 48), np.nan, dtype=np.float32)
        V = np.full((D, n_codes, 48), np.nan, dtype=np.float32)
        A = np.full((D, n_codes, 48), np.nan, dtype=np.float32)

        open_[loc_d, cc_s, bb_s] = o_val[sel]
        C[loc_d, cc_s, bb_s] = c_val[sel]
        V[loc_d, cc_s, bb_s] = v_val[sel]
        A[loc_d, cc_s, bb_s] = a_val[sel]

        feats = compute_block_features(open_, C, V, A)
        for k, arr in feats.items():
            daily_bufs[k][blk_days] = arr
        n_done += D

    log.info("  %s: %d 日处理完成 (%.1fs)", part_path.name, n_done, time.time() - t0)
    return n_done


def _synthesize_micro_panels(
    daily_bufs: dict[str, np.ndarray],
    cal_idx: pd.DatetimeIndex,
    codes: pd.Index,
    open_adj: pd.DataFrame | None,
    close_adj: pd.DataFrame,
) -> dict[str, pd.DataFrame]:
    """把 17 项日度微结构缓冲合成为 22 个滚动因子面板（离线/在线共用单一真源）。"""
    def _df(key: str) -> pd.DataFrame:
        return pd.DataFrame(daily_bufs[key], index=cal_idx, columns=codes, dtype=np.float32)

    if open_adj is not None:
        oa = open_adj.reindex(index=cal_idx, columns=codes).astype(np.float32)
        ca = close_adj.reindex(index=cal_idx, columns=codes).astype(np.float32)
        overnight_d = (oa / ca.shift(1) - 1.0).clip(-0.35, 0.35)
    else:
        overnight_d = pd.DataFrame(np.nan, index=cal_idx, columns=codes, dtype=np.float32)

    rv_d = _df("rv")
    pv_d = _df("pv_corr")
    intra_d = _df("ret_intra")
    sm_d = _df("smart_money")
    rv_mean20 = rv_d.rolling(20, min_periods=10).mean()
    rv_std20 = rv_d.rolling(20, min_periods=10).std()

    return {
        "im_rv_20d": rv_mean20,
        "im_vol_of_vol_20d": (rv_std20 / rv_mean20.replace(0.0, np.nan)),
        "im_rsj_20d": _df("rsj").rolling(20, min_periods=10).mean(),
        "im_rskew_20d": _df("rskew").rolling(20, min_periods=10).mean(),
        "im_rkurt_20d": _df("rkurt").rolling(20, min_periods=10).mean(),
        "im_ret_intra_20d": intra_d.rolling(20, min_periods=10).sum(),
        "im_ret_intra_5d": intra_d.rolling(5, min_periods=3).sum(),
        "im_ret_overnight_20d": overnight_d.rolling(20, min_periods=10).sum(),
        "im_ret_open30_20d": _df("ret_open30").rolling(20, min_periods=10).sum(),
        "im_ret_close30_20d": _df("ret_close30").rolling(20, min_periods=10).sum(),
        "im_am_pm_diff_20d": _df("am_pm_diff").rolling(20, min_periods=10).sum(),
        "im_vwap_dev_20d": _df("vwap_dev").rolling(20, min_periods=10).mean(),
        "im_pv_corr_20d": pv_d.rolling(20, min_periods=10).mean(),
        "im_pv_corr_std_20d": pv_d.rolling(20, min_periods=10).std(),
        "im_ret_vol_corr_20d": _df("ret_vol_corr").rolling(20, min_periods=10).mean(),
        "im_up_vol_ratio_20d": _df("up_vol_ratio").rolling(20, min_periods=10).mean(),
        "im_vol_open30_ratio_20d": _df("vol_open30_ratio").rolling(20, min_periods=10).mean(),
        "im_vol_close30_ratio_20d": _df("vol_close30_ratio").rolling(20, min_periods=10).mean(),
        "im_vol_entropy_20d": _df("vol_entropy").rolling(20, min_periods=10).mean(),
        "im_amihud_20d": _df("amihud").rolling(20, min_periods=10).mean(),
        "im_smart_money_20d": sm_d.rolling(20, min_periods=10).mean(),
        "im_smart_money_5d": sm_d.rolling(5, min_periods=3).mean(),
    }


def build_panels_from_store(
    cal_idx: pd.DatetimeIndex,
    codes: pd.Index,
    open_adj: pd.DataFrame | None,
    close_adj: pd.DataFrame,
    *,
    period: int = 5,
    pool: str = "all_a",
    tail_days: int | None = None,
) -> dict[str, pd.DataFrame]:
    """从 ``MinutePanelStore`` 增量/在线计算 22 个 5 分钟微结构因子（与全量同口径）。"""
    from data.intraday import MinutePanelStore

    store = MinutePanelStore.open(period, pool)
    # 20日滚动窗口 + 安全缓冲 = 25 日预热
    if tail_days is not None:
        n_win = min(len(cal_idx), int(tail_days) + 25)
        sub_idx = cal_idx[-n_win:]
    else:
        sub_idx = cal_idx
    begin_d = int(pd.Timestamp(sub_idx[0]).strftime("%Y%m%d"))
    end_d = int(pd.Timestamp(sub_idx[-1]).strftime("%Y%m%d"))

    T, N = len(sub_idx), len(codes)
    cal_pos = {int(pd.Timestamp(d).strftime("%Y%m%d")): i for i, d in enumerate(sub_idx)}
    store_codes = [str(c) for c in store.codes]
    code_pos = {str(c): i for i, c in enumerate(codes)}
    col_pairs = [(si, code_pos[c]) for si, c in enumerate(store_codes) if c in code_pos]
    src_idx = np.array([p[0] for p in col_pairs], dtype=np.int64)
    dst_idx = np.array([p[1] for p in col_pairs], dtype=np.int64)

    daily_bufs = {k: np.full((T, N), np.nan, dtype=np.float32) for k in _DAILY_KEYS}
    for chunk_days, block in store.iter_blocks(
        ("open", "close", "volume", "amount"),
        block_days=20, begin_date=begin_d, end_date=end_d,
    ):
        # block 字段为 [D, B, C_store] → 转置为 [D, C_store, B] 以复用 compute_block_features
        open_ = np.transpose(block["open"], (0, 2, 1)).astype(np.float32, copy=False)
        C = np.transpose(block["close"], (0, 2, 1)).astype(np.float32, copy=False)
        V = np.transpose(block["volume"], (0, 2, 1)).astype(np.float32, copy=False)
        A = np.transpose(block["amount"], (0, 2, 1)).astype(np.float32, copy=False)
        feats = compute_block_features(open_, C, V, A)
        row_pairs = [(ki, cal_pos[int(d)]) for ki, d in enumerate(chunk_days) if int(d) in cal_pos]
        if not row_pairs:
            continue
        r_src = np.array([p[0] for p in row_pairs], dtype=np.int64)
        r_dst = np.array([p[1] for p in row_pairs], dtype=np.int64)
        for k, arr in feats.items():
            daily_bufs[k][np.ix_(r_dst, dst_idx)] = arr[np.ix_(r_src, src_idx)]

    panels = _synthesize_micro_panels(daily_bufs, sub_idx, codes, open_adj, close_adj)
    lo_c, hi_c = common.CLIP["RATIO"]
    return {
        k: v.clip(lo_c, hi_c).reindex(index=cal_idx, columns=codes).astype(np.float32)
        for k, v in panels.items()
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="构建全A 5分钟高频微结构因子（22个）")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--block-days", type=int, default=20)
    args = ap.parse_args()

    from config import Config
    from research import alla_common as AC

    cache_root = Path(str(Config.cache()["root"]))
    lib_root = Path(str(Config.get()["factor_library"]["root"]))
    ds_dir = lib_root / DATASET
    parts_dir = cache_root / "intraday" / "min5_all_a_parts"
    parts = sorted(parts_dir.glob("part_*.parquet"))
    if not parts:
        raise FileNotFoundError(f"未找到 5 分钟数据分片：{parts_dir}")

    close_adj = common.load_close_adj()
    cal_idx, codes = close_adj.index, close_adj.columns
    T, N = len(cal_idx), len(codes)

    cal_pos = {int(ns): i for i, ns in enumerate(pd.DatetimeIndex(cal_idx).as_unit("ns").asi8)}
    code_pos = {str(c): i for i, c in enumerate(codes)}
    daily_bufs = {k: np.full((T, N), np.nan, dtype=np.float32) for k in _DAILY_KEYS}

    t_all = time.time()
    log.info("开始流式处理 %d 年 5 分钟数据 → (%d 日 × %d 股)...", len(parts), T, N)
    for p in parts:
        _process_year_file(p, cal_pos, code_pos, daily_bufs, block_days=args.block_days)

    open_adj_p = AC.BASE_DIR / "open_adj.parquet"
    open_adj = pd.read_parquet(open_adj_p) if open_adj_p.exists() else None
    panels = _synthesize_micro_panels(daily_bufs, cal_idx, codes, open_adj, close_adj)

    log.info("22 个日内高频微结构因子合成完毕（总提取 %.1fs），开始写入因子库...", time.time() - t_all)
    common.write_family_panels(
        ds_dir, panels,
        family="intraday", set_name="intraday",
        labels=INTRADAY_LABELS, close_adj=close_adj,
        clip=common.CLIP["RATIO"], resume=args.resume,
    )
    log.info("全A 5分钟微结构因子全部入库完成（总计 %.1fs）", time.time() - t_all)


if __name__ == "__main__":
    main()
