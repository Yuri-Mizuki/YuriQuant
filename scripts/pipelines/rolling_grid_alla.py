"""全A多年度滚动训练实验：horizon × 调仓频率 × 模型/超参 × 年份（2018~now）。

模拟真实预测场景：对每个目标年份 Y，特征选择与模型训练只使用 Y 年之前的
数据（walk-forward 前推 + embargo 隔离），逐年滚动产生 OOS 预测，拼接成
2018~今的连续样本外信号，再按不同组合参数（调仓频率/中性化/持仓集中度）
做向量化回测，产出分年收益曲线与绩效指标。

数据与因子（2026-09-01 就位）：
- 全A日线 2015~now（scripts/builders/fetch_alla_history.py 回填）；
- 公因子面板 alpha101/158/191/360 共 ~790 个（scripts/builders/build_alla_alpha_panels.py
  重建于 all_a_2018_2026 数据集，含 4 个 horizon 的日频 IC 缓存）；
- 风格中性化协变量：市值（equity_structure × 未复权 close）+ 申万一级行业
  + 动量/波动/换手（build_style_covariates）；
- 可执行性掩码：涨跌停封板/停牌/ST（2019 起，2018 缺状态表按可交易处理）。

实验网格：
- horizon ∈ {1, 5, 10, 20}；调仓频率：h1×{D,W,M}，h5/h10×M，h20×双月(2M)；
- 模型：{ridge, gbdt, ranker} 全 horizon；{gbdt_fast, gbdt_deep, 窗口750 变体}
  仅 h=1（超参/训练窗口敏感性）；
- 组合变体：风格中性化 on/off × TopFrac {20%, 10%}；
- 基准：上证指数 000001.SH + 全A等权。

纪律与诚实披露：
- 每年特征选择只用当年之前 500 交易日 IC 窗口 + 覆盖率 + 相关去冗余；
- 滚动训练 embargo=horizon，训练段严格早于测试折（forward_roll_folds 保证）；
- 本实验为**验证型网格**（全量报告，不挑赢家）；模型超参沿用项目固化默认，
  不在本数据上重新调参，避免二次数据窥探。

用法（--preproc 未指定时回退 zscore 对照臂并告警；--preproc ortho 直写
reports/alla_rolling_ortho/，重跑既有臂须配 --out-tag 防覆盖）:
    python scripts/pipelines/rolling_grid_alla.py --preproc ortho --stage all        # 全流程（断点续跑）
    python scripts/pipelines/rolling_grid_alla.py --stage prep                       # _base 重建（与 --preproc 无关）
    python scripts/pipelines/rolling_grid_alla.py --preproc ortho --stage predict --horizons 1
    python scripts/pipelines/rolling_grid_alla.py --preproc ortho --stage backtest
    python scripts/pipelines/rolling_grid_alla.py --preproc ortho --stage all --quick # 冒烟：1年×h1×gbdt
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from backtest import calendar as CAL  # noqa: E402
from config import Config  # noqa: E402
from data.atomic_io import write_parquet_atomic  # noqa: E402
from research.alla_common import (  # noqa: E402
    FUNDAMENTAL_FAMILY_SETS,
    FeatureStore,
    ann,
    ds_root,
    existence_mask,
    fundind_dirs,
    load_base,
    load_same_day_masks,
    res_metrics,
)
from research.alla_common import (  # noqa: E402
    rank_average as _rank_average,
)
from research.alla_common import (  # noqa: E402
    yearly_rows as _yearly_rows,
)
from scripts.common.cli_common import setup_logging  # noqa: E402
from stats.ic import calc_ir, ic_stats  # noqa: E402

log = setup_logging("rolling_grid_alla")

# ---------------------------------------------------------------------------
# 实验配置（单一真源）
# ---------------------------------------------------------------------------
OUT = Path("reports") / "alla_rolling"
PANELS_DIR: Path | None = None   # --preproc ortho 时指向 panels_neu 中性化面板
# --preproc mixed：基本面/股东族逐因子指向 panels_neu，量价仍用 panels（混合口径）
NAME_DIR: dict[str, Path] | None = None
PANEL_BEGIN = 20160701          # 因子面板起点（预热后）
YEARS = list(range(2018, 2027))  # 目标年份（最后一年到数据末端，为部分年）
HORIZONS = [1, 5, 10, 20]

from config import Config as _Config  # noqa: E402
_MP_CFG = _Config.get().get("model_portfolio") or {}

N_FOLDS = int(_MP_CFG.get("n_folds", 4))                # 年内再训练折数（真源=settings.yaml）
N_FOLDS_LONG = 2                                        # h>=10 用半年度再训练（长视野信号无需季度重训）
MIN_TRAIN = int(_MP_CFG.get("min_train", 250))          # 最少训练日（~1 年，真源=settings.yaml）
DEFAULT_WINDOW = int(_MP_CFG.get("train_window", 500))  # 默认滚动训练窗（~2 年，真源=settings.yaml）
QUALITY_WINDOW = int(_MP_CFG.get("quality_window", 500))# 特征选择 IC 质量窗（~2 年，真源=settings.yaml）
MAX_FEATURES = 50
#: 质量窗内非 NaN IC 的最少天数（替代旧覆盖率门槛）。
#: 覆盖率混了上市前/退市后/结构性缺失，不是质量门槛；稀疏事件因子只要在
#: 有效日上有足够证据就可以竞争。低于此天数 = 证据不足，不进候选池。
MIN_IC_DAYS = 60
DPP_SIGMA = 0.2                    # DPP 相似度核带宽（研报/项目正典默认）
DEDUP_TOP_CANDIDATES = 150      # 进入 DPP 去冗余的候选数
#: 基本面慢变量族保留席位数（IC 弱于量价，避免被 DPP 质量项边缘化）
RESERVED_FUNDAMENTAL_SLOTS = 8

# ---------------------------------------------------------------------------
# 另类数据族（2026-09-12 接入）：事件 / 资金流(含两融) / 停牌状态
# 双重原因使其永远进不了 |IC| 前 150 候选池：
#   ① IC 量级 0.02~0.04，而量价 |IC| 前 150 门槛 ~0.05；
#   ② 覆盖率天然低（龙虎榜/大宗/停牌是稀疏事件，全A 覆盖 2%~40%）——旧
#      MIN_COVERAGE 门槛会误杀 IC 最强的 lhb_count_20d（已删除）。
# 故单列保留席位；席位按子族轮转避免强者独占。覆盖率不再是门槛，统一按
# 质量窗内有效 IC 天数（MIN_IC_DAYS）判断证据是否充足。
# ---------------------------------------------------------------------------
ALT_EVENT_SETS = {
    "notice_sue", "notice_profit_ttm", "notice_forecast_hit",
    "express_profit_yoy", "express_rev_yoy", "express_reporting",
    "unlock_ratio_20d", "sue_notice_cs", "sue_notice_20d",
    "sue_express_cs", "sue_express_20d",
}
ALT_FLOW_SETS = {
    "lhb_net_buy", "lhb_count_20d", "lhb_net_20d",
    "block_amt_20d", "block_vol_20d", "block_disc_1d", "block_disc_20d",
    "block_prem_20d", "margin_bal_chg_5d", "margin_bal_chg_20d",
    "financing_chg_1d", "securities_chg_1d",
}
ALT_STATUS_SETS = {
    "suspend_ratio_60d", "suspend_count_60d", "is_st", "st_days", "limit_pos",
}
ALT_SUBFAMILIES = (ALT_EVENT_SETS, ALT_FLOW_SETS, ALT_STATUS_SETS)
ALT_FAMILY_SETS = ALT_EVENT_SETS | ALT_FLOW_SETS | ALT_STATUS_SETS
RESERVED_ALT_SLOTS = 6          # 另类族保留席位（3 子族各 2 席）

# 消融开关：False 时 A+B 完全退出候选池/保留席位（对照组=纯量价）。--ablation 置 False，
# 并把 OUT 重定向到独立目录，保证两组除「是否有基本面族」外全部同口径。
INCLUDE_FUNDAMENTAL = True
# 另类数据族开关：False 时事件/资金流/状态族退出候选池与保留席位
# （复现 2026-09-12 之前的「量价+基本面」口径时置 False）。
INCLUDE_ALT = True
# 特征硬剔除表（消融臂，2026-09-17 接入）：名字进此集合的特征在 select 阶段
# 被完全排除（候选池 + 全部保留席位）。默认空集 = 主实验零改动。
# 首次用途：量化 limit_pos（封板位置）的 OOS 净贡献——P0 已证其在可交易口径下
# |IC| 反而放大（−0.0515 / t=−20.2），须用同口径消融臂而非事后归因。
# CLI: --exclude-features limit_pos [--out-tag nolp]
EXCLUDE_FEATURES: set[str] = set()

# 特征强制入模表（E4 换注入方式，2026-09-27）：名字进此集合的特征在 select
# 阶段**绕过候选池竞争**（|IC| top-150 + DPP）直接追加进最终特征集——用于检验
# "交互类因子在池竞争下进不了候选池，但强制入模是否有增量"（批次 6 E4 后续）。
# 加载路径：这类因子若只有 panels/ 原始版（构造型 zscore，无需中性化），main 里
# 会为它们设 NAME_DIR -> panels，与 ortho 的 panels_neu 共存。
# CLI: --force-features e4_bp_x_mom_20,... [--out-tag e4force]
FORCE_FEATURES: tuple[str, ...] = ()

# 模型子集过滤（2026-10-26）：只跑指定模型（名字取自 _build_model_grid）。
# 用于「特征增量 A/B」这类只需比一个模型（生产 = gbdt）的实验，避免为
# 7 个 h1 变体各付一遍滚动训练成本。默认空元组 = 全网格，零回归。
# CLI: --models gbdt [--out-tag jqamt]
MODEL_FILTER: tuple[str, ...] = ()

#: ``--years``：**增量续跑**时只重算这些年份，其余年份沿用既有 pred 面板
#: （拼接后整块重写）。为什么需要：`_predict_fp` 里不含数据末端日期 ⇒ 数据
#: 向后延长（如 09-23 → 11-06）时指纹仍匹配，`--stage predict` 会静默跳过，
#: pred 就永远停在旧日期；而全量重训 9 年 × 4 视野约 2–3 小时，只为最后 6 周。
#: 安全前提：训练窗 = 折起点前 ``max_train`` 日（500），追加未来数据不会改变
#: 任何历史折的训练集 ⇒ 早年份预测不变，只补最后一年是等价的（见
#: ``tests/test_rolling_incremental.py`` 的折集合断言）。
PREDICT_YEARS: list[int] | None = None

#: ``--force-predict``：忽略指纹跳过、强制重训所选年份（全量传此开关）。
FORCE_PREDICT = False

# 训练标签口径（2026-09-17 接入，P0 报告 §六 P1-a 的治本项）：
#   False（默认）= 标签 = 全样本前瞻收益截面 rank —— 主实验现行口径，零回归；
#   True         = 标签掩掉"买不进的样本"（T+1 成交口径 tradable_mask 为 False
#                  处置 NaN，等价于从训练集剔除）。
# 为什么需要：无掩码时标签把"T 日封涨停 → T+1 继续封板"的**买不进**收益当监督
# 信号，模型学出"高封板位置 → 高收益"的纸面关系（limit_pos 可交易口径 IC 为负
# 却拿到 Top1 权重；reports/limit_pos/tradable_p0/report.md）。治本位置在标签层。
# CLI: --tradable-labels（须配 --out-tag 防覆盖主实验产物）
USE_TRADABLE_LABELS: bool = False

# 标签工程三臂（2026-10-04 立项，TODO_ARCHIVE 册Ⅱ §二 标签工程双论文转译）：
#   LABEL_MODE   rank（默认，主实验口径）/ gauss_rank（Label Alchemy SSRN 7494298：
#                截面正态得分，其 15 标签中最佳形态 1.74 vs raw 0.68）/ zscore / raw
#   LABEL_WINDOW cc（默认，close→close）/ co（Label Horizon Paradox arXiv 2602.03395：
#                隔夜段 close[t]→open[t+1] 训练标签，仅 h=1；评价/回测仍 cc —— 训练
#                标签与预测目标解耦正是该论文主旨）
#   LABEL_METHOD return（默认）/ ir / calmar（AI29 另类标签，超额口径需基准）
# 评价口径不动（IC/回测对 cc 原始收益），只换训练标签 —— 与基线逐项可比。
# CLI: --label-mode / --label-window / --label-method（任一非默认须配 --out-tag）
LABEL_MODE: str = "rank"
LABEL_WINDOW: str = "cc"
LABEL_METHOD: str = "return"

# ---------------------------------------------------------------------------
# 市场状态特征（2026-09-23 接入，国金19 转译）：指数点位派生的日级广播特征。
# 出处：国金19 研读笔记 §1.1 —— 研报三大信息注入中**只有指数点位带来稳定增益**
# （时间/风格无稳定增益）；§四 补短板清单第 1 条「把三大宽基指数收益率/点位
# 作为市场状态特征注入 GBDT 面板——对'普涨/普跌 vs 结构分化'行情区分有直接依据」。
# 实现：model/index_features.py（ret/均线位置/波动/52周位置 × expanding z，
# 全部只用 t 日及以前指数收盘，防前视有因果锁测试）。
# 注入路径（stage_predict）：旁路并入特征集——**不过 select 漏斗**（逐股 IC
# 对日级广播特征无定义）、**不进 FeatureStore 截面 zscore**（同日同值过截面
# 标准化 std=0 → 整列 NaN）、**不进 existence_mask**（幽灵股守卫保持因子口径）。
# 默认两只 = 本地缓存 2015 起全期覆盖的指数；沪深300 缓存缺 2018（OOS 首年
# 全 NaN 会被 LightGBM 全程当缺失），不默认纳入，可 CLI 自选。
# CLI: --market-features（须配 --out-tag 防覆盖主实验产物）
# ---------------------------------------------------------------------------
MARKET_FEATURE_INDICES = ("000001_SH", "399317_SZ")   # 上证指数 + 国证A指
MARKET_FEATURES_ON: bool = False

# ---------------------------------------------------------------------------
# 宏观日历市场状态特征（2026-10-10 接入，altf P1 落地）：alt_macro_* 广播面板。
# 出处：reports/altf_p1 —— alt_macro 7 因子是**市场级广播**（行 nunique ∈ {0,1}）
# ⇒ 逐股截面 IC 无定义；正确定位是与指数点位**并列的另一维度市场状态**
# （价格/交易维度 vs 经济数据维度）。实现 model/calendar_features.py（市场级序列
# → expanding z → 广播）。注入路径与 index_features 完全同（旁路并入 mkt_feats，
# 不过 select / 不做截面 zscore / 不进 existence_mask）。默认关闭 = 零回归。
# CLI: --macro-features（须配 --out-tag 防覆盖主实验产物）
# ---------------------------------------------------------------------------
MACRO_FEATURES_ON: bool = False

# ---------------------------------------------------------------------------
# 快讯情绪特征（2026-10-10 接入，altf P1 落地）：alt_news_* stock-level 面板。
# 出处：reports/altf_p1 —— news 族 6 因子含**独立信息**（与主信号 rank 相关
# 仅 0.139），但等权线性混合只稀释（ΔIC 随权重单调下降）⇒ 走**模型层非线性
# 利用**（GBDT 门控/交互），本开关即该路径：面板原值旁路并入 GBDT 特征集
# （不过 select、不做截面 zscore —— 树模型对单调变换不变；altf 面板也未经
# panels_neu 预处理，量纲与主特征不同但树模型尺度无关）。默认关闭 = 零回归。
# CLI: --news-features（须配 --out-tag 防覆盖主实验产物）
# ---------------------------------------------------------------------------
NEWS_FEATURES_ON: bool = False
#: 快讯特征集版本：改清单/口径时 +1（进 pred 指纹，防静默混口径）。
NEWS_FEAT_VERSION: int = 1
#: 参与旁路注入的 alt_news 面板（factor_library 名称 → 特征名去 alt_news_ 前缀）。
NEWS_FEATURE_PANELS: tuple[str, ...] = (
    "alt_news_cnt_5d",
    "alt_news_attention_5d",
    "alt_news_red_cnt_20d",
    "alt_news_cnt_20d_z",
    "alt_news_lexsent_20d",
    "alt_news_mean_len_20d",
)

# ---------------------------------------------------------------------------
# RRE 秩稳定性筛选（2026-09-14 接入）：剔除"排名天天变"的高换手因子。
# 出处：国金 AlphaEval（系列之二十四），项目内既有实现在
#   factor/gflownet/selection.py::select_low_corr（GFlowNet 路径）与
#   scripts/archive/factor_screening.py::rre_filter（读 registry 的 autocorr）。
# 本链路上 registry 的 autocorr 只有 26/937 有值（仅 register 通道产出），
# 故此处直接从面板现算，且复用 select_features_for_year 里 DPP 已加载的
# 采样面板（q_days[::4] × 半数列）→ 零额外 IO，口径天然 PIT。
# ⚠️ 采样步长 RRE_STRIDE=4 交易日，故算得的是「4 交易日步长的秩自相关」，
#    比逐日口径偏乐观，作为筛选门槛一致使用（两臂同口径）即可。
# ---------------------------------------------------------------------------
RRE_MIN_AUTOCORR = 0.0        # 门槛（autocorr 低于此值剔除）；0=关闭该步
RRE_STRIDE = 4                # 自相关采样步长（与 DPP 采样网格一致）
INCLUDE_RRE = RRE_MIN_AUTOCORR > 0.0

# ---------------------------------------------------------------------------
# P1 特征选择治理开关（2026-12-02 接入；默认关闭 = 零回归，开启须配 --out-tag）
#   ALPHA360_CAP   : -1=不限制（历史口径）；0=整族移出；N>0=按通道轮转限入 N 席
#                    （解决 alpha360 360 个滞后项刷屏 50 席、稀释 DPP 的结构问题）
#   QUALITY_METRIC : "ic"=历史 |mean(IC)|；"icir"=|ICIR|+质量窗前后半段同号约束
#                    （过滤靠单一风格年暴冲、前后半窗反号的不稳定因子，严格 PIT）
# ---------------------------------------------------------------------------
ALPHA360_CAP: int = -1
QUALITY_METRIC: str = "ic"
FREQ_BY_HORIZON = {1: ["D", "W", "M"], 5: ["M"], 10: ["M"], 20: ["2M"]}
NEUT_VARIANTS = [True, False]
FRACS = [0.20, 0.10]
BENCH_INDEX = Config.benchmarks()["all_a"]   # 上证指数（全A 组合对照；真源 config.benchmarks）

# 子网格 smallcap：聚焦验证 A股小盘溢价 + 集中度 + 信号加权。
SC_MODEL_DEFAULT = "gbdt"       # 子网格出厂模型（--sc-model 可覆盖，如 ens_h1h5）
SC_MODEL = SC_MODEL_DEFAULT
SC_HORIZON = 1
SC_FREQ = "M"
SC_FRACS = [0.20, 0.10, 0.05]
SC_WEIGHTS = ["equal", "factor"]


def _build_model_grid(include_extra: bool = False) -> dict[str, dict]:
    """模型网格：name -> (PREDICTORS key, params, train window)。

    超参单一真源：model.params.DEFAULT_MODEL_PARAMS（项目固化值）。
    h=1 跑全网格（模型/超参/窗口变体）；h>1 只跑核心三模型（gbdt/ridge/ranker），
    控制全A规模下的总训练时长（模型×horizon 交互弱，主效应各自可辨）。
    ``include_extra=True`` 额外暴露仅在 ``--models`` 显式点名时启用的实验变体
    （如 ``ranker_top``），默认 False 保持存量 pred 指纹逐字节不变。
    """
    from model.params import DEFAULT_MODEL_PARAMS
    grid = {
        "ridge":      dict(key="ridge", params={}, window=DEFAULT_WINDOW,
                           h1_only=False),
        "gbdt":       dict(key="gbdt",  params=dict(DEFAULT_MODEL_PARAMS["gbdt"]),
                           window=DEFAULT_WINDOW, h1_only=False),
        "ranker":     dict(key="ranker", params=dict(DEFAULT_MODEL_PARAMS["ranker"]),
                           window=DEFAULT_WINDOW, h1_only=False),
        # ---- 以下仅 h=1 ----
        "gbdt_fast":  dict(key="gbdt",  params=dict(n_estimators=80, learning_rate=0.05,
                                                    num_leaves=31, min_child_samples=50,
                                                    seed=0),
                           window=DEFAULT_WINDOW, h1_only=True),
        "gbdt_deep":  dict(key="gbdt",  params=dict(n_estimators=300, learning_rate=0.02,
                                                    num_leaves=31, min_child_samples=100,
                                                    seed=0),
                           window=DEFAULT_WINDOW, h1_only=True),
        # 训练窗口变体（验证 500 日 vs 750 日滚动窗）
        "gbdt_w750":  dict(key="gbdt",  params=dict(DEFAULT_MODEL_PARAMS["gbdt"]),
                           window=750, h1_only=True),
        "ridge_w750": dict(key="ridge", params={}, window=750, h1_only=True),
    }
    if include_extra:
        # E2 尾部聚焦排序模型：rank_xendcg 指数增益 2^y-1 (0/1/3/7)，73% 权重给 Top20%、32% 给 Top5%
        grid["ranker_top"] = dict(
            key="ranker",
            params=dict(
                **DEFAULT_MODEL_PARAMS["ranker"],
                bin_edges=(0.0, 0.5, 0.8, 0.95, 1.0),
            ),
            window=DEFAULT_WINDOW,
            h1_only=False,
        )
    return grid


# ---------------------------------------------------------------------------
# Phase A: 基础面板（一次构建，落盘复用）
# ---------------------------------------------------------------------------
def _shares_panel(eq: pd.DataFrame, index, columns) -> pd.DataFrame:
    """equity_structure 事件表 → 日频总股本面板（单位：股，groupby 向量化）。"""
    out = pd.DataFrame(np.nan, index=index, columns=columns, dtype=float)
    if eq is None or eq.empty or "tot_share" not in eq.columns:
        return out
    df = eq[eq["code"].isin(columns)][["code", "change_date", "tot_share"]].copy()
    df["change_date"] = pd.to_datetime(df["change_date"])
    df = df.dropna(subset=["tot_share"]).drop_duplicates(
        subset=["code", "change_date"], keep="last")
    wide = df.pivot(index="change_date", columns="code", values="tot_share").sort_index()
    wide = wide.reindex(index=sorted(set(wide.index) | set(index))).ffill()
    wide = wide.reindex(columns=columns)
    common = index.intersection(wide.index)
    out.loc[common] = wide.loc[common].to_numpy()
    return out * 10000.0


def _warn_duplicate_base(base: Path) -> None:
    """prep 前检查：其他臂的 _base 是否与本臂完全相同（只读，永不阻断）。

    `stage_prep()` 的输出与 `--preproc` / `--ablation` 无关，因此各臂的 `_base/`
    内容字节级相同、纯属重复（实测四臂 14 文件 md5 全等）。历史教训：删臂时
    主产物删干净了，`_base/` 却因每次 prep 都重建而长期潜伏（`mixed`/`nofund`
    各残留 446MB）。这里只做提示，不自动删除——删除仍由人工确认。

    代价：md5 一遍约 446MB × N 臂，数秒级；仅在 prep 时发生，可接受。
    """
    import hashlib

    def _digest(fp: Path) -> str:
        h = hashlib.md5()
        with open(fp, "rb") as fh:
            while True:
                b = fh.read(1 << 20)
                if not b:
                    break
                h.update(b)
        return h.hexdigest()

    reports = Path("reports")
    if not reports.is_dir():
        return
    # 只比对一个有代表性的中等大小文件，避免全量 md5 拖慢 prep
    probe = "tradable_mask.parquet"
    mine = base / probe
    if not mine.exists():
        return  # 本臂首建，无重复可言
    my_sum = _digest(mine)

    dups: list[str] = []
    mine_resolved = base.resolve()
    for arm_dir in sorted(p for p in reports.iterdir() if p.is_dir()):
        other = arm_dir / "_base"
        # 用 resolve() 比较，避免相对/绝对、`..`、大小写等写法差异导致自比较失效
        if other.resolve() == mine_resolved or not (other / probe).exists():
            continue
        if _digest(other / probe) == my_sum:
            dups.append(arm_dir.name)

    if dups:
        log.warning(
            "⚠️ %s/_base 与以下臂的 _base 内容相同（纯重复，可安全删除以省 %s 每份）：%s。"
            " 结论：prep 产物与 --preproc 无关，各臂 _base 必然一致；"
            "已归档的臂可在确认无引用后删除其 _base/。",
            OUT.name, "约 446MB", ", ".join(dups),
        )


def stage_prep():
    """构建回测所需基础面板：复权价、风格协变量、可交易掩码、基准。

    掩码恒生成**两份**，各自绑定一种成交口径，不再提供取样日开关：

    * ``tradable_mask.parquet`` —— ``execution_lag=1``，``mask[T]`` = T 与 T+1
      都可交易。**只用于选股 / 标签过滤**（对称掩码会把卖不出的票也剔掉）。
    * ``tradable_mask_same_day.parquet`` —— ``execution_lag=0``，``mask[T]``
      只判 T 日。

    每份同时落**方向掩码** ``buyable_mask*.parquet`` / ``sellable_mask*.parquet``：
    回测引擎在**成交日那一行**读方向掩码，做「不可买不加仓 / 不可卖不减仓」的
    单边约束（不可交易 ≠ 目标权重 0，见 ``data/tradability.py`` 的执行口径铁律）。
    混用取样日会引入未来状态或漏剔，量级见
    ``reports/docs/consistency_checks/掩码顺序_offbyone_审计.md``。
    """
    from config import Config
    from data.cache import DataCache
    from data.cache_helpers import load_index_returns
    from data.industry import IndustryClassification
    from data.offline import OfflineQuietDataSource
    from factor.preprocessing import build_style_covariates

    t0 = time.time()
    base = OUT / "_base"
    _warn_duplicate_base(base)
    base.mkdir(parents=True, exist_ok=True)
    cache_root = Path(str(Config.cache()["root"]))

    daily = pd.read_parquet(cache_root / "daily_all_a.parquet")
    daily.index = daily.index.set_levels(
        daily.index.levels[0].normalize(), level=0)
    daily = daily[daily.index.get_level_values(0) >= pd.Timestamp(str(PANEL_BEGIN))]
    d = daily.reset_index()
    d["date"] = d["date"].dt.normalize()

    def _panel(col):
        return d.pivot(index="date", columns="code", values=col).sort_index()

    o, hi, lo, c = _panel("open"), _panel("high"), _panel("low"), _panel("close")
    v = _panel("volume")
    raw_close = c.copy()

    amt = _panel("amount")
    bf = pd.read_parquet(cache_root / "backward_factor.parquet")
    bf = bf[[x for x in c.columns if x in bf.columns]]
    f = bf.reindex(index=c.index, columns=c.columns).ffill()
    for pnl in (o, hi, lo, c):
        pnl[:] = pnl.values * f.values
    # 次日执行价模式的执行价面板：开盘价 / 当日 VWAP（amount/volume × 后复权）
    vwap_adj = ((amt / v.replace(0, np.nan)) * f).astype(np.float32)
    vwap_adj = vwap_adj.replace([np.inf, -np.inf], np.nan)
    write_parquet_atomic(o.astype(np.float32), base / "open_adj.parquet")
    write_parquet_atomic(vwap_adj, base / "vwap_adj.parquet")
    log.info("复权面板: %d 日 × %d 股（%s ~ %s）", len(c), c.shape[1],
             c.index[0].date(), c.index[-1].date())
    write_parquet_atomic(c.astype(np.float32), base / "close_adj.parquet")
    write_parquet_atomic(raw_close.astype(np.float32), base / "close_raw.parquet")

    # 市值（未复权 close × 总股本，市场真实口径）
    eq = pd.read_parquet(cache_root / "equity_structure.parquet")
    shares = _shares_panel(eq, c.index, c.columns)
    mktcap = (shares * raw_close).astype(np.float32)
    write_parquet_atomic(mktcap, base / "market_cap.parquet")
    log.info("市值面板完成（覆盖 %.2f）", float(mktcap.notna().mean().mean()))

    # 风格协变量（中性化用）
    cache = DataCache(OfflineQuietDataSource())
    industry = IndustryClassification(cache, level=1).get_industry_panel(
        list(c.columns), c.index)
    write_parquet_atomic(industry, base / "industry.parquet")
    cov = build_style_covariates(
        {"close": c, "volume": v, "tot_share": shares},
        market_cap_panel=mktcap, industry_panel=industry)
    for k, pnl in cov.items():
        if k == "industry":
            write_parquet_atomic(pnl, base / f"cov_{k}.parquet")   # 字符串行业代码，原样保存
        else:
            write_parquet_atomic(pnl.astype(np.float32), base / f"cov_{k}.parquet")
    log.info("风格协变量: %s", list(cov))

    # 可执行性掩码（涨跌停封板/停牌/ST；状态表 2019 起，2018 视为可交易）
    # 两份、各自绑定成交口径：lag=1 给 T+1 成交（open/vwap），lag=0 给 T 日成交。
    # 每份同时落**方向掩码**（buyable/sellable）——回测引擎按方向冻结持仓，
    # 对称掩码只用于选股/标签过滤（见 data/tradability.py 的执行口径铁律）。
    from data.tradability import build_tradable_masks
    b1, s1 = build_tradable_masks(c, bwd=f, cache_root=str(cache_root),
                                  execution_lag=1)
    mask = b1 & s1
    write_parquet_atomic(mask, base / "tradable_mask.parquet")
    write_parquet_atomic(b1, base / "buyable_mask.parquet")
    write_parquet_atomic(s1, base / "sellable_mask.parquet")
    b0, s0 = build_tradable_masks(c, bwd=f, cache_root=str(cache_root),
                                  execution_lag=0)
    write_parquet_atomic(b0 & s0, base / "tradable_mask_same_day.parquet")
    write_parquet_atomic(b0, base / "buyable_mask_same_day.parquet")
    write_parquet_atomic(s0, base / "sellable_mask_same_day.parquet")
    log.info("可执行掩码: T+1 口径不可交易占比 %.4f", float((~mask).mean().mean()))

    # 基准：上证指数 + 全A等权
    idx_ret = load_index_returns(BENCH_INDEX, begin=int(str(PANEL_BEGIN)[:8]),
                                 real=True)
    if idx_ret is None:
        raise RuntimeError("上证指数基准不可用（index_daily 缓存缺失）")
    write_parquet_atomic(idx_ret.to_frame("ret"), base / "bench_index.parquet")
    eqw = c.pct_change(fill_method=None).mean(axis=1)
    write_parquet_atomic(eqw.to_frame("ret"), base / "bench_eqw.parquet")
    log.info("基准: 指数 %d 日 / 等权 %d 日（%s ~ %s）", len(idx_ret), len(eqw),
             idx_ret.index[0].date(), idx_ret.index[-1].date())
    log.info("prep 完成 %.0fs", time.time() - t0)


# ---------------------------------------------------------------------------
# Phase B: 特征筛选（每年 × horizon，仅用过去数据）
# ---------------------------------------------------------------------------
#: 截面池永久排除清单缓存（``config/factor_pool.yaml``，2026-11-05 建立）
_POOL_EXCLUDE: set[str] | None = None


def pool_exclusions() -> set[str]:
    """读 ``config/factor_pool.yaml`` 的 ``exclude`` 名单（进程内缓存一次）。

    语义 = **审查判定「不能作为截面选股变量」**，与 ``--exclude-features`` 的
    实验消融不同：这里永久生效、进版本库、理由可复核。

    为什么要读文件而不是写死在代码里：排除理由（市场级广播 / 定义性常数）
    与证据指针必须和因子名放在一起，否则半年后没人知道为什么少了一个因子。
    文件缺失时**告警**并返回空集——不静默，因为清单丢了会让已知无效因子
    重新进池，而症状（假面板）只在跑完之后才可见。
    """
    global _POOL_EXCLUDE
    if _POOL_EXCLUDE is not None:
        return _POOL_EXCLUDE
    import yaml

    p = ROOT / "config" / "factor_pool.yaml"
    out: set[str] = set()
    if not p.exists():
        log.warning("config/factor_pool.yaml 缺失：截面池排除清单为空（已知无效因子会重新进池）")
        _POOL_EXCLUDE = out
        return out
    cfg = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
    for item in cfg.get("exclude") or []:
        name = item.get("name") if isinstance(item, dict) else item
        if name:
            out.add(str(name))
    _POOL_EXCLUDE = out
    return out


def _reserve_alt(quality: pd.Series) -> list[str]:
    """另类数据族保留席位：子族轮转 + 按 |IC| 择优 + 同值去重。

    quality 已按 |IC| 降序。子族轮转保证事件/资金流/状态各有代表，否则
    IC 较强的资金流族会独占全部席位。同值去重用于剔除公式重复的因子
    （如 notice_profit_ttm 与 notice_forecast_hit 同源、|IC| 完全相同）。
    """
    per = max(1, RESERVED_ALT_SLOTS // max(1, len(ALT_SUBFAMILIES)))

    def _dup(qv: float, chosen: list[str]) -> bool:
        return any(abs(qv - float(quality[m])) < 1e-9
                   for m in chosen if m in quality.index)

    out: list[str] = []
    for sub in ALT_SUBFAMILIES:
        for n in quality.index:
            if len([m for m in out if m in sub]) >= per:
                break
            if n not in sub or n in out:
                continue
            qv = float(quality[n])
            if not np.isfinite(qv) or _dup(qv, out):
                continue
            out.append(n)
    if len(out) < RESERVED_ALT_SLOTS:
        for n in quality.index:
            if len(out) >= RESERVED_ALT_SLOTS:
                break
            if n not in ALT_FAMILY_SETS or n in out:
                continue
            qv = float(quality[n])
            if not np.isfinite(qv) or _dup(qv, out):
                continue
            out.append(n)
    return out


def _score_quality(ic_q: pd.DataFrame, metric: str = "ic") -> pd.Series:
    """质量窗内因子打分（严格 PIT，只用质量窗内已知 IC）。

    - ``"ic"``：历史口径，``|mean(IC)|`` 降序；
    - ``"icir"``：``|mean(IC)| / std(IC)`` 降序，并施加前后半窗同号约束
      （当两半窗各自有效 IC 天数 ≥15 且均值反号时剔除；稀疏事件因子两半不足 15 天不误杀）。
    """
    if metric == "ic":
        return ic_q.mean().abs().sort_values(ascending=False)
    if metric != "icir":
        raise ValueError(f"未知 quality_metric: {metric!r}（可选 'ic' / 'icir'）")
    mu = ic_q.mean()
    sd = ic_q.std().replace(0.0, np.nan)
    score = (mu / sd).abs()
    mid = len(ic_q) // 2
    if mid >= 15:
        h1, h2 = ic_q.iloc[:mid], ic_q.iloc[mid:]
        both_dense = (h1.notna().sum() >= 15) & (h2.notna().sum() >= 15)
        sign_flip = both_dense & ((h1.mean() * h2.mean()) <= 0.0)
        score = score.where(~sign_flip)
    return score.dropna().sort_values(ascending=False)


def _select_top_candidates(quality: pd.Series, top_n: int,
                           alpha360_cap: int = -1) -> list[str]:
    """从质量排序里取进入 DPP 的前 ``top_n`` 候选，可选限制 ``alpha360_*`` 席位。

    - ``alpha360_cap < 0``：历史行为，直接取前 ``top_n``；
    - ``alpha360_cap == 0``：跳过全部 ``alpha360_*``；
    - ``alpha360_cap > 0``：``alpha360_*`` 按 OHLCVV 通道（OPEN/HIGH/LOW/CLOSE/VOLUME/VWAP）
      轮转择优至多取 ``alpha360_cap`` 席，其余名额由非 alpha360 因子按质量补足 ``top_n``。
    """
    if alpha360_cap < 0:
        return list(quality.index)[:top_n]
    non_a360 = [n for n in quality.index if not n.startswith("alpha360_")]
    if alpha360_cap == 0:
        return non_a360[:top_n]

    import re as _re
    buckets: dict[str, list[str]] = {}
    for n in quality.index:
        if not n.startswith("alpha360_"):
            continue
        m = _re.match(r"^alpha360_([A-Za-z]+)", n)
        ch = m.group(1).upper() if m else "OTHER"
        buckets.setdefault(ch, []).append(n)
    # 通道按其最优代表的质量降序排列，轮转各取 1 席直至达到 alpha360_cap
    ch_order = sorted(buckets, key=lambda ch: float(quality[buckets[ch][0]]), reverse=True)
    picked_a360: list[str] = []
    pos = {ch: 0 for ch in ch_order}
    while len(picked_a360) < alpha360_cap:
        progressed = False
        for ch in ch_order:
            if len(picked_a360) >= alpha360_cap:
                break
            idx_c = pos[ch]
            if idx_c < len(buckets[ch]):
                picked_a360.append(buckets[ch][idx_c])
                pos[ch] += 1
                progressed = True
        if not progressed:
            break

    keep_non = non_a360[:max(0, top_n - len(picked_a360))]
    chosen = set(picked_a360) | set(keep_non)
    # 保持原 quality 降序排列
    return [n for n in quality.index if n in chosen]


def select_features_for_year(year: int, horizon: int, ic_cache: pd.DataFrame,
                             registry: pd.DataFrame, store: FeatureStore,
                             all_days: pd.DatetimeIndex,
                             cut: pd.Timestamp | None = None,
                             include_alt: bool = INCLUDE_ALT,
                             include_rre: bool = INCLUDE_RRE,
                             exclude: set[str] | None = None,
                             alpha360_cap: int | None = None,
                             quality_metric: str | None = None) -> list[str]:
    """某年 OOS 用的特征：质量窗 IC + 有效 IC 天数 + DPP 集合去冗余。

    覆盖率不再参与筛选：原始非空率混了上市前/退市后/结构性缺失，不是质量门槛。

    去冗余用项目正典 DPP（research.dpp_selection::dpp_select，log-det 最大化）——
    研报国金 AlphaEval 框架确认：DPP 是收益端增益来源（图表40），两两贪心去重
    （pairwise_dedup）遇三角相关结构会连锁误杀、长 horizon 只剩 3~16 个特征，
    替换为 DPP 后在 h≥5 能跨族保留互补特征。

    exclude: 硬剔除的特征名（消融臂用，默认 None = 原行为零改动）。剔除在 ``quality``
        上做一次即覆盖三条入选路径——DPP 候选池 ``cands``、基本面保留席位、
        ``_reserve_alt`` 另类席位、以及两处 ``_extra`` 兜底，四者均以
        ``quality.index`` 为源，故不会从旁路漏回。
    """
    from research.dpp_selection import corr_matrix, dpp_select

    # 实验口径：质量窗截止=上年年末（年内冻结，防前视选择）；
    # 生产口径（run_model_portfolio）：传 cut=最新完整交易日，质量窗随数据滚动更新。
    cut = cut if cut is not None else pd.Timestamp(f"{year - 1}-12-31")
    q_days = all_days[all_days <= cut][-QUALITY_WINDOW:]
    ic_q = ic_cache.loc[ic_cache.index.intersection(q_days)]
    q_metric = QUALITY_METRIC if quality_metric is None else quality_metric
    a360_cap = ALPHA360_CAP if alpha360_cap is None else int(alpha360_cap)
    quality = _score_quality(ic_q, metric=q_metric)
    # 证据门槛：质量窗内有效 IC 天数不足 ⇒ 不进候选池（替代旧覆盖率门槛）
    n_ic_days = ic_q.notna().sum()
    quality = quality[n_ic_days.reindex(quality.index).fillna(0) >= MIN_IC_DAYS]

    # 截面池永久排除（config/factor_pool.yaml）：在 quality 上 drop 一次即覆盖
    # 四条入选路径（DPP 候选池 / 基本面席位 / 另类席位 / _extra 兜底），
    # 机制与 --exclude-features 相同、语义不同（见 pool_exclusions 文档）。
    _pool = pool_exclusions()
    if _pool:
        _pool_hit = [n for n in _pool if n in quality.index]
        if _pool_hit:
            log.debug("  截面池排除 %d 个：%s", len(_pool_hit), _pool_hit)
        quality = quality.drop(index=_pool_hit)

    # 消融：硬剔除指定特征（在 quality 上 drop 一次即覆盖全部入选路径）。
    # 记录被剔者在当期 |IC| 榜的原位次——若它本就在候选区外，剔除是空操作，
    # 报告里须如实呈现（否则会把「本来没选」误读成「剔了没影响」）。
    if exclude:
        _hit = [n for n in exclude if n in quality.index]
        if _hit:
            log.info("  exclude 剔除 %d/%d：%s（当期 |IC| 榜位次 %s）",
                     len(_hit), len(exclude), _hit,
                     {n: int(quality.index.get_loc(n)) + 1 for n in _hit})
        quality = quality.drop(index=_hit)

    # 消融开关必须**显式**移出候选池：此前低覆盖族靠 cov 门槛被动挡住，
    # 去掉 cov 门槛后若仍只靠「保留席位」实现开关，族内因子会从候选池旁路入选。
    if not INCLUDE_FUNDAMENTAL:
        quality = quality.drop(
            index=[n for n in quality.index if n in FUNDAMENTAL_FAMILY_SETS])
    if not include_alt:
        quality = quality.drop(
            index=[n for n in quality.index if n in ALT_FAMILY_SETS])
    cands = _select_top_candidates(quality, DEDUP_TOP_CANDIDATES,
                                   alpha360_cap=a360_cap)
    # 基本面慢变量族（A族股东结构 + B族财务报表）IC 弱于量价：先为其保留固定席位
    # （按当期 |IC| 择优），其余席位交 DPP 去冗余填充，避免照 IC 排序或 DPP 质量项
    # 将其整体挤出而静默缺席。消融（INCLUDE_FUNDAMENTAL=False）时整个族退出。
    reserved: list[str] = []
    _extra: list[str] = []
    if INCLUDE_FUNDAMENTAL:
        # ``n in cov_ok.index`` 这个守卫是必须的：``quality.index`` 来自 ic
        # 缓存、``cov_ok`` 来自 registry，两者可以不一致（2026-11-12 退登记
        # 129 个因子后，ic 缓存仍留着它们的列 ⇒ 无守卫直接 KeyError 崩）。
        # 另类族那条分支本来就有守卫，这里漏了。
        ab_ok = [n for n in quality.index if n in FUNDAMENTAL_FAMILY_SETS]
        reserved = ab_ok[:min(len(ab_ok), RESERVED_FUNDAMENTAL_SLOTS)]
        _extra = [n for n in quality.index
                  if n in FUNDAMENTAL_FAMILY_SETS
                  and n not in cands and n not in reserved]
    # 另类数据族（事件/资金流/状态）：IC 更弱且覆盖稀疏，单列保留席位 +
    # 低覆盖率门槛；同时放进 DPP 候选池，让它们与量价在同一去冗余框架下竞争。
    if include_alt:
        reserved = reserved + _reserve_alt(quality)
        _extra = _extra + [n for n in quality.index
                           if n in ALT_FAMILY_SETS
                           and n not in cands and n not in reserved]
    cands = cands + _extra
    # exclude 对 _extra 路径同样生效：_extra 从 registry（cov_ok）取名而非
    # quality，会绕过上面的 quality.drop——2026-10-22 批次 12③ 实测踩坑
    # （排除 7 个缺面板 P5 后仍被基本面补位池捞回，select 采样读面板炸）。
    # 截面池排除同理合并进来：_extra 一样会从 registry 旁路捞回 pool 里的名字。
    _excl = set(exclude) if exclude else set()
    _excl |= _pool
    if _excl:
        cands = [n for n in cands if n not in _excl]
    k_remain = max(0, MAX_FEATURES - len(reserved))
    if k_remain == 0:
        return reserved
    if reserved:
        cands = [n for n in cands if n not in reserved]

    sample_days = q_days[::RRE_STRIDE]
    # 采样面板同时覆盖「候选池 + 保留席位」：RRE 需对保留席位也打分，
    # 否则只能筛 DPP 那一半、漏掉含另类族的席位。未开 RRE 时多读的
    # 十几个席位面板可忽略，且不改变任何选中结果。
    sample_names = cands + [n for n in reserved if n not in cands]
    sample_codes = store.get(sample_names[0]).columns[::2]
    sample = {n: store.get(n).reindex(index=sample_days, columns=sample_codes)
              for n in sample_names}

    # RRE 秩稳定性：剔除低自相关（排名天天变=高换手）因子。复用上面的采样
    # 面板零额外 IO；席位被剔除后 k_remain 变大，缺口由 DPP 从池内补齐，
    # 故特征总数仍为 MAX_FEATURES。
    if include_rre:
        from stats.ic import factor_autocorr
        ac = pd.Series({n: factor_autocorr(sample[n]) for n in sample_names})
        keep = set(ac[ac >= RRE_MIN_AUTOCORR].index)
        n_cand0, n_res0 = len(cands), len(reserved)
        n_alt_drop = sum(1 for n in reserved
                         if n in ALT_FAMILY_SETS and n not in keep)
        cands = [n for n in cands if n in keep]
        reserved = [n for n in reserved if n in keep]
        log.info("  RRE(autocorr>=%.2f): 候选剔除 %d/%d，席位剔除 %d/%d（另类 %d）",
                 RRE_MIN_AUTOCORR, n_cand0 - len(cands), n_cand0,
                 n_res0 - len(reserved), n_res0, n_alt_drop)
        if not cands:
            return reserved[:MAX_FEATURES]
        k_remain = max(0, MAX_FEATURES - len(reserved))
        if k_remain == 0:
            return reserved

    corr = corr_matrix({n: sample[n] for n in cands}, method="cross")
    res = dpp_select(corr, k=min(len(cands), k_remain),
                     quality=quality.reindex(cands).fillna(0.0), sigma=DPP_SIGMA)
    return reserved + res["selected"]


def _panel_path(name: str) -> Path:
    """因子面板路径（mixed 口径的逐因子目录覆盖与 FeatureStore 同源）。

    NAME_DIR 仅 mixed 口径非空——ortho/zscore 下为 None，须守卫（否则
    check_panels_existence（方案 B）在非 mixed 模式全崩，09-25 实测）。
    """
    src = (NAME_DIR or {}).get(name, PANELS_DIR or ds_root() / "panels")
    return src / f"{name}.parquet"


def check_panels_existence(names: list[str], *, horizon: int | None = None,
                           strict: bool = True) -> list[str]:
    """**方案 B：面板存在性门槛**（TODO P0 收尾③，2026-09-24 落地）。

    背景（09-21 事故）：panels_neu 实际 882 张、registry/ic 缓存认为有 920 张
    ——selection 照常跑完，但每轮选中的 50 特征与补齐后**0/18 相同**，产出
    与数据面静默脱钩。本门槛在 select 入口对**候选全集**（ic 缓存列）逐一
    核对面板文件存在性，缺失即失败并列出名单与补救路径，杜绝静默缩量。

    当前 920=920 时为空操作（零成本防复发）。`strict=False`（或环境变量
    ``YURIQUANT_PANEL_CHECK=warn``）降级为告警，供临时容忍已知缺失。

    Returns:
        缺失名单（空列表 = 通过）。
    """
    import os as _os

    missing = [n for n in names if not _panel_path(n).exists()]
    if not missing:
        return []
    tag = f"（h={horizon}）" if horizon is not None else ""
    msg = (f"面板存在性门槛未过{tag}：{len(missing)}/{len(names)} 张因子面板"
           f"缺失（registry/ic 缓存与 panels 目录不一致）。缺失样例 {missing[:8]}。"
           "补救：跑 panels_neu 补齐（参考 reports/panels_neu_backfill/），"
           "或重建 ic 缓存使二者对齐；确认要容忍缺失时设 "
           "YURIQUANT_PANEL_CHECK=warn。")
    degrade = _os.environ.get("YURIQUANT_PANEL_CHECK", "").lower() == "warn"
    if strict and not degrade:
        raise SystemExit(msg)
    log.warning("%s", msg)
    return missing


def stage_select(quick: bool = False,
                 only_horizons: list[int] | None = None):
    t0 = time.time()
    root = ds_root()
    registry = pd.read_csv(root / "registry.csv")
    store = FeatureStore(PANELS_DIR or root / "panels", cap=220, name_dir=NAME_DIR)
    base = load_base()
    all_days = base["close"].index
    sel_dir = OUT / "selection"
    sel_dir.mkdir(parents=True, exist_ok=True)

    horizons = [1] if quick else (only_horizons or HORIZONS)
    years = [2019] if quick else YEARS
    sfp = _selection_fp()
    for h in horizons:
        ic_cache = pd.read_parquet(root / f"ic_h{h}.parquet")
        check_panels_existence(list(ic_cache.columns), horizon=h)
        for year in years:
            out = sel_dir / f"y{year}__h{h}.json"
            if _fp_match(out, sfp):
                continue
            if out.exists():
                log.warning("[selection 指纹失配] %s 过期，重算（口径已变）",
                            out.name)
            feats = select_features_for_year(year, h, ic_cache, registry,
                                             store, all_days,
                                             exclude=EXCLUDE_FEATURES)
            if FORCE_FEATURES:
                _add = [n for n in FORCE_FEATURES if n not in set(feats)]
                feats = list(feats) + _add
                log.info("  强制入模 +%d: %s", len(_add), _add)
            out.write_text(json.dumps(feats, ensure_ascii=False, indent=1),
                           encoding="utf-8")
            _fp_write(out, sfp, {"year": year, "h": h})
            log.info("选择 y%d h%d: %d 特征（%.0fs）", year, h, len(feats),
                     time.time() - t0)
    log.info("select 完成 %.0fs", time.time() - t0)


# ---------------------------------------------------------------------------
# Phase C: 滚动训练 → OOS 预测
# ---------------------------------------------------------------------------
def rolling_window_oos(predictor_cls, params, features: dict, labels: pd.DataFrame,
                       test_days, all_days, horizon: int, max_train: int | None):
    """前推滚动：test 年等分折；训练=折前历史（可选截尾 max_train 日）。"""
    from factor.cv import forward_roll_folds
    n_folds = N_FOLDS_LONG if horizon >= 10 else N_FOLDS
    folds = forward_roll_folds(all_days, test_days, n_folds, embargo_days=horizon)
    out = pd.DataFrame(np.nan, index=test_days, columns=labels.columns)
    for fold in folds:
        tr = fold.train_days
        if max_train:
            tr = tr[-max_train:]
        if len(tr) < MIN_TRAIN:
            log.warning("  折训练段不足（%d < %d），跳过", len(tr), MIN_TRAIN)
            continue
        p = predictor_cls(**params)
        p.fit({k: v.loc[tr] for k, v in features.items()}, labels.loc[tr])
        pred = p.predict({k: v.loc[fold.test_days] for k, v in features.items()})
        out.loc[fold.test_days] = pred.reindex(index=fold.test_days,
                                               columns=labels.columns)
        log.info("  折: train %d 日 -> 预测 %s ~ %s", len(tr),
                 fold.test_days[0].date(), fold.test_days[-1].date())
    if not out.notna().any().any():
        raise RuntimeError("无 OOS 预测产出")
    return out


def stage_predict(quick: bool = False, only_horizons: list[int] | None = None):
    from model.labels import build_labels
    from model.predictor import PREDICTORS
    from stats.ic import calc_ic_series

    t0 = time.time()
    root = ds_root()
    base = load_base()
    close = base["close"]
    all_days = close.index
    store = FeatureStore(PANELS_DIR or root / "panels", name_dir=NAME_DIR)
    models = _build_model_grid(include_extra=bool(MODEL_FILTER))
    if MODEL_FILTER:
        models = {k: v for k, v in models.items() if k in MODEL_FILTER}
        log.info("+++ 模型子集：只跑 %s", sorted(models))
    if quick:
        models = {"gbdt": models.get("gbdt") or _build_model_grid()["gbdt"]}
        # quick 尊重 --horizons（ir/calmar 臂 h=1 无定义，冒烟需 h≥2）；
        # 不传时保持历史行为 [1]
        horizons = only_horizons or [1]
        years = [2019]
    else:
        horizons = only_horizons or HORIZONS
        years = YEARS
    # 增量续跑：只重算指定年份，其余年份沿用既有面板（拼接后整块重写）。
    # 为什么等价：每折训练集 = 折起点前的历史（再截尾 max_train 日），追加
    # 未来数据不会进入任何历史折 ⇒ 早年份的重算结果逐位相同，省掉它们是安全的。
    years_run = list(PREDICT_YEARS) if PREDICT_YEARS else list(years)
    if PREDICT_YEARS:
        _extra = sorted(set(years_run) - set(years))
        if _extra:
            raise SystemExit(f"--years 含未覆盖年份 {_extra}（YEARS={years}）")
        log.info("+++ 增量预测：重算 %s；其余 %s 沿用既有面板",
                 years_run, sorted(set(years) - set(years_run)))

    pred_dir = OUT / "pred"
    pred_dir.mkdir(parents=True, exist_ok=True)
    lab_mask = base["mask"] if USE_TRADABLE_LABELS else None
    if lab_mask is not None:
        log.info("+++ 训练标签用可交易掩码（T+1 成交口径）：掩掉买不进的样本")
    # 市场状态特征（--market-features）：指数点位派生的日级广播特征，构造
    # 一次逐年复用。旁路并入 feats（不过 select/不做截面 zscore/不进
    # existence_mask，理由见常量区注释）。
    mkt_feats: dict[str, pd.DataFrame] = {}
    if MARKET_FEATURES_ON:
        from data.cache_helpers import load_index_close_level
        from model.index_features import build_market_state_features
        closes: dict[str, pd.Series] = {}
        for tag in MARKET_FEATURE_INDICES:
            s = load_index_close_level(tag)
            if s is None:
                log.warning("市场特征指数 %s 缓存缺失，跳过（其余照常）", tag)
                continue
            closes[tag] = s
        if closes:
            mkt_feats = build_market_state_features(closes, all_days, close.columns)
            log.info("+++ 市场状态特征：%d 面板（%s）", len(mkt_feats),
                     sorted(mkt_feats)[:3])
        else:
            log.warning("--market-features 开启但无可用指数缓存 → 特征空集"
                        "（pred 指纹已含开关，不会静默混口径）")
    if MACRO_FEATURES_ON:
        from config import Config
        from model.calendar_features import MACRO_STATE_PANELS, build_macro_state_features
        lib_root = Path(str(Config.get()["factor_library"]["root"]))
        macro_panels: dict[str, pd.DataFrame] = {}
        for nm in MACRO_STATE_PANELS:
            hits = sorted(lib_root.glob(f"*/panels/{nm}.parquet"))
            if not hits:
                log.warning("macro 面板 %s 缓存缺失，跳过（其余照常）", nm)
                continue
            macro_panels[nm] = pd.read_parquet(hits[-1])
        if macro_panels:
            mkt_feats.update(build_macro_state_features(
                macro_panels, all_days, close.columns))
        else:
            log.warning("--macro-features 开启但无可用面板 → 特征空集"
                        "（pred 指纹已含开关，不会静默混口径）")
    if NEWS_FEATURES_ON:
        from config import Config
        lib_root = Path(str(Config.get()["factor_library"]["root"]))
        news_feats: dict[str, pd.DataFrame] = {}
        for nm in NEWS_FEATURE_PANELS:
            hits = sorted(lib_root.glob(f"*/panels/{nm}.parquet"))
            if not hits:
                log.warning("news 面板 %s 缓存缺失，跳过（其余照常）", nm)
                continue
            p = pd.read_parquet(hits[-1]).reindex(
                index=all_days, columns=close.columns)
            news_feats[f"news_{nm.removeprefix('alt_news_')}"] = p.astype("float32")
        if news_feats:
            mkt_feats.update(news_feats)
        else:
            log.warning("--news-features 开启但无可用面板 → 特征空集"
                        "（pred 指纹已含开关，不会静默混口径）")
    # 标签工程臂（10-04）：隔夜窗口的执行价面板 / 另类标签的基准收盘
    # （基准从 bench_index 日收益累计复原——起点常数不影响"1 元投资"口径
    #  的区间收益/σ/MaxDD，labels.forward_excess_stats 只用相对项）
    open_panel = None
    if LABEL_WINDOW == "co":
        open_panel = pd.read_parquet(OUT / "_base" / "open_adj.parquet")
    bench_close = None
    if LABEL_METHOD != "return":
        bench_close = (1.0 + base["bench_index"]).cumprod()
    for h in horizons:
        labels, _embargo = build_labels(close, horizon=h, mode=LABEL_MODE,
                                        tradable_mask=lab_mask,
                                        method=LABEL_METHOD,
                                        bench_close_panel=bench_close,
                                        window=LABEL_WINDOW,
                                        open_panel=open_panel)
        # 评价口径固定 cc 原始前瞻收益（与基线可比；训练-评价解耦是
        # Label Horizon Paradox 的设计本身，评价侧不跟随训练标签换窗口）
        fwd = close.pct_change(h, fill_method=None).shift(-h)
        for mname, mcfg in models.items():
            if mcfg.get("h1_only") and h != 1:
                continue  # 模型/超参/窗口变体只在 h=1 上验证
            out_path = pred_dir / f"{mname}__h{h}.parquet"
            pfp = _predict_fp(years)
            if not (FORCE_PREDICT or PREDICT_YEARS) and _fp_match(out_path, pfp):
                continue
            if PREDICT_YEARS and not out_path.exists():
                raise SystemExit(
                    f"--years 增量模式要求既有 {out_path}（拼接需要它）；"
                    "全量请去掉 --years")
            if out_path.exists() and not PREDICT_YEARS:
                log.warning("[pred 指纹失配] %s 过期 → 重训（selection/标签"
                            "口径/模型网格已变）", out_path.name)
            t1 = time.time()
            parts = []
            for year in years_run:
                sel_path = OUT / "selection" / f"y{year}__h{h}.json"
                if not sel_path.exists():
                    # 兜底：predict 单独重跑时缺选择文件则现算（同口径无前视）
                    ic_cache = pd.read_parquet(root / f"ic_h{h}.parquet")
                    registry = pd.read_csv(root / "registry.csv")
                    sel_dir = OUT / "selection"
                    sel_dir.mkdir(parents=True, exist_ok=True)
                    feats_names = select_features_for_year(
                        year, h, ic_cache, registry, store, all_days,
                        exclude=EXCLUDE_FEATURES)
                    sel_path.write_text(json.dumps(feats_names, ensure_ascii=False),
                                        encoding="utf-8")
                feats_names = json.loads(sel_path.read_text(encoding="utf-8"))
                feats = store.get_many(feats_names)
                feats = {k: v.reindex(index=all_days, columns=close.columns)
                         for k, v in feats.items()}
                if mkt_feats:
                    # 市场状态特征旁路并入（广播面板已对齐 all_days × close.columns）。
                    # existence_mask 保持因子口径：广播特征同日同值，若并入会把
                    # ">=1/4 特征非 NaN" 阈值语义稀释成恒真条件。
                    feats.update(mkt_feats)
                test_days = all_days[(all_days >= pd.Timestamp(f"{year}-01-01")) &
                                     (all_days <= pd.Timestamp(f"{year}-12-31"))]
                log.info("[%s h%d] 年 %d: %d 特征, %d 测试日", mname, h, year,
                         len(feats), len(test_days))
                pred_y = rolling_window_oos(
                    PREDICTORS[mcfg["key"]], mcfg["params"], feats, labels,
                    test_days, all_days, h, mcfg["window"])
                # 幽灵股守卫：掩掉未上市/无行情/特征不可用的股票（见 existence_mask）
                valid = existence_mask(feats, close, test_days)
                n_before = int(pred_y.notna().sum().sum())
                pred_y = pred_y.where(valid)
                log.info("  掩码: 可用股票/日 中位 %d（掩前 %d）",
                         int(valid.sum(axis=1).median()), n_before // max(1, len(test_days)))
                parts.append(pred_y)
            pred = pd.concat(parts).astype(np.float32)
            if PREDICT_YEARS:
                prev = pd.read_parquet(out_path)
                keep = prev.loc[~prev.index.year.isin(years_run)]
                pred = pd.concat([keep, pred]).sort_index().astype(np.float32)
                log.info("  拼接：保留 %d 日（%s），重算 %d 日（%s）",
                         len(keep), sorted(set(keep.index.year)),
                         len(pred) - len(keep), years_run)
            write_parquet_atomic(pred, out_path)
            _fp_write(out_path, pfp, {"model": mname, "h": h})
            ic = calc_ic_series(pred, fwd)
            ic_by_year = ic.groupby(ic.index.year).mean()
            log.info("[%s h%d] 完成: OOS IC=%.4f | 分年 %s | %.0fs", mname, h,
                     float(ic.mean()),
                     {int(k): round(float(v), 4) for k, v in ic_by_year.items()},
                     time.time() - t1)
            _append_ic_stats(mname, h, ic)
    log.info("predict 完成 %.0fs", time.time() - t0)


def _append_ic_stats(model: str, horizon: int, ic: pd.Series) -> None:
    """追加/覆盖一行模型 OOS IC 统计（ic_stats.csv，报告用；幂等）。"""
    p = OUT / "ic_stats.csv"
    ic = ic.dropna()
    st = ic_stats(ic)
    row = {
        "model": model, "horizon": horizon,
        "ic_mean": st["ic"], "ic_std": st["ic_std"],
        "ic_ir": calc_ir(ic),
        "ic_win": st["win"],
        **{f"ic_{int(y)}": float(v) for y, v in ic.groupby(ic.index.year).mean().items()},
    }
    if p.exists():
        old = pd.read_csv(p)
        old = old[~((old["model"] == model) & (old["horizon"] == horizon))]
        old.to_csv(p, index=False, encoding="utf-8-sig")
    pd.DataFrame([row]).to_csv(p, mode="a", index=False, header=not p.exists(),
                               encoding="utf-8-sig")


# ---------------------------------------------------------------------------
# Phase D: 组合回测
# ---------------------------------------------------------------------------
def _rebalance_days_validated(dates: pd.DatetimeIndex, horizon: int,
                              freq: str) -> set:
    """月频/双月频调仓日集合，剔除区间跨度 < horizon 的调仓日。

    引擎对 h>1 要求每个调仓区间跨度 ≥ horizon（防重复结算）。样本末日的
    月首交易日（如 2026-09-01）到序列末跨度为 0，会触发守卫误杀整个回测
    ——该调仓日本就无收益可结（引擎也会跳过末日活动），剔除即可。
    """
    firsts = list(CAL.rebalance_days(dates, freq))
    pos = {d: i for i, d in enumerate(dates)}
    out = []
    for i, d in enumerate(firsts):
        nxt = firsts[i + 1] if i + 1 < len(firsts) else None
        span = (pos[nxt] - pos[d]) if nxt is not None else len(dates) - 1 - pos[d]
        if span >= horizon:
            out.append(d)
    return set(out)


def _exec_sfx(execution: str) -> str:
    """执行价口径的产物命名（2026-09-22 定版换主）：
    open（T+1 可执行，定版口径）= 正名无后缀；close（乐观上限对照）= _close；
    vwap（次披露）= _vwap。"""
    return {"close": "_close", "open": ""}.get(execution, f"_{execution}")


# ---------------------------------------------------------------------------
# 产物指纹（2026-09-23，P0 治本：exists-skip 静默陈旧）
#
# 病根：select/predict/backtest 三处 exists-skip 只看文件存在与否。同 OUT
# 目录内口径变异（costs/execution 定版换主/模型超参/消融开关）或上游 pred
# 重训后，旧产物被静默复用 → metrics 静默陈旧（09-22 定版换主 62c2870 时
# 旧 close 语义正名 eq CSV 差点被 open 语义复用，实锤事故路径）。
#
# 机制：产物旁 sidecar ``<name>.fp.json`` 记录 md5 指纹；读取前校验，
# 缺失/损坏/不符 = 过期 → 重算覆盖（eq/selection 重算分钟级，自动；
# pred 重训小时级，warning 说清后重训——宁可明看重跑，不要静默旧数）。
#
# 极限（如实声明）：指纹覆盖「可序列化的口径常量 + 上游产物内容」，
# 抓不住不改常量的纯代码逻辑变更（如引擎内部算法重写）——此类变更须
# 手动清理产物或换 --out-tag。920 重跑走 --out-tag 新目录，天然无历史包袱。
# ---------------------------------------------------------------------------
def _fp(obj) -> str:
    """口径要素 dict → 稳定 md5 短指纹（12 位足够防碰撞，本场景非安全用途）。"""
    import hashlib
    import json as _json
    blob = _json.dumps(obj, sort_keys=True, ensure_ascii=False, default=str)
    return hashlib.md5(blob.encode("utf-8")).hexdigest()[:12]


def _fp_path(path: Path) -> Path:
    return path.parent / (path.name + ".fp.json")


def _fp_write(path: Path, fp: str, detail: dict) -> None:
    """产物落盘时同步写指纹 sidecar。"""
    _fp_path(path).write_text(
        json.dumps({"fp": fp, "detail": detail}, ensure_ascii=False, indent=1),
        encoding="utf-8")


def _fp_match(path: Path, fp: str) -> bool:
    """产物指纹校验：sidecar 缺失/损坏/不符 → False（产物视为过期）。"""
    p = _fp_path(path)
    if not p.exists():
        return False
    try:
        return json.loads(p.read_text(encoding="utf-8")).get("fp") == fp
    except Exception:  # noqa: BLE001 损坏的 sidecar 一律视为过期
        return False


def _selection_fp() -> str:
    """selection json 的口径指纹：preproc 数据源 + 消融开关 + 选择常量。

    任何一项变化都意味着既有 selection 归属旧口径，必须重算。
    """
    return _fp({
        "panels": str(PANELS_DIR) if PANELS_DIR else None,
        "name_dir": (sorted((k, str(v)) for k, v in NAME_DIR.items())
                     if NAME_DIR else None),
        "exclude": sorted(EXCLUDE_FEATURES),
        "include_fundamental": INCLUDE_FUNDAMENTAL,
        "include_alt": INCLUDE_ALT,
        "rre": [RRE_MIN_AUTOCORR, RRE_STRIDE],
        "sel_consts": [MAX_FEATURES, MIN_IC_DAYS,
                       RESERVED_FUNDAMENTAL_SLOTS, RESERVED_ALT_SLOTS,
                       DEDUP_TOP_CANDIDATES, DPP_SIGMA, QUALITY_WINDOW],
        # P1 选择治理开关：仅在非默认值时入指纹，默认态与历史指纹逐字节一致
        **({"alpha360_cap": ALPHA360_CAP} if ALPHA360_CAP >= 0 else {}),
        **({"quality_metric": QUALITY_METRIC} if QUALITY_METRIC != "ic" else {}),
    })


def _sel_files_fingerprint() -> dict:
    """selection json 的**内容**指纹（md5）——selection 重算后内容若逐字
    相同则 pred 无须重训；内容真的变了 → pred 指纹变 → 重训。

    注意排除 sidecar（``*.fp.json``）：pathlib 的 glob 模式 ``y*__h*.json``
    不做整名锚定，会匹配到 ``y2019__h1.json.fp.json``。"""
    sel_dir = OUT / "selection"
    if not sel_dir.exists():
        return {}
    return {p.name: _fp(p.read_bytes())
            for p in sorted(sel_dir.glob("y*__h*.json"))
            if not p.name.endswith(".fp.json")}


def _predict_fp(years: list[int]) -> str:
    """pred parquet 的口径指纹：selection 指纹 + selection 内容 + 标签口径
    + 模型网格（含超参单一真源）+ 滚动训练常量 + **年份覆盖范围**。

    年份范围入指纹的原因：--quick 冒烟只算 2019 一年，产物文件名与全量
    完全相同——不入指纹则 quick 先跑、全量后跑会静默复用 1 年冒烟 pred。
    """
    from model.params import DEFAULT_MODEL_PARAMS
    grid = {k: [v["key"], v["params"], v["window"]]
            for k, v in _build_model_grid().items()}
    return _fp({
        "select": _selection_fp(),
        "sel_files": _sel_files_fingerprint(),
        "tradable_labels": USE_TRADABLE_LABELS,
        # 标签工程臂（10-04）：mode/window/method 任一变化 → pred 失配重训
        "label": [LABEL_MODE, LABEL_WINDOW, LABEL_METHOD],
        "grid": grid,
        "model_params": str(DEFAULT_MODEL_PARAMS),
        "roll": [N_FOLDS, N_FOLDS_LONG, MIN_TRAIN],
        "years": list(years),
        # 市场状态特征臂：开关 + 指数清单 + 特征集版本（改特征定义时
        # model/index_features.MARKET_FEAT_VERSION 须 +1，此处自动失配重训）。
        # key 名保持 857df0a 改名前原样：payload 入指纹哈希，key 一变全部存量
        # pred 指纹失配 ⇒ 全量重训，故模块改名不连带改这里。
        "market_features": (MARKET_FEATURES_ON, list(MARKET_FEATURE_INDICES),
                            _market_feat_version()),
        # 宏观市场状态特征臂（altf P1）：开关 + 特征集版本
        "macro_features": (MACRO_FEATURES_ON, _macro_feat_version()),
        # 快讯情绪特征臂（altf P1）：开关 + 面板清单 + 版本
        "news_features": (NEWS_FEATURES_ON, list(NEWS_FEATURE_PANELS),
                          NEWS_FEAT_VERSION),
        # 模型子集（2026-10-26）：只在非空时入指纹，避免给既有全网格产物
        # 平白制造指纹失配（空 = 历史口径逐字节不变）
        **({"model_filter": list(MODEL_FILTER)} if MODEL_FILTER else {}),
        **({
            "extra_models": {
                k: [v["key"], v["params"], v["window"]]
                for k, v in _build_model_grid(include_extra=True).items()
                if k in MODEL_FILTER and k not in grid
            }
        } if MODEL_FILTER and any(k not in grid for k in MODEL_FILTER) else {}),
    })


def _market_feat_version() -> int:
    """index_features 特征集版本（懒 import；模块缺失时视为 0）。"""
    try:
        from model.index_features import MARKET_FEAT_VERSION
        return int(MARKET_FEAT_VERSION)
    except ImportError:
        return 0


def _macro_feat_version() -> int:
    """calendar_features 特征集版本（懒 import；模块缺失时视为 0）。"""
    try:
        from model.calendar_features import MACRO_FEAT_VERSION
        return int(MACRO_FEAT_VERSION)
    except ImportError:
        return 0


def _backtest_fp(execution: str, pred_path: Path) -> str:
    """单个 pred 组合的 eq 指纹：执行价 + 成本真源 + **该 pred 文件的内容
    指纹**（size+mtime_ns）。pred 重训覆盖 → mtime 变 → eq 自动失效重算；
    只重跑 backtest 时 pred 未动 → 命中断点续跑。"""
    return _fp({
        "execution": execution,
        "costs": str(Config.costs()),
        "pred": [pred_path.name, pred_path.stat().st_size,
                 pred_path.stat().st_mtime_ns],
    })


def stage_backtest(quick: bool = False, execution: str = "open"):
    """组合回测。

    execution: 成交价口径。open = T+1 开盘成交（默认，可执行定版口径，正名产物）；
        close = T 收盘成交（乐观上限对照，_close 后缀）；vwap = T+1 VWAP（次披露）。
        执行价分段仅支持 h=1 结算（§1.7 推论①：h=1 回测≠只用 h1 模型，ens/生产链
        全覆盖）；h>1 native 结算诊断行仅 close 臂产出。
    """
    from backtest.costs import default_costs
    from backtest.engine import VectorBacktest, build_execution_split
    from factor.preprocessing import neutralize
    from strategy.cross_section import TopFracLongOnly

    t0 = time.time()
    base = load_base()
    close = base["close"]
    buy_same, sell_same = load_same_day_masks()
    cov = base["cov"]
    costs = default_costs()
    eq_dir = OUT / f"equity{_exec_sfx(execution)}"
    eq_dir.mkdir(parents=True, exist_ok=True)
    fill = None
    if execution != "close":
        fp = OUT / "_base" / f"{execution}_adj.parquet"
        if not fp.exists():
            raise FileNotFoundError(f"{fp} 缺失：先跑 --stage prep 重建基础面板")
        fill = pd.read_parquet(fp)
        log.info("执行价口径: %s（fill=%s）", execution, fp.name)

    pred_files = sorted((OUT / "pred").glob("*.parquet"))
    if MODEL_FILTER:
        pred_files = [p for p in pred_files
                      if p.stem.split("__")[0] in MODEL_FILTER]
    if quick:
        pred_files = [p for p in pred_files if p.stem in ("gbdt__h1",)]
    rows_overall, rows_yearly = [], []
    for pf in pred_files:
        mname, hs = pf.stem.split("__")
        h = int(hs[1:])
        if execution != "close" and h != 1:
            log.warning("[execution=%s] 跳过 h>1 组合 %s（执行价模式仅 h=1）",
                        execution, pf.stem)
            continue
        pred = pd.read_parquet(pf)
        oos_days = pred.index
        fwd = close.pct_change(fill_method=None) if h == 1 else \
            close.pct_change(h, fill_method=None).shift(-h)
        fwd = fwd.loc[oos_days]
        buy_oos = buy_same.reindex(index=oos_days, columns=close.columns).fillna(True)
        sell_oos = sell_same.reindex(index=oos_days, columns=close.columns).fillna(True)

        sig_variants = {"raw": pred}
        try:
            sig_variants["neut"] = neutralize(
                pred,
                market_cap_panel=cov.get("size"),
                industry_panel=cov.get("industry"),
                extra_covariates={k: v for k, v in cov.items()
                                  if k not in ("size", "industry")},
            )
        except Exception as e:  # noqa: BLE001
            log.warning("中性化失败（退化为 raw）: %s", str(e)[:80])

        bench_idx = base["bench_index"].reindex(oos_days).fillna(0.0)
        bench_eqw = base["bench_eqw"].reindex(oos_days).fillna(0.0)
        freqs = ["M"] if quick else FREQ_BY_HORIZON.get(h, ["M"])
        for freq in freqs:
            for sname, sig in sig_variants.items():
                for frac in FRACS:
                    stag = "neut" if sname == "neut" else "raw"
                    run_id = f"{mname}__h{h}__{freq}__{stag}__f{frac:.2f}"
                    eq_path = eq_dir / f"eq__{run_id}.csv"
                    bfp = _backtest_fp(execution, pf)
                    if not _fp_match(eq_path, bfp):
                        if eq_path.exists():
                            log.warning("[eq 指纹失配] %s 产物过期，重算"
                                        "（口径或 pred 已变）", run_id)
                        strat = TopFracLongOnly(frac=frac, weight_mode="equal")
                        rb_exec = None
                        exec_split = None
                        if execution != "close":
                            # 次日执行价模式（仅 h=1）：信号 shift(1)（T 收盘产生的
                            # 信号在 T+1 执行），调仓日 = 信号日次一交易日。
                            # 可交易性不再预掩码信号（那会把已持有的票踢出目标、
                            # 等于强制平仓）：改为给引擎传执行日方向掩码，由引擎
                            # 单边约束「不可买不加仓 / 不可卖不减仓」。
                            if h != 1:
                                log.warning("[execution=%s] 跳过 h>1: %s",
                                            execution, run_id)
                                continue
                            sig_used = sig.shift(1)
                            s_ = pd.Series(oos_days, index=oos_days)
                            period = {"D": "D", "W": "W"}.get(freq, "M")
                            firsts = s_.groupby(s_.index.to_period(period)).first()
                            pos_ = {d: i for i, d in enumerate(oos_days)}
                            rb_signal = set()
                            rb_exec = set()
                            for t in firsts:
                                i_ = pos_[t]
                                if i_ + 1 < len(oos_days):
                                    rb_signal.add(t)
                                    rb_exec.add(oos_days[i_ + 1])
                            if not rb_exec:
                                log.warning("[%s] 无有效调仓日，跳过", run_id)
                                continue
                            # build 收信号日 T，run 收执行日 E=T+1
                            # （2026-10-19 口径修复；此前两者都传 E，open 退化为收盘）
                            exec_split = build_execution_split(fill, close, rb_signal)
                        bt = VectorBacktest(strategy=strat,
                                            rebalance_freq=("M" if freq == "2M" else freq),
                                            initial_capital=1_000_000.0, costs=costs)
                        try:
                            if execution != "close":
                                res = bt.run(sig_used, fwd, horizon=1,
                                             buyable_mask=buy_oos,
                                             sellable_mask=sell_oos,
                                             rebalance_days=rb_exec,
                                             execution_split=exec_split)
                            else:
                                res = bt.run(sig, fwd, horizon=h,
                                             buyable_mask=buy_oos,
                                             sellable_mask=sell_oos,
                                             rebalance_days=rb_exec)
                        except ValueError as e:
                            log.warning("[%s] 不可行: %s", run_id, str(e)[:100])
                            continue
                        pd.DataFrame({
                            "equity": res.equity_curve,
                            "daily_ret": res.daily_returns,
                            "bench_index": bench_idx,
                            "bench_eqw": bench_eqw,
                            "turnover": res.turnover_series,
                        }).to_csv(eq_path, encoding="utf-8-sig")
                        _fp_write(eq_path, bfp, {"run_id": run_id,
                                                 "execution": execution})
                    eq = pd.read_csv(eq_path, index_col=0, parse_dates=True)
                    dr = eq["daily_ret"]
                    m = res_metrics(dr, bench_idx, eq.get("turnover"))

                    row = {
                        "run_id": run_id, "model": mname, "horizon": h,
                        "freq": freq, "neut": sname == "neut", "frac": frac,
                        "annual": m["annual"], "excess_idx": m["excess"],
                        "excess_eqw": m["annual"] - ann(bench_eqw),
                        "sharpe": m["sharpe"],
                        "sharpe_t_stat": m["sharpe_t_stat"],
                        "years_to_prove": m["years_to_prove"],
                        "excess_t_stat": m["excess_t_stat"],
                        "ir": m["ir"],
                        "max_dd": m["max_dd"], "turnover": m["turnover"],
                        "beta": m["beta"], "n_days": len(eq),
                    }
                    rows_overall.append(row)
                    rows_yearly.extend(
                        _yearly_rows(row, dr, bench_idx, eq.get("turnover")))
                    log.info("[%s] 年化=%.2f%% 超额(指数)=%+.2f%% Sharpe=%.2f 换手=%.1f%%",
                             run_id, row["annual"] * 100, row["excess_idx"] * 100,
                             row["sharpe"], row["turnover"] * 100)

    sfx = _exec_sfx(execution)
    pd.DataFrame(rows_overall).to_csv(OUT / f"metrics_overall{sfx}.csv",
                                      index=False, encoding="utf-8-sig")
    pd.DataFrame(rows_yearly).to_csv(OUT / f"metrics_yearly{sfx}.csv",
                                     index=False, encoding="utf-8-sig")
    log.info("backtest 完成 %.0fs（%d 组合）", time.time() - t0, len(rows_overall))


def stage_smallcap(quick: bool = False):
    """聚焦子网格：验证 A股小盘溢价 × 集中度 × 信号加权 的增厚空间。

    锁全网格核心最优形态（SC_MODEL×SC_HORIZON×SC_FREQ），扫描：
      - 中性化口径四臂：raw（不中性）/ inds（只行业中性，保留市值）
        / style（**只中性化量价风格 mom/vol/turn，保留市值与行业**）
        / neut（五因子全上，把 log 市值一同回归清零）
        —— raw→style→neut 两段差 = 量价风格贡献 / 市值贡献。
      - frac：{0.20, 0.10, 0.05}，越集中 alpha 浓度越高、波动也越大；
      - weight：equal（等权）/ factor（按信号强度加权，强信号更大仓位）。
    共 4×3×2=24 个组合。产出 equity_smallcap/*.csv + metrics_smallcap*.csv。

    SC_MODEL 可用 ``--sc-model`` 覆盖（生产口径为 ens_h1h5）；覆盖时产物加
    ``__<model>`` 后缀，避免覆盖出厂 gbdt 子网格的多臂对照表。

    推断对齐：h=1 日频收益，月频调仓（M），小盘换手高——成本用项目固化
    default_costs（对小盘滑点略乐观，结论仅作方向参考）。
    """
    from backtest.costs import default_costs
    from backtest.engine import VectorBacktest
    from factor.preprocessing import neutralize
    from strategy.cross_section import TopFracLongOnly

    t0 = time.time()
    base = load_base()
    close = base["close"]
    cov = base["cov"]
    costs = default_costs()

    mname, h, freq = SC_MODEL, SC_HORIZON, SC_FREQ
    pf = OUT / "pred" / f"{mname}__h{h}.parquet"
    if not pf.exists():
        raise FileNotFoundError(f"缺少预测 {pf}，先跑 --stage predict")

    pred = pd.read_parquet(pf)
    oos_days = pred.index
    buy_same, sell_same = load_same_day_masks()
    buy_oos = buy_same.reindex(index=oos_days, columns=close.columns).fillna(True)
    sell_oos = sell_same.reindex(index=oos_days, columns=close.columns).fillna(True)
    fwd = close.pct_change(fill_method=None)   # h=1 单日收益，引擎约定
    fwd = fwd.loc[oos_days]
    bench_idx = base["bench_index"].reindex(oos_days).fillna(0.0)
    bench_eqw = base["bench_eqw"].reindex(oos_days).fillna(0.0)

    # 中性化口径四臂（2026-09-18 补第 4 臂）：
    #   raw   不中性化（保留全部风格暴露）
    #   inds  只回归行业哑变量（保留 size + 量价风格）
    #   style **只回归量价风格 mom/vol/turn**，保留 size 与行业暴露
    #   neut  五因子全上（size + industry + mom + vol + turn）= 历史主线口径
    # 为什么要补 style：历史只测过 raw / inds / neut 三档，而 neut 把 log 市值
    # 一并清零，−6.4pp 的年化超额损失被笼统归给「抹平小盘溢价」（代码注释假设，
    # 从未实测）。raw→style→neut 的两段差可把该损失拆成
    # 「量价风格贡献（raw→style）」与「市值贡献（style→neut）」。
    sig_variants = {"raw": pred}
    if cov.get("industry") is not None:
        sig_variants["inds"] = neutralize(
            pred, market_cap_panel=None, industry_panel=cov["industry"])
    style_keys = [k for k in ("mom", "vol", "turn") if cov.get(k) is not None]
    if style_keys:
        sig_variants["style"] = neutralize(
            pred, market_cap_panel=None, industry_panel=None,
            extra_covariates={k: cov[k] for k in style_keys})
    if cov.get("size") is not None and style_keys:
        sig_variants["neut"] = neutralize(
            pred, market_cap_panel=cov["size"],
            industry_panel=cov.get("industry"),
            extra_covariates={k: cov[k] for k in style_keys})
    log.info("[smallcap] 信号变体: %s", list(sig_variants))

    rb = None  # h=1 用引擎默认月频日历调仓
    eq_dir = OUT / "equity_smallcap"
    eq_dir.mkdir(parents=True, exist_ok=True)
    rows_overall, rows_yearly = [], []
    for sname, sig in sig_variants.items():
        for frac in SC_FRACS:
            for wmode in SC_WEIGHTS:
                run_id = f"{mname}__h{h}__{freq}__{sname}__f{frac:.2f}__{wmode}"
                eq_path = eq_dir / f"eq__{run_id}.csv"
                strat = TopFracLongOnly(frac=frac, weight_mode=wmode)
                bt = VectorBacktest(strategy=strat, rebalance_freq=freq,
                                    initial_capital=1_000_000.0, costs=costs)
                try:
                    # T 日收盘成交：方向掩码按当日状态约束（不可卖不减仓）
                    res = bt.run(sig, fwd, horizon=h,
                                 buyable_mask=buy_oos, sellable_mask=sell_oos,
                                 rebalance_days=rb)
                except ValueError as e:
                    log.warning("[%s] 不可行: %s", run_id, str(e)[:100])
                    continue
                pd.DataFrame({
                    "equity": res.equity_curve,
                    "daily_ret": res.daily_returns,
                    "bench_index": bench_idx,
                    "bench_eqw": bench_eqw,
                    "turnover": res.turnover_series,
                }).to_csv(eq_path, encoding="utf-8-sig")

                dr = res.daily_returns
                m = res_metrics(dr, bench_idx, res.turnover_series)
                row = {
                    "run_id": run_id, "model": mname, "horizon": h,
                    "freq": freq, "neut": sname, "frac": frac, "weight": wmode,
                    "annual": m["annual"], "excess_idx": m["excess"],
                    "excess_eqw": m["annual"] - ann(bench_eqw),
                    "sharpe": m["sharpe"], "ir": m["ir"],
                    "max_dd": m["max_dd"], "turnover": m["turnover"],
                    "beta": m["beta"], "n_days": len(dr.dropna()),
                }
                rows_overall.append(row)
                rows_yearly.extend(
                    _yearly_rows(row, dr, bench_idx, res.turnover_series))
                log.info("[%s] 年化=%.2f%% 超额(指数)=%+.2f%% 超额(等权)=%+.2f%% "
                         "Sharpe=%.2f 换手=%.1f%%", run_id, row["annual"] * 100,
                         row["excess_idx"] * 100, row["excess_eqw"] * 100,
                         row["sharpe"], row["turnover"] * 100)

    sfx = "" if SC_MODEL == SC_MODEL_DEFAULT else f"__{SC_MODEL}"
    pd.DataFrame(rows_overall).to_csv(OUT / f"metrics_smallcap{sfx}.csv",
                                      index=False, encoding="utf-8-sig")
    pd.DataFrame(rows_yearly).to_csv(OUT / f"metrics_smallcap{sfx}_yearly.csv",
                                     index=False, encoding="utf-8-sig")
    log.info("smallcap 完成 %.0fs（%d 组合, model=%s）",
             time.time() - t0, len(rows_overall), SC_MODEL)


def stage_ensemble(quick: bool = False, execution: str = "open"):
    """多模型集成 + 跨 horizon 合成子网格。

    用户确认方向（2026-09-03）：做 ridge+gbdt+ranker 秩平均、h1+h5 信号合成，
    检验信号端集成能否突破 single-model 的超额天花板（smallcap 最优 9.7%）。

    合成变体：
      ens_rgr  : ridge+gbdt+ranker 的 h1 截面秩平均（跨模型去单一噪声）
      ens_h1h5 : gbdt 的 h1 与 h5 信号截面秩平均（long+h5 视野叠加）
      ens_all  : ens_rgr 再与 gbdt h5/h10 合成（模型×horizon 全集成）
    回测形态：跟 smallcap 最优口径（M 月频, inds 只行业中性, equal 等权），
    frac 用 0.10 / 0.20 两组；对照 raw（不中性）同 frac。产出
    pred/ens_*.parquet + equity_ensemble/*.csv + metrics_ensemble.csv。
    execution（09-22 接入）：集成结算 h=1，open/vwap 走信号预掩码 + 次日
    执行价分段（与 stage_backtest h=1 路径同一处理），命名经 _exec_sfx。
    """
    from backtest.costs import default_costs
    from backtest.engine import VectorBacktest, build_execution_split
    from factor.preprocessing import neutralize
    from stats.ic import calc_ic_series
    from strategy.cross_section import TopFracLongOnly

    t0 = time.time()
    base = load_base()
    close = base["close"]
    buy_same, sell_same = load_same_day_masks()
    cov = base["cov"]
    costs = default_costs()
    h, freq, wmode = 1, "M", "equal"
    fwd = close.pct_change(fill_method=None).reindex(close.index)

    def _load(m):
        return pd.read_parquet(OUT / "pred" / f"{m}.parquet")

    if not (OUT / "pred" / "ridge__h1.parquet").exists():
        raise FileNotFoundError("缺 ridge__h1，先跑 --stage predict")

    variants = {}
    variants["ens_rgr"] = _rank_average([_load("ridge__h1"),
                                         _load("gbdt__h1"), _load("ranker__h1")])
    variants["ens_h1h5"] = _rank_average([_load("gbdt__h1"),
                                          _load("gbdt__h5")])
    vars_all = [_load("ridge__h1"), _load("gbdt__h1"), _load("ranker__h1"),
                _load("gbdt__h5"), _load("gbdt__h10")]
    variants["ens_all"] = _rank_average(vars_all)

    pred_dir = OUT / "pred"
    for vname, v in variants.items():
        write_parquet_atomic(v.reindex(columns=close.columns).astype(np.float32), 
            pred_dir / f"{vname}__h{h}.parquet")
        log.info("[ensemble] %s -> OOS IC=%.4f",
                 vname, float(calc_ic_series(v, fwd.shift(-1)).mean()))

    # 回测窗口 = 集成信号自身的索引（2018+）。不可用 close 全索引：预热期
    # （2016-2017）无信号空仓、收益恒 0，却计入基准对比，会把年化与超额
    # 系统性稀释（2026-09-08 ortho 集成实测 +9.9% vs 主口径 +13.3%）。
    oos_days = variants["ens_rgr"].index
    fwd = fwd.loc[oos_days]
    buy_oos = buy_same.reindex(index=oos_days, columns=close.columns).fillna(True)
    sell_oos = sell_same.reindex(index=oos_days, columns=close.columns).fillna(True)
    bench_idx = base["bench_index"].reindex(oos_days).fillna(0.0)
    bench_eqw = base["bench_eqw"].reindex(oos_days).fillna(0.0)

    exec_split = None
    rb_exec = None
    if execution != "close":
        fp = OUT / "_base" / f"{execution}_adj.parquet"
        if not fp.exists():
            raise FileNotFoundError(f"{fp} 缺失：先跑 --stage prep 重建基础面板")
        fill = pd.read_parquet(fp)
        firsts = CAL.month_firsts(oos_days)
        pos_ = {d: i for i, d in enumerate(oos_days)}
        rb_signal = {t for t in firsts if pos_[t] + 1 < len(oos_days)}
        rb_exec = {oos_days[pos_[t] + 1] for t in rb_signal}
        # build 收信号日 T，run 收执行日 E=T+1（2026-10-19 口径修复）
        exec_split = build_execution_split(fill, close, rb_signal)
        log.info("[ensemble] 执行价口径: %s（fill=%s，调仓日=T 信号日次一交易日，%d 个）",
                 execution, fp.name, len(rb_exec))

    eq_dir = OUT / f"equity_ensemble{_exec_sfx(execution)}"
    eq_dir.mkdir(parents=True, exist_ok=True)
    rows_overall, rows_yearly = [], []
    for hname, sig in variants.items():
        sig = sig.reindex(index=oos_days, columns=close.columns)
        neut_variants = {"raw": sig}
        if cov.get("industry") is not None:
            neut_variants["inds"] = neutralize(
                sig, market_cap_panel=None, industry_panel=cov["industry"])
        for sname, sg in neut_variants.items():
            for frac in ([0.10] if quick else [0.10, 0.20]):
                run_id = f"ens_{hname}__h{h}__{freq}__{sname}__f{frac:.2f}__{wmode}"
                eq_path = eq_dir / f"eq__{run_id}.csv"
                strat = TopFracLongOnly(frac=frac, weight_mode=wmode)
                bt = VectorBacktest(strategy=strat, rebalance_freq=freq,
                                    initial_capital=1_000_000.0, costs=costs)
                try:
                    if execution == "close":
                        res = bt.run(sg, fwd, horizon=h,
                                     buyable_mask=buy_oos,
                                     sellable_mask=sell_oos,
                                     rebalance_days=None)
                    else:
                        # 信号只做位移；可交易性交给引擎按方向约束
                        res = bt.run(sg.shift(1), fwd, horizon=1,
                                     buyable_mask=buy_oos,
                                     sellable_mask=sell_oos,
                                     rebalance_days=rb_exec,
                                     execution_split=exec_split)
                except ValueError as e:
                    log.warning("[%s] 不可行: %s", run_id, str(e)[:100])
                    continue
                pd.DataFrame({
                    "equity": res.equity_curve, "daily_ret": res.daily_returns,
                    "bench_index": bench_idx, "bench_eqw": bench_eqw,
                    "turnover": res.turnover_series,
                }).to_csv(eq_path, encoding="utf-8-sig")
                dr = res.daily_returns
                m = res_metrics(dr, bench_idx, res.turnover_series)
                row = {
                    "run_id": run_id, "ensemble": hname, "horizon": h,
                    "freq": freq, "neut": sname, "frac": frac, "weight": wmode,
                    "annual": m["annual"], "excess_idx": m["excess"],
                    "excess_eqw": m["annual"] - ann(bench_eqw),
                    "sharpe": m["sharpe"], "ir": m["ir"],
                    "max_dd": m["max_dd"], "turnover": m["turnover"],
                    "beta": m["beta"], "n_days": len(dr.dropna()),
                }
                rows_overall.append(row)
                rows_yearly.extend(
                    _yearly_rows(row, dr, bench_idx, res.turnover_series))
                log.info("[%s] 年化=%.2f%% 超额(指数)=%+.2f%% 超额(等权)=%+.2f%% "
                         "Sharpe=%.2f 换手=%.1f%%", run_id, row["annual"] * 100,
                         row["excess_idx"] * 100, row["excess_eqw"] * 100,
                         row["sharpe"], row["turnover"] * 100)

    esfx = _exec_sfx(execution)
    pd.DataFrame(rows_overall).to_csv(OUT / f"metrics_ensemble{esfx}.csv",
                                      index=False, encoding="utf-8-sig")
    pd.DataFrame(rows_yearly).to_csv(OUT / f"metrics_ensemble_yearly{esfx}.csv",
                                     index=False, encoding="utf-8-sig")
    log.info("ensemble 完成 %.0fs（%d 组合）", time.time() - t0, len(rows_overall))


def main():
    ap = argparse.ArgumentParser(description="全A多年度滚动训练实验")
    ap.add_argument("--stage", default="all",
                    choices=["prep", "select", "predict", "backtest", "smallcap",
                             "ensemble", "all"])
    ap.add_argument("--quick", action="store_true", help="冒烟模式（1年×h1×gbdt×M）")
    ap.add_argument("--horizons", default=None,
                    help="select/predict 阶段限定 horizon，逗号分隔（2026-11-29 起 "
                         "select 同样生效：特征选择按 (年, horizon) 逐个落盘，限定 "
                         "horizon 可省掉不需要的扫描；已落盘的按指纹跳过）")
    ap.add_argument("--ablation", action="store_true",
                    help="消融对照组：排除 A+B 基本面族，输出到 alla_rolling_nofund")
    ap.add_argument("--preproc", default=None,
                    choices=["zscore", "ortho", "mixed", "ortho_fundind"],
                    help="特征预处理口径：zscore(全局截面z，历史主线对照臂) / "
                         "ortho(因子层行业+市值中性化，主实验最优口径) / "
                         "mixed(基本面族中性化+量价zscore) / "
                         "ortho_fundind(E5臂：基本面族只剥行业保市值风格，"
                         "读 panels_neu_fundind，批次 6)；"
                         "未指定时回退 zscore 并告警")
    ap.add_argument("--execution", default="open", choices=["close", "open", "vwap"],
                    help="backtest/ensemble 阶段成交价口径（2026-09-22 定版）："
                         "open(T+1开盘,可执行定版,正名产物,默认) / "
                         "close(T收盘,乐观上限对照,_close后缀) / vwap(T+1 VWAP次披露)；"
                         "执行价分段仅 h=1 结算（h>1 诊断行仅 close 臂产出）")
    ap.add_argument("--exclude-features", default=None,
                    help="消融臂：逗号分隔的特征名，select 阶段硬剔除"
                         "（候选池 + 全部保留席位）；须配 --out-tag 防覆盖主实验")
    ap.add_argument("--force-features", default=None,
                    help="强制入模臂：逗号分隔的特征名，select 阶段绕过候选池竞争"
                         "直接追加进最终特征集（E4 换注入方式）；只有 panels/ 原始版"
                         "的因子自动走 name_dir 旁路；须配 --out-tag 防覆盖")
    ap.add_argument("--alpha360-cap", type=int, default=-1,
                    help="P1 特征治理：alpha360_* 进 DPP 候选池的席位上限（-1=不限；"
                         "0=整族移出；N>0=按 OHLCVV 通道轮转至多 N 席；非负须配 --out-tag）")
    ap.add_argument("--quality-metric", default="ic", choices=["ic", "icir"],
                    help="P1 特征治理：质量窗打分口径（ic=历史 |mean(IC)|；"
                         "icir=|ICIR|+前后半窗同号约束；非默认须配 --out-tag）")
    ap.add_argument("--tradable-labels", action="store_true",
                    help="训练标签掩掉买不进的样本（T+1 成交口径可交易掩码）；"
                         "默认关闭 = 主实验现行口径。须配 --out-tag 防覆盖")
    ap.add_argument("--models", default=None,
                    help="只跑指定模型（逗号分隔，名字见 _build_model_grid，"
                         "如 gbdt）；默认全网格。跑特征增量 A/B 时省训练成本；"
                         "须配 --out-tag 防覆盖")
    ap.add_argument("--label-mode", default=None,
                    choices=["rank", "gauss_rank", "zscore", "raw"],
                    help="标签工程臂①（Label Alchemy 转译）：训练标签截面变换。"
                         "gauss_rank = 截面正态得分（该论文最佳形态）。"
                         "须配 --out-tag 防覆盖")
    ap.add_argument("--label-window", default=None, choices=["cc", "co"],
                    help="标签工程臂②（Label Horizon Paradox 转译）：训练标签"
                         "前瞻窗口。co = 隔夜段 close→next open（仅 h=1，"
                         "须配 --horizons 1）。须配 --out-tag 防覆盖")
    ap.add_argument("--label-method", default=None,
                    choices=["return", "ir", "calmar"],
                    help="标签工程臂③（AI29）：另类标签。ir/calmar 走超额口径"
                         "（基准 = bench_index 累计复原）。须配 --out-tag 防覆盖")
    ap.add_argument("--market-features", action="store_true",
                    help="市场状态特征臂（国金19 转译）：指数点位派生日级广播"
                         "特征旁路并入 GBDT 特征集（不过 select 漏斗）；"
                         "指数清单 MARKET_FEATURE_INDICES。须配 --out-tag 防覆盖")
    ap.add_argument("--macro-features", action="store_true",
                    help="宏观日历市场状态特征臂（altf P1）：alt_macro_* 市场级"
                         "广播面板 → expanding z 广播旁路并入 GBDT 特征集"
                         "（与 --market-features 并列的另一维度）。须配 --out-tag")
    ap.add_argument("--news-features", action="store_true",
                    help="快讯情绪特征臂（altf P1）：alt_news_* stock-level 面板"
                         "原值旁路并入 GBDT 特征集（模型层非线性利用，"
                         "对照等权合成稀释）。须配 --out-tag")
    ap.add_argument("--years", default=None,
                    help="增量续跑：逗号分隔的年份（如 `2026`），只重算这些年份，"
                         "其余年份沿用既有 pred 面板后整块重写。用于**数据延长**后"
                         "补最后一年（指纹不含数据末端日期，纯重跑会被跳过）。"
                         "须配 --out-tag 且要求 pred 面板已存在")
    ap.add_argument("--force-predict", action="store_true",
                    help="忽略 pred 指纹跳过、强制重训（配合 --years 时只影响该年）")
    ap.add_argument("--out-tag", default=None,
                    help="消融臂输出目录后缀 -> reports/alla_rolling_<tag>")
    ap.add_argument("--sc-model", default=None,
                    help="smallcap 子网格信号模型（默认 gbdt）；覆盖时指标产物加"
                         " __<model> 后缀，避免覆盖出厂子网格对照表")
    args = ap.parse_args()

    global INCLUDE_FUNDAMENTAL, OUT, PANELS_DIR, NAME_DIR, EXCLUDE_FEATURES
    global USE_TRADABLE_LABELS, SC_MODEL, MARKET_FEATURES_ON, FORCE_FEATURES
    global LABEL_MODE, LABEL_WINDOW, LABEL_METHOD, MACRO_FEATURES_ON
    global NEWS_FEATURES_ON
    global MODEL_FILTER
    global PREDICT_YEARS, FORCE_PREDICT
    global ALPHA360_CAP, QUALITY_METRIC
    if args.alpha360_cap >= 0:
        if not args.out_tag:
            ap.error("--alpha360-cap >= 0 须配 --out-tag：防覆盖主实验 selection/pred")
        ALPHA360_CAP = int(args.alpha360_cap)
        log.info("+++ P1 特征治理：alpha360 席位上限 = %d", ALPHA360_CAP)
    if args.quality_metric != "ic":
        if not args.out_tag:
            ap.error("--quality-metric != ic 须配 --out-tag：防覆盖主实验 selection/pred")
        QUALITY_METRIC = args.quality_metric
        log.info("+++ P1 特征治理：质量窗打分口径 = %s（含前后半窗同号约束）", QUALITY_METRIC)
    if args.sc_model:
        SC_MODEL = args.sc_model
        log.info("+++ smallcap 信号模型 -> %s（产物加 __%s 后缀）",
                 SC_MODEL, SC_MODEL)
    if args.market_features:
        if not args.out_tag:
            ap.error("--market-features 须配 --out-tag：否则 pred 产物与主实验"
                     "同目录同名，exists-skip 不会重跑（静默混口径；指纹 "
                     "sidecar 只保护后续运行，首次就会直接覆盖）")
        MARKET_FEATURES_ON = True
        from model.index_features import FEATURES_PER_INDEX
        log.info("+++ 市场状态特征臂（国金19）：指数 %s -> %d 面板广播特征旁路"
                 "并入", MARKET_FEATURE_INDICES,
                 len(MARKET_FEATURE_INDICES) * len(FEATURES_PER_INDEX))
    if args.macro_features:
        if not args.out_tag:
            ap.error("--macro-features 须配 --out-tag：否则 pred 产物与主实验"
                     "同目录同名（静默混口径；指纹 sidecar 只保护后续运行）")
        MACRO_FEATURES_ON = True
        from model.calendar_features import MACRO_STATE_PANELS
        log.info("+++ 宏观市场状态特征臂（altf P1）：%d 面板 -> expanding z "
                 "广播旁路并入", len(MACRO_STATE_PANELS))
    if args.news_features:
        if not args.out_tag:
            ap.error("--news-features 须配 --out-tag：否则 pred 产物与主实验"
                     "同目录同名（静默混口径；指纹 sidecar 只保护后续运行）")
        NEWS_FEATURES_ON = True
        log.info("+++ 快讯情绪特征臂（altf P1）：%d 面板原值旁路并入",
                 len(NEWS_FEATURE_PANELS))
    if args.tradable_labels:
        if not args.out_tag:
            ap.error("--tradable-labels 须配 --out-tag："
                     "否则会覆盖主实验 pred/（exists-skip 不会重跑，静默混口径）")
        USE_TRADABLE_LABELS = True
        log.info("+++ 训练标签：可交易掩码口径（治本，P0 §六 P1-a）")
    if any((args.label_mode, args.label_window, args.label_method)):
        if not args.out_tag:
            ap.error("--label-mode/--label-window/--label-method 须配 --out-tag："
                     "否则会覆盖主实验 pred/（exists-skip 不会重跑，静默混口径）")
        if args.label_mode:
            LABEL_MODE = args.label_mode
        if args.label_window:
            LABEL_WINDOW = args.label_window
        if args.label_method:
            LABEL_METHOD = args.label_method
        if LABEL_WINDOW == "co":
            # 隔夜段仅 h=1 定义；HORIZONS 默认含 5/10/20，必须显式 --horizons 1
            horizons_arg = (args.horizons or "").replace(" ", "")
            if horizons_arg != "1":
                ap.error("--label-window co 仅 horizon=1 定义，须同时显式 "
                         "--horizons 1（避免默认 HORIZONS 混入 h>1 后中途崩）")
        if LABEL_METHOD != "return":
            # ir/calmar 是区间路径标签（日度超额 σ / 超额 MaxDD），h=1 窗口
            # 只有 1 个日度观测 → σ 无定义必全 NaN（2026-10-04 实证）
            horizons_arg = (args.horizons or "").replace(" ", "")
            if not horizons_arg or any(h == "1" for h in horizons_arg.split(",")):
                ap.error("--label-method ir/calmar 需 ≥2 日窗口（h=1 的区间 σ/MaxDD "
                         "无定义），须显式 --horizons 且不含 1（如 --horizons 5,10,20）")
        log.info("+++ 标签工程臂：mode=%s window=%s method=%s（评价口径仍 cc 原始"
                 "收益，只换训练标签）", LABEL_MODE, LABEL_WINDOW, LABEL_METHOD)
        if LABEL_METHOD != "return":
            log.info("+++ AI29 另类标签：%s（超额口径，基准 = bench_index 累计"
                     "复原）；Label Alchemy 预期管理——除波动类标签在其证据中"
                     "跑输 raw，验收须同口径报回撤+换手", LABEL_METHOD)
    if args.exclude_features:
        if not args.out_tag:
            ap.error("--exclude-features 须配 --out-tag：否则 select/pred 产物"
                     "与主实验同目录同名，exists-skip 不会重跑（静默混口径；"
                     "指纹 sidecar 只保护后续运行，首次就会直接覆盖）")
        EXCLUDE_FEATURES.update(
            n.strip() for n in args.exclude_features.split(",") if n.strip())
        log.info("+++ 消融臂：select 阶段硬剔除 %s", sorted(EXCLUDE_FEATURES))
    if args.force_features:
        if not args.out_tag:
            ap.error("--force-features 须配 --out-tag：否则 select/pred 产物"
                     "与主实验同目录同名，exists-skip 不会重跑（静默混口径）")
        FORCE_FEATURES = tuple(
            n.strip() for n in args.force_features.split(",") if n.strip())
    if args.ablation:
        INCLUDE_FUNDAMENTAL = False
        OUT = Path("reports") / "alla_rolling_nofund"
        log.info("+++ 消融模式：关闭 A+B 基本面族，输出 -> %s", OUT)
    if args.models:
        if not args.out_tag:
            ap.error("--models 须配 --out-tag：否则 pred/equity 产物与主实验"
                     "同目录同名，exists-skip 不会重跑（静默混口径）")
        _known = set(_build_model_grid(include_extra=True))
        MODEL_FILTER = tuple(n.strip() for n in args.models.split(",")
                             if n.strip())
        _bad = [n for n in MODEL_FILTER if n not in _known]
        if _bad:
            ap.error(f"--models 未知模型 {_bad}；可选 {sorted(_known)}")
        log.info("+++ 模型子集：%s（跳过其余模型，省训练成本）",
                 list(MODEL_FILTER))
    FORCE_PREDICT = bool(args.force_predict)
    if args.years:
        if not args.out_tag:
            ap.error("--years 须配 --out-tag：增量拼接改的是该目录下的 pred，"
                     "写错目录会把别的臂的面板拼坏")
        if args.stage not in ("predict", "all"):
            ap.error("--years 只在 --stage predict 下有定义")
        try:
            PREDICT_YEARS = [int(x) for x in args.years.replace(" ", "").split(",") if x]
        except ValueError:
            ap.error(f"--years 须为逗号分隔年份，收到 {args.years!r}")
        log.info("+++ 增量预测：只重算 %s，其余年份沿用既有面板", PREDICT_YEARS)
    if args.preproc is None:
        args.preproc = "zscore"
        if args.stage == "prep":
            log.info("--preproc 未指定：prep 产物与口径无关，_base 落主臂正本 "
                     "reports/alla_rolling/_base")
        else:
            log.warning("--preproc 未指定 → 回退 zscore 口径（全局截面 z，特征源 "
                        "panels 非正交化）。主实验最优口径 = ortho（消融 +1.6pp/年），"
                        "跑最优臂须显式 --preproc ortho")
    if args.preproc == "ortho":
        OUT = Path("reports") / "alla_rolling_ortho"
        PANELS_DIR = ds_root() / "panels_neu"
        log.info("+++ 因子层正交化：特征源 -> panels_neu，输出 -> %s", OUT)
    if args.preproc == "ortho_fundind":
        OUT = Path("reports") / "alla_rolling_ortho"
        # 2026-11-18 起覆盖层只存「与 panels_neu 内容不同」的因子（省 48.55 GB
        # 重复存储）；解析顺序 = 覆盖层优先、否则回落基准层 panels_neu。
        PANELS_DIR, NAME_DIR = fundind_dirs()
        log.info("+++ E5 臂：基本面族只剥行业（基准 panels_neu + %d 个逐因子覆盖），"
                 "输出 -> %s", len(NAME_DIR), OUT)
    if args.preproc == "mixed":
        OUT = Path("reports") / "alla_rolling_mixed"
        _neu = ds_root() / "panels_neu"
        NAME_DIR = {n: _neu for n in FUNDAMENTAL_FAMILY_SETS | {"float_mktcap"}}
        log.info("+++ 混合口径：基本面/股东族 %d 因子 -> panels_neu，量价 -> panels，"
                 "输出 -> %s", len(NAME_DIR), OUT)
    if args.out_tag:
        OUT = Path("reports") / f"alla_rolling_{args.out_tag}"
        log.info("+++ 输出重定向 -> %s（防覆盖主实验产物）", OUT)
    if FORCE_FEATURES:
        # 强制入模因子的加载路径：目标面板目录（ortho=panels_neu）没有的，
        # 旁路到 panels/ 原始版（e4 交互因子为构造型组内 zscore，无需再中性化）
        src = PANELS_DIR or ds_root() / "panels"
        _raw = ds_root() / "panels"
        _bypass = [n for n in FORCE_FEATURES if not (src / f"{n}.parquet").exists()
                   and (_raw / f"{n}.parquet").exists()]
        if _bypass:
            NAME_DIR = {**NAME_DIR, **{n: _raw for n in _bypass}}
        _miss = [n for n in FORCE_FEATURES
                 if not (NAME_DIR or {}).get(n, src).joinpath(f"{n}.parquet").exists()]
        if _miss:
            raise FileNotFoundError(f"--force-features 找不到面板: {_miss}")
        log.info("+++ 强制入模臂：%d 因子绕过候选池竞争（旁路 panels/: %s）",
                 len(FORCE_FEATURES), _bypass)

    OUT.mkdir(parents=True, exist_ok=True)
    stages = [args.stage] if args.stage != "all" else \
        ["prep", "select", "predict", "backtest"]
    only_h = [int(x) for x in args.horizons.split(",")] if args.horizons else None
    for st in stages:
        log.info("===== 阶段: %s =====", st)
        if st == "prep":
            stage_prep()
        elif st == "select":
            stage_select(args.quick, only_h)
        elif st == "predict":
            stage_predict(args.quick, only_h)
        elif st == "backtest":
            stage_backtest(args.quick, execution=args.execution)
        elif st == "smallcap":
            stage_smallcap(args.quick)
        elif st == "ensemble":
            stage_ensemble(args.quick, execution=args.execution)


if __name__ == "__main__":
    main()
