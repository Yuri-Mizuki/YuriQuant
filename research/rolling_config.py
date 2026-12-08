"""全A滚动实验不可变配置与自动口径指纹（``RunConfig``）。

将原先分散在 ``rolling_grid_alla.py`` 模块顶部的 20+ 个可变全局变量收敛为一个
不可变 dataclass，指纹由配置字段自动派生，默认态与既有产物指纹逐字节一致。
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path

from research.feature_select import SelectConfig


def stable_fp(obj) -> str:
    """确定性 md5 短指纹（12 位，与存量 ``*.fp.json`` 逐字节兼容）。"""
    blob = json.dumps(obj, sort_keys=True, ensure_ascii=False, default=str)
    return hashlib.md5(blob.encode("utf-8")).hexdigest()[:12]


@dataclass(frozen=True)
class RollingConfig:
    """全A滚动实验一次运行的完整不可变配置。"""
    out_dir: Path = Path("reports") / "alla_rolling"
    panels_dir: Path | None = None
    name_dir: dict[str, Path] | None = None

    select: SelectConfig = field(default_factory=SelectConfig)
    exclude_features: frozenset[str] = frozenset()
    force_features: tuple[str, ...] = ()
    ic_source: str = "raw"

    tradable_labels: bool = False
    label_mode: str = "rank"
    label_window: str = "cc"
    label_method: str = "return"
    label_neutralize: str = "none"

    market_features: bool = False
    market_indices: tuple[str, ...] = ("000001_SH", "399317_SZ")
    macro_features: bool = False
    news_features: bool = False
    news_panels: tuple[str, ...] = ()
    news_version: int = 1

    model_filter: tuple[str, ...] = ()
    n_folds: int = 4
    n_folds_long: int = 2
    min_train: int = 250

    def selection_fp(self) -> str:
        """selection json 的口径指纹（默认态与历史指纹逐字节一致）。"""
        s = self.select
        payload = {
            "panels": str(self.panels_dir) if self.panels_dir else None,
            "name_dir": (sorted((k, str(v)) for k, v in self.name_dir.items())
                         if self.name_dir else None),
            "exclude": sorted(self.exclude_features),
            "include_fundamental": s.include_fundamental,
            "include_alt": s.include_alt,
            "rre": [s.rre_min_autocorr, s.rre_stride],
            "sel_consts": [
                s.max_features, s.min_ic_days,
                s.reserved_fundamental_slots, s.reserved_alt_slots,
                s.dedup_top_candidates, s.dpp_sigma, s.quality_window,
            ],
            **({"alpha360_cap": s.alpha360_cap} if s.alpha360_cap >= 0 else {}),
            **({"quality_metric": s.quality_metric} if s.quality_metric != "ic" else {}),
            **({"ic_source": self.ic_source} if self.ic_source != "raw" else {}),
            **({"online_only": "allowlist_v4"} if s.online_only else {}),
            **({"reserved_max_corr": s.reserved_max_corr} if s.reserved_max_corr > 0.0 else {}),
        }
        return stable_fp(payload)

    def predict_fp(
        self,
        years: list[int],
        *,
        sel_files_fp: dict[str, str],
        base_grid: dict[str, dict],
        full_grid: dict[str, dict],
        default_model_params: dict,
        market_feat_version: int,
        macro_feat_version: int,
    ) -> str:
        """pred parquet 的口径指纹（默认态与历史指纹逐字节一致）。"""
        grid = {k: [v["key"], v["params"], v["window"]] for k, v in base_grid.items()}
        payload = {
            "select": self.selection_fp(),
            "sel_files": sel_files_fp,
            "tradable_labels": self.tradable_labels,
            "label": [self.label_mode, self.label_window, self.label_method],
            "grid": grid,
            "model_params": str(default_model_params),
            "roll": [self.n_folds, self.n_folds_long, self.min_train],
            "years": list(years),
            "market_features": (self.market_features, list(self.market_indices), market_feat_version),
            "macro_features": (self.macro_features, macro_feat_version),
            "news_features": (self.news_features, list(self.news_panels), self.news_version),
            **({"model_filter": list(self.model_filter)} if self.model_filter else {}),
            **({"label_neutralize": self.label_neutralize} if self.label_neutralize != "none" else {}),
            **({
                "extra_models": {
                    k: [v["key"], v["params"], v["window"]]
                    for k, v in full_grid.items()
                    if k in self.model_filter and k not in grid
                }
            } if self.model_filter and any(k not in grid for k in self.model_filter) else {}),
        }
        return stable_fp(payload)


__all__ = ["RollingConfig", "stable_fp"]
