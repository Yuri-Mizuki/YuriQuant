"""精简监控包 —— 生产实盘 IC/风格监控 + 因子库 IC 漂移巡检（纯计算 + JSON 输出）。

子模块：
- ``production_ic``  生产口径逐日 RankIC / 中性化 IC / 市值漂移 / 风格暴露 + 告警汇总
- ``metrics``        因子级双窗口 IC 漂移、覆盖率、单调性、中性化指标（纯函数）
- ``alerts``         阈值告警规则引擎（阈值来自 ``Config.monitoring()``）
- ``runner``         因子库轻量巡检编排（落盘 ``factor_health.json`` 供统一前端展示）
"""

from monitoring.alerts import attach_alerts, evaluate_alerts, rollup_status
from monitoring.metrics import (
    MonitorMetrics,
    compute_factor_metrics,
    load_close_panel,
    load_returns_panel,
)
from monitoring.production_ic import (
    build_production_ic_payload,
    evaluate_production_alerts,
    run_production_ic,
    summarize,
)
from monitoring.runner import load_ic_series, run_monitoring

__all__ = [
    "MonitorMetrics",
    "attach_alerts",
    "build_production_ic_payload",
    "compute_factor_metrics",
    "evaluate_alerts",
    "evaluate_production_alerts",
    "load_close_panel",
    "load_ic_series",
    "load_returns_panel",
    "rollup_status",
    "run_monitoring",
    "run_production_ic",
    "summarize",
]
