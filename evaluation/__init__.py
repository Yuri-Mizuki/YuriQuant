"""评估口径层 —— 全项目评估口径的**唯一真源**（2026-11-29 自 ``scripts/evaluation`` 晋升库层）。

本包承载「会被多个入口复用、或承载口径/真源语义」的评估件，按 README 的
库层/入口层判据从入口层上移：

- :mod:`evaluation.caliber` —— 统一评估口径唯一真源（窗口 / 信号登记 / 成本 /
  成交价 / 资金 / 掩码 / 调仓日）， ``caliber --check`` 自检登记表。
- :mod:`evaluation.signal_ensemble` —— 定版信号构造器（h1020 / defv）。
- :mod:`evaluation.fundamental_blend` —— 基本面慢信号构造（生产链复用）。
- :mod:`evaluation.horizon_mix` —— horizon 混合消融与 ``load`` 口径工具。
"""
