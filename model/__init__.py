"""
model —— 模型层（标签、预测器、超参真源、观点注入与特征构造）。

核心组件：
- ``labels``            horizon × mode 标签构造 + embargo
- ``predictor``         Ridge / LightGBM / Ranker / TabPFN / TabICL / Causilo 截面预测器
- ``params``            模型超参唯一真源
- ``views``             预测层观点注入（特征复制 ×k / TwoStagePredictor）
- ``calendar_features`` / ``index_features``
"""
from model.labels import build_label_pair, build_labels, forward_returns
from model.predictor import (
    PREDICTORS,
    BasePredictor,
    LGBMPredictor,
    RidgePredictor,
    fit_predict_oos,
    rolling_oos,
)

__all__ = [
    "build_labels", "build_label_pair", "forward_returns",
    "BasePredictor", "RidgePredictor", "LGBMPredictor", "PREDICTORS",
    "fit_predict_oos", "rolling_oos",
]
