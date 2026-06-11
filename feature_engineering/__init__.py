"""
feature_engineering — 情報查核 Agent 特徵工程套件
===================================================

把 env.step() 回傳的 info['latest_tool_output']（非結構化文字 / JSON）
轉換成 RL 模型可以吃的固定維度數值向量。

Obs 維度設計（共 32 維）：
┌─────────────────────────────────┬──────┐
│ 原始 env obs（base）              │  5   │
│ 語義 Embedding（PCA 壓縮）        │ 16   │
│ 可信度訊號（Credibility）          │  6   │
│ 跨源比對特徵（Cross-Source）       │  5   │
└─────────────────────────────────┴──────┘
  Total                              32

使用方式（直接套 Wrapper，train.py 不需改）：
    from feature_engineering import FeatureEnvWrapper
    env = FeatureEnvWrapper(FactCheckEnv())
"""

from feature_engineering.env_wrapper import FeatureEnvWrapper

__all__ = ["FeatureEnvWrapper"]
