"""
evaluate — 情報查核 Agent 評估套件
=====================================

兩層評估：
  1. 策略效率 (Policy Efficiency)
       工具調用次數、提早結束率、平均步數、Reward 分布
  2. 分類準確度 (Classification Accuracy)
       Precision / Recall / F1（對照標注資料集）
       混淆矩陣、與三條 Baseline 的比較

快速使用：
  python evaluate.py --model models/ppo_best/best_model.zip --algo ppo
"""
