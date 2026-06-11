"""
baselines.py — Baseline 策略
==============================

三條 Baseline，用來對比訓練後的 RL 模型：

  RandomBaseline        每步隨機選 action（包含 action 3）
  AlwaysStopBaseline    第一步就按 action 3（最省成本的上界）
  SequentialBaseline    固定順序：0 → 1 → 2 → 3（人工規則）

每個 Baseline 都實作 predict(obs) → action，
可以接入 runner.py 的同一個迴圈。
"""

from __future__ import annotations

import random
from abc import ABC, abstractmethod

import numpy as np


class BaselinePolicy(ABC):
    name: str

    @abstractmethod
    def reset(self) -> None:
        """每個 episode 開始時呼叫，重置內部狀態。"""

    @abstractmethod
    def predict(self, obs: np.ndarray) -> int:
        """根據觀察回傳 action（0~3）。"""


# ── 1. 隨機 ──────────────────────────────────────────────

class RandomBaseline(BaselinePolicy):
    """每步從 {0,1,2,3} 均勻隨機選一個 action。"""
    name = "random"

    def reset(self) -> None:
        pass

    def predict(self, obs: np.ndarray) -> int:
        return random.randint(0, 3)


# ── 2. 立即結束 ───────────────────────────────────────────

class AlwaysStopBaseline(BaselinePolicy):
    """
    第一步就選 action 3（提早結束）。
    代表「完全不調用工具」的極端省成本策略。
    理論上 reward = +5.0（如果 env 允許沒查就結束）。
    """
    name = "always_stop"

    def reset(self) -> None:
        pass

    def predict(self, obs: np.ndarray) -> int:
        return 3


# ── 3. 固定順序規則 ───────────────────────────────────────

class SequentialBaseline(BaselinePolicy):
    """
    固定順序：文字查核 → 爬蟲 → 圖片反查 → 結束。
    模擬人工查核的標準流程（不考慮成本最佳化）。
    """
    name = "sequential"
    _SEQUENCE = [0, 1, 2, 3]

    def __init__(self):
        self._step = 0

    def reset(self) -> None:
        self._step = 0

    def predict(self, obs: np.ndarray) -> int:
        action = self._SEQUENCE[min(self._step, len(self._SEQUENCE) - 1)]
        self._step += 1
        return action


# ── 4. 觀察驅動規則（進階 Baseline）──────────────────────

class ObsRuleBaseline(BaselinePolicy):
    """
    根據 obs 的已使用工具旗標決定下一步：
      - obs[1]=0 → 先做文字查核（action 0）
      - obs[2]=0 → 做爬蟲（action 1）
      - obs[3]=0 → 做圖片反查（action 2）
      - 都做過了 → 提早結束（action 3）

    使用原始 5 維 obs（不需要 FeatureEnvWrapper）。
    若使用 FeatureEnvWrapper，obs[1:4] 仍對應同樣位置。
    """
    name = "obs_rule"

    def reset(self) -> None:
        pass

    def predict(self, obs: np.ndarray) -> int:
        text_done  = obs[1] > 0.5
        crawl_done = obs[2] > 0.5
        image_done = obs[3] > 0.5

        if not text_done:
            return 0
        if not crawl_done:
            return 1
        if not image_done:
            return 2
        return 3


# ── Registry ──────────────────────────────────────────────

ALL_BASELINES: list[BaselinePolicy] = [
    RandomBaseline(),
    AlwaysStopBaseline(),
    SequentialBaseline(),
    ObsRuleBaseline(),
]
