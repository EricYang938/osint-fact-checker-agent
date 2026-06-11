"""
env_wrapper.py — FeatureEnvWrapper
====================================

Gymnasium ObservationWrapper，把 obs 從 (5,) 擴充到 (32,)。

在 train.py 只需一行改動：
  # 原來
  env = FactCheckEnv()
  # 改成
  from feature_engineering import FeatureEnvWrapper
  env = FeatureEnvWrapper(FactCheckEnv())

Wrapper 內部維護每個 episode 的工具輸出歷史，
在每次 step() 後自動呼叫 extractor.build_augmented_obs()。
"""

from __future__ import annotations

from typing import Any

import numpy as np
import gymnasium as gym
from gymnasium import spaces

from feature_engineering.extractor import (
    EpisodeState,
    build_augmented_obs,
    AUG_OBS_DIM,
)


class FeatureEnvWrapper(gym.ObservationWrapper):
    """
    擴充 FactCheckEnv 的 observation space，加入特徵工程輸出。

    新的 obs：
      Box(shape=(32,), dtype=float32, low=-1.0, high=1.0)
    """

    def __init__(self, env: gym.Env, original_query: str = ""):
        super().__init__(env)

        # 覆寫 observation_space
        self.observation_space = spaces.Box(
            low=-1.0,
            high=1.0,
            shape=(AUG_OBS_DIM,),
            dtype=np.float32,
        )

        self._episode_state  = EpisodeState(original_query=original_query)
        self._last_action: int = 0
        self._last_info: dict  = {}

    # ── Gymnasium interface ───────────────────────────────

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self._episode_state.reset(
            query=info.get("query", self._episode_state.original_query)
        )
        self._last_action = 0
        self._last_info   = info
        return self.observation(obs), info

    def step(self, action: int):
        obs, reward, terminated, truncated, info = self.env.step(action)
        self._last_action = action

        # 記錄這步的工具輸出
        tool_output = info.get("latest_tool_output")
        self._episode_state.record(action, tool_output)
        self._last_info = info

        aug_obs = self.observation(obs)
        return aug_obs, reward, terminated, truncated, info

    def observation(self, base_obs: np.ndarray) -> np.ndarray:
        """覆寫 ObservationWrapper 的 observation()，組合擴充 obs。"""
        return build_augmented_obs(
            base_obs=base_obs,
            info=self._last_info,
            last_action=self._last_action,
            episode_state=self._episode_state,
        )

    # ── 方便 debug 的屬性 ─────────────────────────────────

    @property
    def episode_state(self) -> EpisodeState:
        return self._episode_state

    def feature_breakdown(self, aug_obs: np.ndarray) -> dict:
        """
        把 32 維 obs 分解回三個子區段，方便 debug。

        用法：
          obs, _, _, _, _ = env.step(action)
          print(env.feature_breakdown(obs))
        """
        return {
            "base      (0:5)":  aug_obs[0:5].tolist(),
            "embed    (5:21)":  aug_obs[5:21].tolist(),
            "cred    (21:27)":  aug_obs[21:27].tolist(),
            "cross   (27:32)":  aug_obs[27:32].tolist(),
        }
