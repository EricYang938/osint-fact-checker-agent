"""
extractor.py — 特徵提取統一入口
================================

把 env.step() 的回傳值組合成擴充後的 observation，供 Wrapper 呼叫。

輸入：
  base_obs              (5,)  原始 env obs
  info                  dict  env.step() 的 info
  last_action           int   剛剛執行的 action
  episode_state         dict  Wrapper 維護的 episode 狀態

輸出：
  augmented_obs         (32,) 擴充 obs = base(5) + embed(16) + cred(6) + cross(5)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from feature_engineering.text_features      import embed_text, EMBED_DIM
from feature_engineering.credibility_features import extract_credibility, CRED_DIM
from feature_engineering.cross_source_features import extract_cross_source, CROSS_DIM


# 擴充後的總維度
AUG_OBS_DIM = 5 + EMBED_DIM + CRED_DIM + CROSS_DIM   # = 32


# ════════════════════════════════════════════════════════
#  Episode 狀態（Wrapper 負責維護）
# ════════════════════════════════════════════════════════

@dataclass
class EpisodeState:
    """累積整個 episode 的工具呼叫歷史。"""
    tool_output_history: list[dict]  = field(default_factory=list)
    used_actions:        set[int]    = field(default_factory=set)
    original_query:      str         = ""

    def reset(self, query: str = "") -> None:
        self.tool_output_history.clear()
        self.used_actions.clear()
        self.original_query = query

    def record(self, action: int, tool_output: Any) -> None:
        self.used_actions.add(action)
        if isinstance(tool_output, dict):
            self.tool_output_history.append(tool_output)
        elif tool_output is not None:
            self.tool_output_history.append({"content": str(tool_output)})


# ════════════════════════════════════════════════════════
#  主提取函式
# ════════════════════════════════════════════════════════

def build_augmented_obs(
    base_obs: np.ndarray,
    info: dict,
    last_action: int,
    episode_state: EpisodeState,
) -> np.ndarray:
    """
    組合三層特徵，回傳 (AUG_OBS_DIM,) float32 向量。

    各層來源：
      base      (5,)   直接來自 env
      embed     (16,)  最新工具輸出的語義 embedding
      cred      (6,)   可信度訊號
      cross     (5,)   跨源比對統計
    """
    latest_output = info.get("latest_tool_output") or {}

    # ── 語義 Embedding ────────────────────────────────────
    text = _extract_text(latest_output)
    embed_feat = embed_text(text)                       # (16,)

    # ── 可信度 ────────────────────────────────────────────
    cred_feat = extract_credibility(
        latest_tool_output=latest_output,
        last_action=last_action,
        tool_output_history=episode_state.tool_output_history,
    )                                                   # (6,)

    # ── 跨源比對 ─────────────────────────────────────────
    cross_feat = extract_cross_source(
        tool_output_history=episode_state.tool_output_history,
        used_actions=episode_state.used_actions,
        original_query=episode_state.original_query,
    )                                                   # (5,)

    # ── 拼接 ─────────────────────────────────────────────
    aug = np.concatenate(
        [base_obs.astype(np.float32), embed_feat, cred_feat, cross_feat]
    )
    assert aug.shape == (AUG_OBS_DIM,), f"obs shape mismatch: {aug.shape}"

    # 全部 clip 到 [-1, 1]，避免異常值破壞訓練
    return np.clip(aug, -1.0, 1.0).astype(np.float32)


def _extract_text(output: Any) -> str:
    """從工具輸出中擷取最有意義的文字。"""
    if isinstance(output, str):
        return output
    if not isinstance(output, dict):
        return ""

    # 爬蟲：content 欄位
    content = output.get("content") or ""
    if content:
        return str(content)[:1000]   # 截到 1000 字，避免 SBERT 太慢

    # 文字查核：claims 摘要
    claims = output.get("claims", [])
    if claims:
        parts = []
        for c in claims[:3]:
            parts.append(c.get("text", ""))
            for r in c.get("claimReview", [])[:1]:
                parts.append(r.get("textualRating", ""))
        return " ".join(p for p in parts if p)

    # 其他：把整個 dict 的值拼起來
    return " ".join(str(v) for v in output.values() if v)[:500]
