"""
runner.py — 執行模型跑完整資料集
===================================

把 RL 模型（或 Baseline）跑過所有 Claim，
收集每個 episode 的行為與結果，回傳 list[EpisodeResult]。

可信度 → 標籤的映射：
  score >= 0.60  →  "true"
  score >= 0.40  →  "partially_true"
  score <  0.40  →  "false"

score 來源：從 episode 累積的 info['latest_tool_output']
提取 fact_check_score 的加權平均；
無工具輸出時，用 env 的 obs[1:4]（工具使用旗標）估算。
"""

from __future__ import annotations

import time
from typing import Any, Protocol

import numpy as np

from evaluate.dataset   import ClaimDataset, Claim, INT_TO_LABEL
from evaluate.metrics   import EpisodeResult


# ── 預測介面（讓 SB3 model 和 Baseline 可以互換）──────────

class Predictor(Protocol):
    def predict(self, obs: np.ndarray) -> int: ...
    def reset(self) -> None: ...


class SB3ModelPredictor:
    """包裝 stable-baselines3 模型，符合 Predictor 介面。"""
    def __init__(self, model, deterministic: bool = True):
        self._model = model
        self._det   = deterministic

    def reset(self) -> None:
        pass

    def predict(self, obs: np.ndarray) -> int:
        action, _ = self._model.predict(obs, deterministic=self._det)
        return int(action)


# ── 可信度估算 ────────────────────────────────────────────

def _score_from_info_history(info_history: list[dict], obs: np.ndarray) -> float:
    """
    從工具輸出歷史估算可信度分數（0~1）。
    優先採用 fact_check_score，其次用 obs 估算。
    """
    scores = []
    for info in info_history:
        output = info.get("latest_tool_output") or {}
        if isinstance(output, dict):
            # Google Fact Check API 回傳格式
            claims = output.get("claims", [])
            for c in claims:
                for r in c.get("claimReview", []):
                    rat = r.get("textualRating", "").lower()
                    if "true" in rat or "correct" in rat or "accurate" in rat:
                        scores.append(0.9)
                    elif "false" in rat or "incorrect" in rat or "fake" in rat:
                        scores.append(0.1)
                    else:
                        scores.append(0.5)
            # Mock / direct score
            if "score" in output:
                scores.append(float(output["score"]))

    if scores:
        return float(np.mean(scores))

    # Fallback：用工具覆蓋程度估算（工具用越多，分數越中性）
    tool_coverage = float(np.sum(obs[1:4]))  # 0~3
    return 0.5 + (tool_coverage - 1.5) * 0.05   # 微小偏移


def _score_to_label(score: float) -> str:
    if score >= 0.60:
        return "true"
    if score >= 0.40:
        return "partially_true"
    return "false"


# ── 主執行器 ──────────────────────────────────────────────

def run_evaluation(
    env_factory,           # callable → gym.Env（每個 claim 建新環境）
    predictor: Predictor,
    dataset: ClaimDataset,
    max_steps: int = 20,
    verbose: bool  = True,
) -> list[EpisodeResult]:
    """
    跑完整資料集，回傳 list[EpisodeResult]。

    Parameters
    ----------
    env_factory : callable
        無參數呼叫，回傳一個新的 gym.Env 實例。
        例如：lambda: FeatureEnvWrapper(FactCheckEnv())
    predictor : Predictor
        SB3ModelPredictor 或任何 Baseline。
    dataset : ClaimDataset
        標注資料集。
    max_steps : int
        每個 episode 最多幾步（安全上限）。
    verbose : bool
        是否印出每個 episode 的結果。
    """
    results: list[EpisodeResult] = []
    n = len(dataset)

    if verbose:
        print(f"\n▶ 開始評估：{predictor.__class__.__name__}（{n} 筆）\n")

    for i, claim in enumerate(dataset):
        predictor.reset()
        env = env_factory()

        # 注入 claim 文字到 env（不同 env 實作方式可能不同）
        obs, info = _reset_with_claim(env, claim)

        ep_actions:  list[int]   = []
        ep_rewards:  list[float] = []
        info_history: list[dict] = []
        terminated = truncated = False

        t0 = time.time()
        for _step in range(max_steps):
            action = predictor.predict(obs)
            ep_actions.append(action)

            obs, reward, terminated, truncated, info = env.step(action)
            ep_rewards.append(float(reward))
            info_history.append(dict(info))

            if terminated or truncated:
                break

        elapsed = time.time() - t0
        env.close()

        # 估算可信度分數與預測標籤
        score      = _score_from_info_history(info_history, obs)
        pred_label = _score_to_label(score)

        result = EpisodeResult(
            claim_id      = claim.id,
            claim         = claim.claim,
            true_label    = claim.label,
            pred_label    = pred_label,
            pred_score    = round(score, 4),
            actions       = ep_actions,
            rewards       = ep_rewards,
            total_reward  = round(sum(ep_rewards), 4),
            n_steps       = len(ep_actions),
            early_stopped = (len(ep_actions) > 0 and ep_actions[-1] == 3 and terminated),
            truncated     = truncated,
        )
        results.append(result)

        if verbose:
            status = "✓" if result.is_correct else "✗"
            action_str = "→".join(str(a) for a in ep_actions)
            print(
                f"  [{i+1:>2}/{n}] {status} {claim.id:<6} "
                f"true={claim.label:<14} pred={pred_label:<14} "
                f"score={score:.2f}  steps={result.n_steps}  "
                f"R={result.total_reward:+.1f}  [{action_str}]  "
                f"({elapsed:.1f}s)"
            )

    correct = sum(r.is_correct for r in results)
    if verbose:
        print(f"\n  准確率：{correct}/{n} = {correct/n:.2%}\n")

    return results


# ── 輔助：把 claim 注入 env ──────────────────────────────

def _reset_with_claim(env, claim: Claim):
    """
    嘗試把 claim 文字傳給 env.reset()。
    不同 env 實作方式不同，這裡做容錯處理。
    """
    # 方法 1：env 支援 options 參數（推薦做法）
    try:
        obs, info = env.reset(options={"claim": claim.claim, "has_image": claim.has_image})
        return obs, info
    except (TypeError, Exception):
        pass

    # 方法 2：直接設 attribute（部分 env 用這個）
    try:
        env.current_claim  = claim.claim
        env.current_has_image = claim.has_image
        obs, info = env.reset()
        return obs, info
    except Exception:
        pass

    # Fallback：忽略 claim 直接 reset
    obs, info = env.reset()
    return obs, info
