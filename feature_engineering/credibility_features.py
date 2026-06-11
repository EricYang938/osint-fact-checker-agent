"""
credibility_features.py — 可信度訊號特徵（6 維）
==================================================

解析三種工具的輸出，萃取出讓 Agent 判斷「查核進度」的訊號：

  [0] fact_check_score    文字查核 API 回傳的可信度分數（0~1）
  [1] source_count_norm   找到幾個獨立來源（0~1，上限 5 個）
  [2] has_contradiction   不同來源之間有矛盾（0/1）
  [3] image_authentic     圖片是真實的（0/1），-1 表示未查核
  [4] text_richness       爬取的內文資訊豐富程度（0~1）
  [5] claim_match_score   查核結果與原始聲稱的符合程度（0~1）

值域全部在 [0, 1] 或 {0, 1}，方便 RL 直接消化。
"""

from __future__ import annotations

import re
from typing import Any

import numpy as np


CRED_DIM = 6    # 對外輸出維度


# ════════════════════════════════════════════════════════
#  工具輸出解析器
# ════════════════════════════════════════════════════════

def _parse_fact_check_api(data: dict) -> dict:
    """
    解析 Google Fact Check Tools API 的回傳格式。
    預期結構：
      {
        "claims": [
          {
            "text": "...",
            "claimReview": [{"textualRating": "False", "url": "..."}]
          }
        ]
      }
    也容忍 Mock 模式回傳的任意 dict。
    """
    result = {
        "fact_check_score": 0.5,    # 預設中性
        "source_count": 0,
        "claim_match_score": 0.5,
    }

    if not isinstance(data, dict):
        return result

    # Mock 模式可能直接回傳 {"score": 0.3, "rating": "..."}
    if "score" in data:
        raw = float(data.get("score", 0.5))
        result["fact_check_score"] = np.clip(raw, 0.0, 1.0)

    # 真實 API 格式
    claims = data.get("claims", [])
    if claims:
        ratings = []
        for claim in claims:
            for review in claim.get("claimReview", []):
                rating = review.get("textualRating", "").lower()
                score = _rating_to_score(rating)
                ratings.append(score)
        if ratings:
            result["fact_check_score"] = float(np.mean(ratings))
            result["source_count"] = len(ratings)
            result["claim_match_score"] = min(1.0, len(ratings) / 3)   # 3 個以上視為充分

    return result


RATING_MAP = {
    # 真
    "true": 1.0, "correct": 1.0, "accurate": 1.0, "verified": 1.0,
    "正確": 1.0, "屬實": 1.0, "真": 1.0,
    # 部分真
    "mostly true": 0.75, "partially true": 0.6, "mixture": 0.5,
    "部分屬實": 0.6, "有部分正確": 0.6,
    # 假
    "false": 0.0, "incorrect": 0.0, "fake": 0.0, "misleading": 0.1,
    "錯誤": 0.0, "不實": 0.0, "假": 0.0, "誤導": 0.1,
}


def _rating_to_score(rating: str) -> float:
    for key, score in RATING_MAP.items():
        if key in rating:
            return score
    return 0.5   # 未知評級 → 中性


def _parse_crawler(data: dict) -> dict:
    """解析 NewsCrawler 的回傳格式。"""
    result = {"text_richness": 0.0, "source_count": 0}

    content = data.get("content", "") or ""
    if not isinstance(content, str):
        content = str(content)

    # 內文長度（500 字以上視為豐富）
    result["text_richness"] = min(1.0, len(content) / 500)

    if content:
        result["source_count"] = 1

    return result


def _parse_image_search(data: dict) -> dict:
    """
    解析 SerpApi Google Lens 的回傳格式。
    回傳 image_authentic：
      1.0  圖片只出現在近期且語境一致（真實）
      0.0  圖片為舊圖新用 / 可疑
      0.5  無法判斷
    """
    result = {"image_authentic": 0.5, "source_count": 0}

    if not isinstance(data, dict):
        return result

    # Mock 模式
    if "is_authentic" in data:
        result["image_authentic"] = 1.0 if data["is_authentic"] else 0.0
        return result

    # 真實 SerpApi 格式：visual_matches / image_results
    matches = data.get("visual_matches", data.get("image_results", []))
    if not matches:
        return result

    result["source_count"] = len(matches)

    # 啟發式：如果第一個 match 的 title 含有「舊」、「earlier」等字眼，視為可疑
    first_title = str(matches[0].get("title", "")).lower()
    suspicious_keywords = ["earlier", "old", "archive", "2020", "2021", "2022",
                           "舊", "舊圖", "之前", "早期", "archive"]
    is_suspicious = any(k in first_title for k in suspicious_keywords)
    result["image_authentic"] = 0.1 if is_suspicious else 0.9

    return result


# ════════════════════════════════════════════════════════
#  矛盾偵測（跨工具）
# ════════════════════════════════════════════════════════

def _detect_contradiction(history: list[dict]) -> float:
    """
    比較多次工具呼叫的文字輸出，看是否有互相矛盾的關鍵詞。
    回傳 0.0（無矛盾）~ 1.0（強矛盾）。
    """
    texts = []
    for item in history:
        text = item.get("content", "") or item.get("text", "") or ""
        if text:
            texts.append(text.lower())

    if len(texts) < 2:
        return 0.0

    # 對立關鍵詞對
    CONTRADICTION_PAIRS = [
        ({"true", "真", "屬實", "正確"}, {"false", "假", "不實", "錯誤"}),
        ({"confirmed", "verified"}, {"denied", "rejected", "unverified"}),
        ({"increase", "上升", "增加"}, {"decrease", "下降", "減少"}),
    ]

    contradiction_score = 0.0
    for pos_set, neg_set in CONTRADICTION_PAIRS:
        has_pos = any(any(k in t for k in pos_set) for t in texts)
        has_neg = any(any(k in t for k in neg_set) for t in texts)
        if has_pos and has_neg:
            contradiction_score += 1.0

    return min(1.0, contradiction_score / len(CONTRADICTION_PAIRS))


# ════════════════════════════════════════════════════════
#  對外介面
# ════════════════════════════════════════════════════════

def extract_credibility(
    latest_tool_output: Any,
    last_action: int,
    tool_output_history: list[dict],
) -> np.ndarray:
    """
    萃取可信度訊號，回傳 (CRED_DIM,) float32 向量。

    Parameters
    ----------
    latest_tool_output : Any
        env.step() 回傳的 info['latest_tool_output']
    last_action : int
        最後執行的 action（0=文字查核, 1=爬蟲, 2=圖片反查, 3=結束）
    tool_output_history : list[dict]
        本 episode 累積的所有工具輸出（用於矛盾偵測）
    """
    feat = np.zeros(CRED_DIM, dtype=np.float32)

    if not isinstance(latest_tool_output, dict):
        # 純文字輸出，轉成 dict 包裝
        latest_tool_output = {"content": str(latest_tool_output)}

    # ── 依 action 解析對應工具 ──
    if last_action == 0:        # 文字查核 API
        parsed = _parse_fact_check_api(latest_tool_output)
        feat[0] = parsed["fact_check_score"]
        feat[1] = min(1.0, parsed["source_count"] / 5)
        feat[5] = parsed["claim_match_score"]

    elif last_action == 1:      # 爬蟲
        parsed = _parse_crawler(latest_tool_output)
        feat[4] = parsed["text_richness"]
        feat[1] = min(1.0, feat[1] + parsed["source_count"] / 5)

    elif last_action == 2:      # 圖片反查
        parsed = _parse_image_search(latest_tool_output)
        feat[3] = parsed["image_authentic"]
        feat[1] = min(1.0, feat[1] + min(1.0, parsed["source_count"] / 5))

    # ── 矛盾偵測（跨工具，每步都算）──
    feat[2] = _detect_contradiction(tool_output_history)

    return feat
