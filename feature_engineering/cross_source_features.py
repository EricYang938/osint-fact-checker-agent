"""
cross_source_features.py — 跨源比對特徵（5 維）
================================================

彙整整個 episode 收集到的多份文字，計算：

  [0] cross_similarity     不同來源文字的平均 Jaccard 相似度（0~1）
  [1] keyword_coverage     目標關鍵詞在各來源中的覆蓋率（0~1）
  [2] source_diversity     來源域名多樣性（0~1，越多元越高）
  [3] avg_content_length   平均內文長度（log 正規化到 0~1）
  [4] evidence_completeness 三種工具都用過的程度（0~1）

這組特徵讓 Agent 知道「還需要收集哪類證據」，
驅動它在恰當時機決定呼叫下一個工具或提早結束。
"""

from __future__ import annotations

import math
import re
from urllib.parse import urlparse
from typing import Any

import numpy as np


CROSS_DIM = 5


# ════════════════════════════════════════════════════════
#  輔助函式
# ════════════════════════════════════════════════════════

def _tokenize(text: str) -> set[str]:
    tokens = set(re.findall(r"[\u4e00-\u9fff]|[a-zA-Z]{2,}", text.lower()))
    stopwords = {"the", "and", "is", "in", "of", "a", "to", "for",
                 "的", "了", "是", "在", "和", "也", "有", "與"}
    return tokens - stopwords


def _jaccard(a: set, b: set) -> float:
    if not a and not b:
        return 1.0
    union = a | b
    return len(a & b) / len(union) if union else 0.0


def _domain(url: str) -> str:
    """從 URL 取 domain，失敗回傳空字串。"""
    try:
        return urlparse(url).netloc.lower()
    except Exception:
        return ""


# ════════════════════════════════════════════════════════
#  對外介面
# ════════════════════════════════════════════════════════

def extract_cross_source(
    tool_output_history: list[dict],
    used_actions: set[int],
    original_query: str = "",
) -> np.ndarray:
    """
    回傳 (CROSS_DIM,) float32 向量。

    Parameters
    ----------
    tool_output_history : list[dict]
        本 episode 累積的所有工具回傳 dict
    used_actions : set[int]
        本 episode 已使用過的 action 集合
    original_query : str
        使用者輸入的查核目標（用於關鍵詞覆蓋計算）
    """
    feat = np.zeros(CROSS_DIM, dtype=np.float32)

    # ── 收集所有文字段落 ──────────────────────────────────
    texts: list[str] = []
    urls:  list[str] = []

    for output in tool_output_history:
        if not isinstance(output, dict):
            continue
        content = output.get("content") or output.get("text") or ""
        if isinstance(content, str) and content.strip():
            texts.append(content)
        url = output.get("url", "")
        if url:
            urls.append(url)

    # ── [0] cross_similarity ─────────────────────────────
    if len(texts) >= 2:
        token_sets = [_tokenize(t) for t in texts]
        pairs = [
            _jaccard(token_sets[i], token_sets[j])
            for i in range(len(token_sets))
            for j in range(i + 1, len(token_sets))
        ]
        feat[0] = float(np.mean(pairs)) if pairs else 0.0
    else:
        feat[0] = 0.0

    # ── [1] keyword_coverage ─────────────────────────────
    if original_query and texts:
        query_tokens = _tokenize(original_query)
        if query_tokens:
            covered = sum(
                1 for qt in query_tokens
                if any(qt in _tokenize(t) for t in texts)
            )
            feat[1] = covered / len(query_tokens)
        else:
            feat[1] = 0.0
    else:
        feat[1] = 0.0

    # ── [2] source_diversity ─────────────────────────────
    if urls:
        domains = {_domain(u) for u in urls if _domain(u)}
        # 5 個以上不同域名視為最高多樣性
        feat[2] = min(1.0, len(domains) / 5)
    else:
        feat[2] = 0.0

    # ── [3] avg_content_length（log 正規化）──────────────
    if texts:
        avg_len = np.mean([len(t) for t in texts])
        # log(1) = 0, log(2001) ≈ 7.6 → 除以 8 讓 2000 字對應 0.95
        feat[3] = min(1.0, math.log1p(avg_len) / 8.0)
    else:
        feat[3] = 0.0

    # ── [4] evidence_completeness ────────────────────────
    # action 0,1,2 各代表一種工具；都用過才算完整
    required = {0, 1, 2}
    feat[4] = len(used_actions & required) / len(required)

    return feat.astype(np.float32)
