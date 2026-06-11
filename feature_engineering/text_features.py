"""
text_features.py — 語義特徵提取
=================================

優先使用 sentence-transformers 產生多語言語義 Embedding，
套件不存在時自動降級到 TF-IDF 稀疏向量，確保在任何環境都能跑。

輸出：固定 16 維的 float32 向量（[-1, 1] 正規化）。
"""

from __future__ import annotations

import hashlib
import re
from functools import lru_cache
from typing import Optional

import numpy as np


# ── 維度常數 ──────────────────────────────────────────────
EMBED_DIM = 16          # 對外輸出維度（壓縮後）
_SBERT_DIM = 384        # paraphrase-multilingual-MiniLM-L12-v2 原始維度
_TFIDF_VOCAB = 200      # TF-IDF fallback 詞彙表大小


# ════════════════════════════════════════════════════════
#  Sentence-Transformers（主力）
# ════════════════════════════════════════════════════════

_sbert_model = None
_sbert_pca   = None      # 用來把 384 → EMBED_DIM
_pca_fitted  = False

def _get_sbert():
    """惰性載入 SBERT，只在第一次呼叫時初始化。"""
    global _sbert_model
    if _sbert_model is None:
        try:
            from sentence_transformers import SentenceTransformer
            # 支援中文的小模型（約 270 MB）
            _sbert_model = SentenceTransformer(
                "paraphrase-multilingual-MiniLM-L12-v2"
            )
        except ImportError:
            _sbert_model = "UNAVAILABLE"
    return _sbert_model if _sbert_model != "UNAVAILABLE" else None


def _sbert_embed(text: str) -> Optional[np.ndarray]:
    """回傳 (384,) 向量，或 None（套件不可用）。"""
    model = _get_sbert()
    if model is None:
        return None
    try:
        vec = model.encode(text, normalize_embeddings=True, show_progress_bar=False)
        return vec.astype(np.float32)           # shape: (384,)
    except Exception:
        return None


def _pca_reduce(vec: np.ndarray, history: list[np.ndarray]) -> np.ndarray:
    """
    用線上 PCA（sklearn）把 384 維壓到 EMBED_DIM 維。
    history 不足時用 truncation + zero-padding 替代。
    """
    global _sbert_pca, _pca_fitted

    if len(history) < EMBED_DIM + 2:
        # 資料不夠做 PCA，直接截取前幾維
        reduced = vec[:EMBED_DIM].copy()
        return reduced

    if not _pca_fitted:
        try:
            from sklearn.decomposition import PCA
            _sbert_pca = PCA(n_components=EMBED_DIM, random_state=42)
            mat = np.stack(history[-200:])       # 最多用最近 200 筆
            _sbert_pca.fit(mat)
            _pca_fitted = True
        except ImportError:
            # sklearn 不可用，截取
            return vec[:EMBED_DIM].copy()

    return _sbert_pca.transform(vec[None])[0].astype(np.float32)


# ════════════════════════════════════════════════════════
#  TF-IDF fallback
# ════════════════════════════════════════════════════════

_tfidf_vocab: dict[str, int] = {}   # token → index
_tfidf_idf:   dict[str, float] = {} # token → IDF 值
_tfidf_doc_count = 0


def _tokenize(text: str) -> list[str]:
    """簡單斷詞：中文字符 + 英文單字，過濾停用詞。"""
    STOPWORDS = {"的", "了", "是", "在", "和", "也", "有", "不", "與", "等",
                 "a", "the", "is", "in", "of", "to", "and", "for", "with"}
    tokens = re.findall(r"[\u4e00-\u9fff]|[a-zA-Z]+", text.lower())
    return [t for t in tokens if t not in STOPWORDS and len(t) > 1]


def _update_tfidf(tokens: list[str]) -> None:
    """增量更新 IDF 統計。"""
    global _tfidf_doc_count
    _tfidf_doc_count += 1
    seen = set(tokens)
    for tok in seen:
        if tok not in _tfidf_vocab and len(_tfidf_vocab) < _TFIDF_VOCAB:
            _tfidf_vocab[tok] = len(_tfidf_vocab)
        _tfidf_idf[tok] = _tfidf_idf.get(tok, 0) + 1


def _tfidf_embed(text: str) -> np.ndarray:
    """回傳 (_TFIDF_VOCAB,) TF-IDF 向量，再 PCA 壓到 EMBED_DIM。"""
    tokens = _tokenize(text)
    _update_tfidf(tokens)

    vec = np.zeros(_TFIDF_VOCAB, dtype=np.float32)
    if not tokens:
        return vec[:EMBED_DIM]

    tf: dict[str, float] = {}
    for t in tokens:
        tf[t] = tf.get(t, 0) + 1
    for t, cnt in tf.items():
        idx = _tfidf_vocab.get(t)
        if idx is not None:
            idf = np.log((_tfidf_doc_count + 1) / (_tfidf_idf.get(t, 0) + 1)) + 1
            vec[idx] = (cnt / len(tokens)) * idf

    # L2 正規化
    norm = np.linalg.norm(vec)
    if norm > 0:
        vec /= norm

    return vec[:EMBED_DIM]


# ════════════════════════════════════════════════════════
#  對外介面
# ════════════════════════════════════════════════════════

_sbert_history: list[np.ndarray] = []   # 供 PCA fit 使用


def embed_text(text: str) -> np.ndarray:
    """
    把任意文字轉成固定 EMBED_DIM 維向量。

    回傳：np.ndarray shape (EMBED_DIM,) dtype float32，值域 [-1, 1]
    """
    if not text or not text.strip():
        return np.zeros(EMBED_DIM, dtype=np.float32)

    # 1. 嘗試 SBERT
    raw = _sbert_embed(text)
    if raw is not None:
        _sbert_history.append(raw)
        reduced = _pca_reduce(raw, _sbert_history)
        # 確保值域
        mx = np.abs(reduced).max()
        return (reduced / mx if mx > 0 else reduced).astype(np.float32)

    # 2. TF-IDF fallback
    return _tfidf_embed(text)


def is_sbert_available() -> bool:
    return _get_sbert() is not None
