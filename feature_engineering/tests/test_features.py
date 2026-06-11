"""
test_features.py — 特徵工程單元測試
=====================================

不需要真實 env，全部用 mock 測試。
執行方式：
  pytest feature_engineering/tests/test_features.py -v
"""

import numpy as np
import pytest

from feature_engineering.text_features import embed_text, EMBED_DIM
from feature_engineering.credibility_features import (
    extract_credibility, CRED_DIM,
    _rating_to_score, _detect_contradiction,
)
from feature_engineering.cross_source_features import extract_cross_source, CROSS_DIM
from feature_engineering.extractor import (
    EpisodeState, build_augmented_obs, AUG_OBS_DIM
)


# ════════════════════════════════════════════════════════
#  text_features
# ════════════════════════════════════════════════════════

class TestTextFeatures:
    def test_output_shape(self):
        v = embed_text("台灣今日發生強震，造成嚴重災情")
        assert v.shape == (EMBED_DIM,), f"Expected ({EMBED_DIM},), got {v.shape}"

    def test_output_dtype(self):
        v = embed_text("test")
        assert v.dtype == np.float32

    def test_empty_string(self):
        v = embed_text("")
        assert v.shape == (EMBED_DIM,)
        assert np.allclose(v, 0.0)

    def test_value_range(self):
        v = embed_text("政府宣布新政策，反對黨強烈批評")
        assert np.all(v >= -1.0) and np.all(v <= 1.0), f"Out of range: {v}"

    def test_different_texts_differ(self):
        v1 = embed_text("台灣發生地震")
        v2 = embed_text("股市大漲創新高")
        # 兩個不同主題的文字不應該完全相同
        assert not np.allclose(v1, v2), "Different texts produced identical embeddings"


# ════════════════════════════════════════════════════════
#  credibility_features
# ════════════════════════════════════════════════════════

class TestCredibilityFeatures:
    def test_output_shape(self):
        feat = extract_credibility({}, last_action=0, tool_output_history=[])
        assert feat.shape == (CRED_DIM,)

    def test_dtype(self):
        feat = extract_credibility({}, last_action=1, tool_output_history=[])
        assert feat.dtype == np.float32

    def test_fact_check_api_true(self):
        data = {"claims": [{"claimReview": [{"textualRating": "True"}]}]}
        feat = extract_credibility(data, last_action=0, tool_output_history=[])
        assert feat[0] > 0.7, f"Expected high score, got {feat[0]}"

    def test_fact_check_api_false(self):
        data = {"claims": [{"claimReview": [{"textualRating": "False"}]}]}
        feat = extract_credibility(data, last_action=0, tool_output_history=[])
        assert feat[0] < 0.3, f"Expected low score, got {feat[0]}"

    def test_crawler_richness(self):
        data = {"content": "這是一篇長文章。" * 100}   # 足夠長
        feat = extract_credibility(data, last_action=1, tool_output_history=[])
        assert feat[4] > 0.5, f"Expected high richness, got {feat[4]}"

    def test_crawler_empty(self):
        data = {"content": ""}
        feat = extract_credibility(data, last_action=1, tool_output_history=[])
        assert feat[4] == 0.0

    def test_image_authentic(self):
        data = {"is_authentic": True}
        feat = extract_credibility(data, last_action=2, tool_output_history=[])
        assert feat[3] == 1.0

    def test_image_not_authentic(self):
        data = {"is_authentic": False}
        feat = extract_credibility(data, last_action=2, tool_output_history=[])
        assert feat[3] == 0.0

    def test_rating_to_score(self):
        assert _rating_to_score("true") == 1.0
        assert _rating_to_score("false") == 0.0
        assert _rating_to_score("partially true") == 0.6

    def test_contradiction_detection(self):
        history = [
            {"content": "This is confirmed true and verified"},
            {"content": "This report is false and incorrect"},
        ]
        score = _detect_contradiction(history)
        assert score > 0.0, f"Expected contradiction detected, got {score}"

    def test_no_contradiction(self):
        history = [
            {"content": "The earthquake was confirmed true"},
            {"content": "The earthquake is verified and accurate"},
        ]
        score = _detect_contradiction(history)
        assert score == 0.0

    def test_single_source_no_contradiction(self):
        score = _detect_contradiction([{"content": "only one source"}])
        assert score == 0.0


# ════════════════════════════════════════════════════════
#  cross_source_features
# ════════════════════════════════════════════════════════

class TestCrossSourceFeatures:
    def test_output_shape(self):
        feat = extract_cross_source([], set(), "")
        assert feat.shape == (CROSS_DIM,)

    def test_dtype(self):
        feat = extract_cross_source([], set(), "")
        assert feat.dtype == np.float32

    def test_empty_history(self):
        feat = extract_cross_source([], set(), "台灣地震")
        assert np.all(feat == 0.0)

    def test_evidence_completeness_none(self):
        feat = extract_cross_source([], used_actions=set(), original_query="")
        assert feat[4] == 0.0

    def test_evidence_completeness_partial(self):
        feat = extract_cross_source([], used_actions={0, 1}, original_query="")
        assert abs(feat[4] - 2/3) < 0.01

    def test_evidence_completeness_full(self):
        feat = extract_cross_source([], used_actions={0, 1, 2}, original_query="")
        assert feat[4] == 1.0

    def test_keyword_coverage(self):
        history = [
            {"content": "台灣地震造成嚴重災情，政府啟動緊急應變"},
            {"content": "地震規模七點零，台灣多縣市有感"},
        ]
        feat = extract_cross_source(history, {1}, original_query="台灣地震")
        assert feat[1] > 0.5, f"Expected keyword coverage > 0.5, got {feat[1]}"

    def test_source_diversity(self):
        history = [
            {"content": "...", "url": "https://tvbs.com.tw/news/1"},
            {"content": "...", "url": "https://udn.com/news/2"},
            {"content": "...", "url": "https://cna.com.tw/news/3"},
        ]
        feat = extract_cross_source(history, {1}, "")
        assert feat[2] > 0.4, f"Expected diversity > 0.4, got {feat[2]}"

    def test_content_length(self):
        long_text = "這是測試文章。" * 100
        history = [{"content": long_text}]
        feat = extract_cross_source(history, {1}, "")
        assert feat[3] > 0.5


# ════════════════════════════════════════════════════════
#  extractor（整合）
# ════════════════════════════════════════════════════════

class TestExtractor:
    def _make_state(self):
        s = EpisodeState(original_query="台灣強震造成傷亡")
        return s

    def test_output_shape(self):
        state = self._make_state()
        base = np.array([0.1, 1.0, 0.0, 0.0, 0.2], dtype=np.float32)
        info = {"latest_tool_output": {"content": "測試內文"}}
        state.record(1, info["latest_tool_output"])

        aug = build_augmented_obs(base, info, last_action=1, episode_state=state)
        assert aug.shape == (AUG_OBS_DIM,), f"Expected ({AUG_OBS_DIM},), got {aug.shape}"

    def test_output_dtype(self):
        state = self._make_state()
        base = np.zeros(5, dtype=np.float32)
        aug = build_augmented_obs(base, {}, last_action=0, episode_state=state)
        assert aug.dtype == np.float32

    def test_value_range(self):
        state = self._make_state()
        base = np.array([0.5, 1.0, 1.0, 0.0, 0.8], dtype=np.float32)
        info = {"latest_tool_output": {
            "claims": [{"claimReview": [{"textualRating": "False"}]}]
        }}
        state.record(0, info["latest_tool_output"])
        aug = build_augmented_obs(base, info, last_action=0, episode_state=state)
        assert np.all(aug >= -1.0) and np.all(aug <= 1.0), f"Out of range: {aug}"

    def test_base_obs_preserved(self):
        """前 5 維應與 base_obs 一致（clip 後）。"""
        state = self._make_state()
        base = np.array([0.1, 0.0, 1.0, 0.5, 0.3], dtype=np.float32)
        aug = build_augmented_obs(base, {}, last_action=3, episode_state=state)
        np.testing.assert_allclose(aug[:5], base, atol=1e-6)

    def test_episode_state_accumulation(self):
        """多步後 cross_source 的 evidence_completeness 應該累積。"""
        state = self._make_state()
        base = np.zeros(5, dtype=np.float32)

        for action, output in [
            (0, {"claims": [{"claimReview": [{"textualRating": "True"}]}]}),
            (1, {"content": "爬取到的新聞內文" * 20}),
        ]:
            state.record(action, output)

        aug = build_augmented_obs(
            base,
            {"latest_tool_output": {"content": "test"}},
            last_action=1,
            episode_state=state,
        )
        # evidence_completeness 在 cross 的第 5 個維度，即 aug[31]
        assert aug[31] > 0.5, f"Expected completeness > 0.5, got {aug[31]}"
