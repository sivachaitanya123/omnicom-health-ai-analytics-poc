"""Tests for the LLM Analyzer module."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

from llm_analyzer import LLMAnalyzer


@pytest.fixture
def analyzer():
    """LLM analyzer without API key (fallback mode)."""
    return LLMAnalyzer(api_key=None)


@pytest.fixture
def sample_results():
    return {
        "segmentation": {
            "n_clusters": 4,
            "cluster_sizes": {"Segment_0": 120, "Segment_1": 130, "Segment_2": 150, "Segment_3": 100},
            "cluster_centers": {
                "Segment_0": {"treatment_satisfaction": 7.5, "cost_sensitivity": 3.2},
                "Segment_1": {"treatment_satisfaction": 4.1, "cost_sensitivity": 8.0},
            },
        },
        "regression": {
            "r_squared": 0.45,
            "coefficients": {
                "treatment_satisfaction": {"coefficient": 0.32, "p_value": 0.001, "significant": True},
                "cost_sensitivity": {"coefficient": -0.18, "p_value": 0.01, "significant": True},
            },
            "top_predictor": "treatment_satisfaction",
        },
        "factor_analysis": {
            "n_factors": 3,
            "explained_variance": [0.35, 0.22, 0.15],
            "loadings_summary": {
                "Factor_1": {"treatment_satisfaction": 0.85, "adherence_score": 0.72},
            },
        },
    }


class TestLLMAnalyzerFallback:
    def test_extract_insights_returns_dict(self, analyzer, sample_results):
        insights = analyzer.extract_insights(sample_results)
        assert isinstance(insights, dict)

    def test_has_segmentation_narrative(self, analyzer, sample_results):
        insights = analyzer.extract_insights(sample_results)
        assert "segmentation_narrative" in insights
        assert len(insights["segmentation_narrative"]) > 20

    def test_has_regression_narrative(self, analyzer, sample_results):
        insights = analyzer.extract_insights(sample_results)
        assert "regression_narrative" in insights
        assert len(insights["regression_narrative"]) > 20

    def test_has_factor_narrative(self, analyzer, sample_results):
        insights = analyzer.extract_insights(sample_results)
        assert "factor_narrative" in insights


class TestSyntheticRespondents:
    def test_generates_correct_count(self, analyzer):
        profile = {"condition": "moderate", "age_range": "35-55"}
        respondents = analyzer.generate_synthetic_respondents(profile, n=5)
        assert len(respondents) == 5

    def test_respondent_has_required_fields(self, analyzer):
        profile = {"condition": "mild"}
        respondents = analyzer.generate_synthetic_respondents(profile, n=3)
        for r in respondents:
            assert "respondent_id" in r
            assert "treatment_satisfaction" in r
            assert "adherence_score" in r

    def test_values_in_range(self, analyzer):
        profile = {"condition": "severe"}
        respondents = analyzer.generate_synthetic_respondents(profile, n=10)
        for r in respondents:
            assert 1 <= r["treatment_satisfaction"] <= 10
            assert 0.3 <= r["adherence_score"] <= 1.0


class TestResearchSummarizer:
    def test_summarize_returns_string(self, analyzer):
        text = "Treatment satisfaction is the strongest predictor of therapy adoption."
        result = analyzer.summarize_research(text)
        assert isinstance(result, str)
        assert len(result) > 0
