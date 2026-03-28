"""Tests for the Statistical Analysis Engine."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

# Add parent to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from statistical_engine import StatisticalEngine
from pipeline import generate_demo_survey_data


@pytest.fixture
def engine():
    return StatisticalEngine()


@pytest.fixture
def demo_data():
    return generate_demo_survey_data(n_respondents=200, seed=42)


@pytest.fixture
def numeric_features():
    return [
        "treatment_satisfaction", "side_effect_concern", "cost_sensitivity",
        "brand_awareness", "willingness_to_switch", "physician_trust",
        "digital_engagement", "adherence_score",
    ]


class TestPreprocessing:
    def test_returns_dataframe(self, engine, demo_data):
        result = engine.preprocess(demo_data)
        assert isinstance(result, pd.DataFrame)

    def test_encodes_gender(self, engine, demo_data):
        result = engine.preprocess(demo_data)
        assert "gender_code" in result.columns

    def test_encodes_severity(self, engine, demo_data):
        result = engine.preprocess(demo_data)
        assert "severity_code" in result.columns
        assert set(result["severity_code"].dropna().unique()).issubset({1, 2, 3})

    def test_creates_region_dummies(self, engine, demo_data):
        result = engine.preprocess(demo_data)
        region_cols = [c for c in result.columns if c.startswith("region_")]
        assert len(region_cols) >= 1

    def test_no_missing_numeric(self, engine, demo_data):
        # Inject some NaN
        demo_data.loc[0, "treatment_satisfaction"] = np.nan
        result = engine.preprocess(demo_data)
        numeric = result.select_dtypes(include=[np.number])
        assert numeric.isna().sum().sum() == 0


class TestSegmentation:
    def test_returns_correct_keys(self, engine, demo_data, numeric_features):
        engine.preprocess(demo_data)
        result = engine.segment_customers(demo_data, numeric_features, n_clusters=3)
        assert "n_clusters" in result
        assert "labels" in result
        assert "cluster_sizes" in result
        assert "cluster_centers" in result

    def test_correct_number_of_clusters(self, engine, demo_data, numeric_features):
        result = engine.segment_customers(demo_data, numeric_features, n_clusters=4)
        assert result["n_clusters"] == 4
        assert len(result["cluster_sizes"]) == 4

    def test_all_respondents_assigned(self, engine, demo_data, numeric_features):
        result = engine.segment_customers(demo_data, numeric_features, n_clusters=3)
        assert len(result["labels"]) == len(demo_data)
        total = sum(result["cluster_sizes"].values())
        assert total == len(demo_data)

    def test_pca_coords_shape(self, engine, demo_data, numeric_features):
        result = engine.segment_customers(demo_data, numeric_features, n_clusters=3)
        coords = np.array(result["pca_coords"])
        assert coords.shape == (len(demo_data), 2)


class TestFactorAnalysis:
    def test_returns_correct_structure(self, engine, demo_data, numeric_features):
        result = engine.factor_analysis(demo_data, numeric_features, n_factors=3)
        assert result["n_factors"] == 3
        assert len(result["explained_variance"]) == 3

    def test_variance_sums_below_one(self, engine, demo_data, numeric_features):
        result = engine.factor_analysis(demo_data, numeric_features, n_factors=3)
        assert sum(result["explained_variance"]) <= 1.0

    def test_loadings_summary_has_factors(self, engine, demo_data, numeric_features):
        result = engine.factor_analysis(demo_data, numeric_features, n_factors=3)
        assert len(result["loadings_summary"]) == 3


class TestRegression:
    def test_returns_r_squared(self, engine, demo_data):
        clean = engine.preprocess(demo_data)
        predictors = ["treatment_satisfaction", "side_effect_concern", "cost_sensitivity"]
        result = engine.regression_analysis(clean, "adoption_likelihood", predictors)
        assert 0 <= result["r_squared"] <= 1

    def test_coefficients_for_all_predictors(self, engine, demo_data):
        clean = engine.preprocess(demo_data)
        predictors = ["treatment_satisfaction", "side_effect_concern", "brand_awareness"]
        result = engine.regression_analysis(clean, "adoption_likelihood", predictors)
        assert set(result["coefficients"].keys()) == set(predictors)

    def test_top_predictor_in_predictors(self, engine, demo_data):
        clean = engine.preprocess(demo_data)
        predictors = ["treatment_satisfaction", "side_effect_concern", "cost_sensitivity"]
        result = engine.regression_analysis(clean, "adoption_likelihood", predictors)
        assert result["top_predictor"] in predictors

    def test_significance_flags(self, engine, demo_data):
        clean = engine.preprocess(demo_data)
        predictors = ["treatment_satisfaction", "side_effect_concern"]
        result = engine.regression_analysis(clean, "adoption_likelihood", predictors)
        for coeff in result["coefficients"].values():
            assert "significant" in coeff
            assert isinstance(coeff["significant"], bool)


class TestConjointSimulation:
    def test_returns_attributes(self, engine, demo_data):
        result = engine.conjoint_simulation(demo_data)
        assert "attributes" in result
        assert "relative_importance_pct" in result

    def test_importance_sums_to_100(self, engine, demo_data):
        result = engine.conjoint_simulation(demo_data)
        total = sum(result["relative_importance_pct"].values())
        assert abs(total - 100.0) < 0.5
