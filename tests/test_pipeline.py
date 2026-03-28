"""Tests for the end-to-end Healthcare Analytics Pipeline."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

from pipeline import generate_demo_survey_data, HealthcareAnalyticsPipeline


class TestDemoDataGeneration:
    def test_returns_dataframe(self):
        df = generate_demo_survey_data(n_respondents=50)
        assert isinstance(df, pd.DataFrame)

    def test_correct_row_count(self):
        df = generate_demo_survey_data(n_respondents=100)
        assert len(df) == 100

    def test_has_required_columns(self):
        df = generate_demo_survey_data(n_respondents=10)
        required = [
            "respondent_id", "age", "gender", "region",
            "condition_severity", "treatment_satisfaction",
            "adoption_likelihood",
        ]
        for col in required:
            assert col in df.columns, f"Missing column: {col}"

    def test_adoption_likelihood_range(self):
        df = generate_demo_survey_data(n_respondents=500)
        assert df["adoption_likelihood"].min() >= 1
        assert df["adoption_likelihood"].max() <= 10

    def test_reproducible_with_seed(self):
        df1 = generate_demo_survey_data(n_respondents=50, seed=99)
        df2 = generate_demo_survey_data(n_respondents=50, seed=99)
        pd.testing.assert_frame_equal(df1, df2)


class TestPipelineIntegration:
    def test_full_pipeline_runs(self, tmp_path):
        df = generate_demo_survey_data(n_respondents=100)
        pipeline = HealthcareAnalyticsPipeline(llm_api_key=None)
        report = pipeline.run(df, output_dir=str(tmp_path))
        assert "summary" in report
        assert "segmentation" in report
        assert "regression" in report
        assert "llm_insights" in report

    def test_report_file_created(self, tmp_path):
        df = generate_demo_survey_data(n_respondents=100)
        pipeline = HealthcareAnalyticsPipeline(llm_api_key=None)
        pipeline.run(df, output_dir=str(tmp_path))
        assert (tmp_path / "analytics_report.json").exists()

    def test_visualization_files_created(self, tmp_path):
        df = generate_demo_survey_data(n_respondents=100)
        pipeline = HealthcareAnalyticsPipeline(llm_api_key=None)
        pipeline.run(df, output_dir=str(tmp_path))
        assert (tmp_path / "segments.png").exists()
        assert (tmp_path / "factors.png").exists()
        assert (tmp_path / "regression.png").exists()

    def test_summary_has_metrics(self, tmp_path):
        df = generate_demo_survey_data(n_respondents=100)
        pipeline = HealthcareAnalyticsPipeline(llm_api_key=None)
        report = pipeline.run(df, output_dir=str(tmp_path))
        summary = report["summary"]
        assert "n_segments" in summary
        assert "regression_r2" in summary
        assert 0 <= summary["regression_r2"] <= 1
