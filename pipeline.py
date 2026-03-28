"""
Healthcare Analytics Pipeline — LLM-Assisted Statistical Analysis
Combines classical statistical modeling with LLM-driven insight extraction
for pharmaceutical market research analytics.
"""

import argparse
import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd

from statistical_engine import StatisticalEngine
from llm_analyzer import LLMAnalyzer
from visualization import VisualizationEngine

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


def generate_demo_survey_data(n_respondents: int = 500, seed: int = 42) -> pd.DataFrame:
    """Generate synthetic pharmaceutical survey data for demonstration."""
    rng = np.random.RandomState(seed)

    data = {
        "respondent_id": range(1, n_respondents + 1),
        "age": rng.randint(25, 75, n_respondents),
        "gender": rng.choice(["M", "F", "Other"], n_respondents, p=[0.48, 0.48, 0.04]),
        "region": rng.choice(
            ["Northeast", "Southeast", "Midwest", "West", "Southwest"],
            n_respondents,
        ),
        "condition_severity": rng.choice(
            ["Mild", "Moderate", "Severe"], n_respondents, p=[0.3, 0.5, 0.2]
        ),
        "treatment_satisfaction": rng.randint(1, 11, n_respondents),
        "side_effect_concern": rng.randint(1, 11, n_respondents),
        "cost_sensitivity": rng.randint(1, 11, n_respondents),
        "brand_awareness": rng.randint(1, 11, n_respondents),
        "willingness_to_switch": rng.randint(1, 11, n_respondents),
        "physician_trust": rng.randint(1, 11, n_respondents),
        "digital_engagement": rng.randint(1, 11, n_respondents),
        "adherence_score": rng.uniform(0.3, 1.0, n_respondents).round(2),
        "monthly_rx_spend": rng.uniform(50, 800, n_respondents).round(2),
        "prior_treatments": rng.randint(0, 6, n_respondents),
    }

    df = pd.DataFrame(data)

    # Add correlated outcome: likelihood to adopt new therapy
    df["adoption_likelihood"] = (
        0.3 * df["treatment_satisfaction"]
        - 0.2 * df["side_effect_concern"]
        - 0.15 * df["cost_sensitivity"]
        + 0.25 * df["brand_awareness"]
        + 0.1 * df["digital_engagement"]
        + rng.normal(0, 1, n_respondents)
    ).clip(1, 10).round(1)

    return df


class HealthcareAnalyticsPipeline:
    """End-to-end pipeline for pharmaceutical market research analytics."""

    def __init__(self, llm_api_key: str | None = None):
        self.stats_engine = StatisticalEngine()
        self.llm_analyzer = LLMAnalyzer(api_key=llm_api_key)
        self.viz_engine = VisualizationEngine()
        self.results = {}

    def run(self, df: pd.DataFrame, output_dir: str = "output") -> dict:
        """Execute the full analytics pipeline."""
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)

        logger.info("Step 1: Data preprocessing")
        df_clean = self.stats_engine.preprocess(df)

        logger.info("Step 2: Customer segmentation (K-Means clustering)")
        numeric_cols = [
            "treatment_satisfaction", "side_effect_concern", "cost_sensitivity",
            "brand_awareness", "willingness_to_switch", "physician_trust",
            "digital_engagement", "adherence_score",
        ]
        seg_results = self.stats_engine.segment_customers(
            df_clean, features=numeric_cols, n_clusters=4
        )
        self.results["segmentation"] = seg_results

        logger.info("Step 3: Factor analysis")
        factor_results = self.stats_engine.factor_analysis(
            df_clean, features=numeric_cols, n_factors=3
        )
        self.results["factor_analysis"] = factor_results

        logger.info("Step 4: Regression — predict adoption likelihood")
        predictors = [
            "treatment_satisfaction", "side_effect_concern", "cost_sensitivity",
            "brand_awareness", "digital_engagement", "adherence_score",
        ]
        reg_results = self.stats_engine.regression_analysis(
            df_clean, target="adoption_likelihood", predictors=predictors
        )
        self.results["regression"] = reg_results

        logger.info("Step 5: Conjoint simulation")
        conjoint_results = self.stats_engine.conjoint_simulation(df_clean)
        self.results["conjoint"] = conjoint_results

        logger.info("Step 6: LLM-assisted insight extraction")
        llm_insights = self.llm_analyzer.extract_insights(self.results)
        self.results["llm_insights"] = llm_insights

        logger.info("Step 7: Generate visualizations")
        self.viz_engine.plot_segments(seg_results, output_path / "segments.png")
        self.viz_engine.plot_factor_loadings(factor_results, output_path / "factors.png")
        self.viz_engine.plot_regression_coefficients(reg_results, output_path / "regression.png")

        logger.info("Step 8: Compile report")
        report = self._compile_report()
        report_path = output_path / "analytics_report.json"
        with open(report_path, "w") as f:
            json.dump(report, f, indent=2, default=str)

        logger.info(f"Pipeline complete. Report saved to {report_path}")
        return report

    def _compile_report(self) -> dict:
        """Compile all results into a structured report."""
        return {
            "summary": {
                "n_segments": self.results["segmentation"]["n_clusters"],
                "n_factors": self.results["factor_analysis"]["n_factors"],
                "regression_r2": self.results["regression"]["r_squared"],
                "top_predictor": self.results["regression"]["top_predictor"],
            },
            "segmentation": {
                "cluster_sizes": self.results["segmentation"]["cluster_sizes"],
                "cluster_centers": self.results["segmentation"]["cluster_centers"],
            },
            "factor_analysis": {
                "explained_variance": self.results["factor_analysis"]["explained_variance"],
                "loadings_summary": self.results["factor_analysis"]["loadings_summary"],
            },
            "regression": {
                "r_squared": self.results["regression"]["r_squared"],
                "coefficients": self.results["regression"]["coefficients"],
            },
            "conjoint": self.results["conjoint"],
            "llm_insights": self.results["llm_insights"],
        }


def main():
    parser = argparse.ArgumentParser(description="Healthcare Analytics Pipeline")
    parser.add_argument("--input", type=str, help="Path to survey data CSV")
    parser.add_argument("--output", type=str, default="output", help="Output directory")
    parser.add_argument("--demo", action="store_true", help="Run with demo data")
    parser.add_argument("--llm-key", type=str, default=None, help="OpenAI API key")
    args = parser.parse_args()

    if args.demo:
        logger.info("Generating demo pharmaceutical survey data (500 respondents)")
        df = generate_demo_survey_data()
    elif args.input:
        df = pd.read_csv(args.input)
    else:
        parser.error("Provide --input CSV or use --demo")

    pipeline = HealthcareAnalyticsPipeline(llm_api_key=args.llm_key)
    report = pipeline.run(df, output_dir=args.output)
    print(json.dumps(report["summary"], indent=2, default=str))


if __name__ == "__main__":
    main()
