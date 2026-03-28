"""
Statistical Analysis Engine for Healthcare Market Research.
Implements regression, clustering, factor analysis, and conjoint simulation.
"""

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from scipy import stats
import statsmodels.api as sm


class StatisticalEngine:
    """Core statistical analysis methods for pharmaceutical market research."""

    def __init__(self):
        self.scaler = StandardScaler()

    def preprocess(self, df: pd.DataFrame) -> pd.DataFrame:
        """Clean and preprocess survey data."""
        df_clean = df.copy()

        # Encode categorical variables
        if "gender" in df_clean.columns:
            df_clean["gender_code"] = df_clean["gender"].map(
                {"M": 0, "F": 1, "Other": 2}
            )
        if "condition_severity" in df_clean.columns:
            df_clean["severity_code"] = df_clean["condition_severity"].map(
                {"Mild": 1, "Moderate": 2, "Severe": 3}
            )
        if "region" in df_clean.columns:
            region_dummies = pd.get_dummies(df_clean["region"], prefix="region", drop_first=True)
            df_clean = pd.concat([df_clean, region_dummies], axis=1)

        # Handle missing values
        numeric_cols = df_clean.select_dtypes(include=[np.number]).columns
        df_clean[numeric_cols] = df_clean[numeric_cols].fillna(
            df_clean[numeric_cols].median()
        )

        return df_clean

    def segment_customers(
        self, df: pd.DataFrame, features: list[str], n_clusters: int = 4
    ) -> dict:
        """K-Means customer segmentation on survey response features."""
        X = df[features].values
        X_scaled = self.scaler.fit_transform(X)

        kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
        labels = kmeans.fit_predict(X_scaled)

        # Compute cluster profiles
        df_seg = df[features].copy()
        df_seg["cluster"] = labels

        cluster_centers = {}
        cluster_sizes = {}
        for c in range(n_clusters):
            mask = df_seg["cluster"] == c
            cluster_sizes[f"Segment_{c}"] = int(mask.sum())
            cluster_centers[f"Segment_{c}"] = (
                df_seg.loc[mask, features].mean().round(2).to_dict()
            )

        # PCA for 2D visualization coordinates
        pca = PCA(n_components=2)
        coords = pca.fit_transform(X_scaled)

        return {
            "n_clusters": n_clusters,
            "labels": labels.tolist(),
            "cluster_sizes": cluster_sizes,
            "cluster_centers": cluster_centers,
            "pca_coords": coords.tolist(),
            "pca_variance_explained": pca.explained_variance_ratio_.tolist(),
            "inertia": float(kmeans.inertia_),
        }

    def factor_analysis(
        self, df: pd.DataFrame, features: list[str], n_factors: int = 3
    ) -> dict:
        """Factor analysis using PCA to identify latent dimensions in survey data."""
        X = df[features].values
        X_scaled = self.scaler.fit_transform(X)

        pca = PCA(n_components=n_factors)
        pca.fit(X_scaled)

        loadings = pd.DataFrame(
            pca.components_.T,
            columns=[f"Factor_{i+1}" for i in range(n_factors)],
            index=features,
        )

        # Identify top-loading features per factor
        loadings_summary = {}
        for factor in loadings.columns:
            top = loadings[factor].abs().nlargest(3)
            loadings_summary[factor] = {
                feat: round(loadings.loc[feat, factor], 3) for feat in top.index
            }

        return {
            "n_factors": n_factors,
            "explained_variance": pca.explained_variance_ratio_.round(4).tolist(),
            "total_variance_explained": round(
                pca.explained_variance_ratio_.sum(), 4
            ),
            "loadings": loadings.round(4).to_dict(),
            "loadings_summary": loadings_summary,
        }

    def regression_analysis(
        self, df: pd.DataFrame, target: str, predictors: list[str]
    ) -> dict:
        """OLS regression to identify key drivers of the target variable."""
        X = df[predictors].values
        y = df[target].values

        X_with_const = sm.add_constant(X)
        model = sm.OLS(y, X_with_const).fit()

        coefficients = {}
        for i, pred in enumerate(predictors):
            coefficients[pred] = {
                "coefficient": round(model.params[i + 1], 4),
                "p_value": round(model.pvalues[i + 1], 4),
                "significant": bool(model.pvalues[i + 1] < 0.05),
            }

        # Find top predictor by absolute coefficient value
        top_pred = max(coefficients, key=lambda k: abs(coefficients[k]["coefficient"]))

        return {
            "r_squared": round(model.rsquared, 4),
            "adj_r_squared": round(model.rsquared_adj, 4),
            "f_statistic": round(model.fvalue, 4),
            "f_pvalue": round(model.f_pvalue, 6),
            "coefficients": coefficients,
            "top_predictor": top_pred,
            "n_observations": int(model.nobs),
        }

    def conjoint_simulation(self, df: pd.DataFrame) -> dict:
        """Simplified conjoint-style simulation for treatment attribute preferences."""
        rng = np.random.RandomState(123)

        # Simulate attribute utilities (in a real scenario, from MaxDiff/CBC survey)
        attributes = {
            "efficacy": {"high": 2.5, "medium": 1.0, "low": -1.5},
            "side_effects": {"none": 2.0, "mild": 0.5, "moderate": -1.0, "severe": -3.0},
            "cost_monthly": {"$50": 1.5, "$150": 0.5, "$300": -0.8, "$500": -2.0},
            "dosing": {"once_daily": 1.8, "twice_daily": 0.5, "weekly_injection": -0.5},
        }

        # Compute importance scores
        importance = {}
        for attr, levels in attributes.items():
            utility_range = max(levels.values()) - min(levels.values())
            importance[attr] = round(utility_range, 2)

        total_importance = sum(importance.values())
        relative_importance = {
            k: round(v / total_importance * 100, 1) for k, v in importance.items()
        }

        return {
            "attributes": attributes,
            "importance_scores": importance,
            "relative_importance_pct": relative_importance,
            "n_attributes": len(attributes),
            "methodology": "Simulated conjoint utilities for demonstration",
        }
