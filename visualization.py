"""
Visualization Engine for Healthcare Analytics Pipeline.
Generates publication-quality charts for client deliverables.
"""

import logging
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

logger = logging.getLogger(__name__)


class VisualizationEngine:
    """Generate analytical visualizations for pharmaceutical market research."""

    def __init__(self):
        sns.set_theme(style="whitegrid", palette="deep")
        plt.rcParams.update({"figure.dpi": 150, "savefig.bbox": "tight"})

    def plot_segments(self, seg_results: dict, output_path: str | Path) -> None:
        """Plot customer segments in 2D PCA space."""
        coords = np.array(seg_results["pca_coords"])
        labels = np.array(seg_results["labels"])
        n_clusters = seg_results["n_clusters"]

        fig, axes = plt.subplots(1, 2, figsize=(14, 5))

        # Scatter plot
        colors = sns.color_palette("deep", n_clusters)
        for c in range(n_clusters):
            mask = labels == c
            axes[0].scatter(
                coords[mask, 0], coords[mask, 1],
                c=[colors[c]], label=f"Segment {c}",
                alpha=0.6, s=30,
            )
        axes[0].set_xlabel("PC1")
        axes[0].set_ylabel("PC2")
        axes[0].set_title("Patient Segments (PCA Projection)")
        axes[0].legend()

        # Cluster sizes bar chart
        sizes = seg_results["cluster_sizes"]
        axes[1].bar(sizes.keys(), sizes.values(), color=colors)
        axes[1].set_title("Segment Sizes")
        axes[1].set_ylabel("Count")
        plt.xticks(rotation=45)

        plt.tight_layout()
        plt.savefig(output_path)
        plt.close()
        logger.info(f"Segment plot saved to {output_path}")

    def plot_factor_loadings(self, factor_results: dict, output_path: str | Path) -> None:
        """Plot factor loadings heatmap."""
        loadings = factor_results["loadings"]
        features = list(next(iter(loadings.values())).keys())
        factors = list(loadings.keys())

        matrix = np.array([[loadings[f][feat] for f in factors] for feat in features])

        fig, ax = plt.subplots(figsize=(8, 6))
        sns.heatmap(
            matrix,
            xticklabels=factors,
            yticklabels=features,
            annot=True,
            fmt=".2f",
            cmap="RdBu_r",
            center=0,
            ax=ax,
        )
        ax.set_title("Factor Loadings — Pharmaceutical Survey Dimensions")
        plt.tight_layout()
        plt.savefig(output_path)
        plt.close()
        logger.info(f"Factor loadings plot saved to {output_path}")

    def plot_regression_coefficients(
        self, reg_results: dict, output_path: str | Path
    ) -> None:
        """Plot regression coefficients with significance indicators."""
        coeffs = reg_results["coefficients"]
        names = list(coeffs.keys())
        values = [coeffs[n]["coefficient"] for n in names]
        significant = [coeffs[n]["significant"] for n in names]

        colors = ["#2ecc71" if s else "#95a5a6" for s in significant]

        fig, ax = plt.subplots(figsize=(8, 5))
        bars = ax.barh(names, values, color=colors)
        ax.axvline(x=0, color="black", linewidth=0.8)
        ax.set_xlabel("Coefficient")
        ax.set_title(
            f"Regression Coefficients — Adoption Likelihood (R² = {reg_results['r_squared']:.3f})"
        )

        # Legend
        from matplotlib.patches import Patch
        legend_elements = [
            Patch(facecolor="#2ecc71", label="Significant (p < 0.05)"),
            Patch(facecolor="#95a5a6", label="Not Significant"),
        ]
        ax.legend(handles=legend_elements, loc="lower right")

        plt.tight_layout()
        plt.savefig(output_path)
        plt.close()
        logger.info(f"Regression plot saved to {output_path}")
