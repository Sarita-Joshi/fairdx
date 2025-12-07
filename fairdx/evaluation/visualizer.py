import json
import os
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import numpy as np
import logging
logger = logging.getLogger("fairdx")

sns.set(style="whitegrid")


class FairnessVisualizer:
    def __init__(self, json_path, output_dir="outputs/visualizations"):
        self.json_path = json_path
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)

        with open(json_path, "r") as f:
            self.data = json.load(f)

        # Convert to DataFrames
        self.df_single = pd.DataFrame(self.data["single_attribute"])
        self.df_conditional = pd.DataFrame(self.data["conditional"])
        self.df_intersectional = pd.DataFrame(self.data["intersectional"])

        # Identify all models in file
        self.models = sorted(self.df_single["Model"].unique())

    # -------------------------
    # Utility
    # -------------------------

    def _savefig(self, name):
        plt.savefig(os.path.join(self.output_dir, f"{name}.png"),
                    dpi=300, bbox_inches="tight")
        plt.close()

    def _save_latex(self, name, content):
        with open(os.path.join(self.output_dir, f"{name}.tex"), "w") as f:
            f.write(content)

    # ===============================================================
    # SINGLE ATTRIBUTE (with model comparison)
    # ===============================================================

    def plot_single_spd(self):
        plt.figure(figsize=(8, 5))
        sns.barplot(
            data=self.df_single,
            x="Attribute",
            y="SPD",
            hue="Model"
        )
        plt.axhline(0, color="black")
        plt.title("Single-Attribute SPD Across Models")
        self._savefig("single_spd_model_comparison")

    def plot_single_accuracy(self):
        df = self.df_single.copy()
        df_long = df.melt(
            id_vars=["Model", "Attribute"],
            value_vars=["Acc_Priv", "Acc_Disadv"],
            var_name="Group",
            value_name="Accuracy"
        )

        plt.figure(figsize=(9, 5))
        sns.barplot(data=df_long, x="Attribute", y="Accuracy",
                    hue="Model", ci=None)
        plt.title("Priv vs Disadv Accuracy Across Models")
        self._savefig("single_accuracy_model_comparison")

    def latex_single_table(self):
        latex = self.df_single.to_latex(index=False, float_format="%.4f")
        self._save_latex("single_attribute_models", latex)

    # ===============================================================
    # CONDITIONAL (multi-model comparisons)
    # ===============================================================

    def plot_conditional_heatmap_by_model(self):
        """
        Creates one heatmap per model and a combined multi-model SPD comparison matrix.
        """
        for model in self.models:
            df = self.df_conditional[self.df_conditional["Model"] == model]
            heat = df.pivot(index="Primary", columns="Secondary", values="SPD")

            plt.figure(figsize=(7, 6))
            sns.heatmap(
                heat, annot=True, cmap="coolwarm",
                vmin=-0.05, vmax=0.05, fmt=".3f"
            )
            plt.title(f"Conditional SPD Heatmap — {model}")
            self._savefig(f"conditional_heatmap_{model}")

        # Combined comparison heatmap (only if multiple models)
        if len(self.models) > 1:
            logger.info("TODO: implement stacked panel for multiple models")

    def latex_conditional_table(self):
        latex = self.df_conditional.to_latex(index=False, float_format="%.4f")
        self._save_latex("conditional_models", latex)

    # ===============================================================
    # INTERSECTIONAL (model comparison)
    # ===============================================================

    def plot_intersectional_amplification(self):
        plt.figure(figsize=(12, 5))
        sns.barplot(
            data=self.df_intersectional,
            x="Attributes", y="Amplification", hue="Model"
        )
        plt.axhline(0, color="black")
        plt.xticks(rotation=40, ha="right")
        plt.title("Intersectional Bias Amplification Across Models")
        self._savefig("intersectional_amplification_model_comparison")

    def plot_intersectional_spd(self):
        plt.figure(figsize=(12, 5))
        sns.barplot(
            data=self.df_intersectional,
            x="Attributes", y="SPD_Intersectional", hue="Model"
        )
        plt.axhline(0, color="black")
        plt.xticks(rotation=40, ha="right")
        plt.title("Intersectional SPD Across Models")
        self._savefig("intersectional_spd_model_comparison")

    def latex_intersectional_table(self):
        latex = self.df_intersectional.to_latex(
            index=False, float_format="%.4f"
        )
        self._save_latex("intersectional_models", latex)

    # ===============================================================
    # DIF DISTRIBUTION (per model)
    # ===============================================================

    def plot_dif_distribution(self):
        df = self.df_single.copy()
        df_long = df.melt(
            id_vars=["Model", "Attribute"],
            value_vars=["DIF_positive", "DIF_negative", "DIF_zero"],
            var_name="DIF_Type",
            value_name="Count"
        )

        plt.figure(figsize=(10, 5))
        sns.barplot(
            data=df_long, x="Attribute", y="Count",
            hue="DIF_Type"
        )
        plt.title("DIF Distribution Across Models")
        self._savefig("dif_distribution_models")

    # ===============================================================
    # Produce EVERYTHING
    # ===============================================================

    def make_all(self):
        logger.info(f"Generating model-aware fairness outputs -> {self.output_dir}")

        # Single Attribute
        self.plot_single_spd()
        self.plot_single_accuracy()
        self.latex_single_table()

        # Conditional
        self.plot_conditional_heatmap_by_model()
        self.latex_conditional_table()

        # Intersectional
        self.plot_intersectional_amplification()
        self.plot_intersectional_spd()
        self.latex_intersectional_table()

        # DIF
        self.plot_dif_distribution()

        logger.info(" All plots + LaTeX tables generated.")



# -------------------------
# Example Usage
# -------------------------

if __name__ == "__main__":
    viz = FairnessVisualizer("outputs/fairness_summary.json")
    viz.make_all()
