import json
import os
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import numpy as np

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
        
    def _save_table_image(self, df, name):
        """Render a pandas DataFrame as an image table."""
        fig, ax = plt.subplots(figsize=(len(df.columns) * 1.2, len(df) * 0.5 + 1))
        ax.axis("off")
        table = ax.table(
            cellText=df.values,
            colLabels=df.columns,
            cellLoc='center',
            loc='center'
        )
        table.auto_set_font_size(False)
        table.set_fontsize(9)
        table.scale(1.2, 1.2)

        plt.savefig(os.path.join(self.output_dir, f"{name}.png"),
                    dpi=300, bbox_inches="tight")
        plt.close()



    def table_single_image(self):
        self._save_table_image(self.df_single, "single_attribute_models_table")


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
            print("TODO: implement stacked panel for multiple models")

    def table_conditional_image(self):
        self._save_table_image(self.df_conditional, "conditional_models_table")


    # ===============================================================
    # INTERSECTIONAL (model comparison)
    # ===============================================================

    def plot_intersectional_amplification(self):
        df = self.df_intersectional.copy()
        df["AbsAmp"] = df["Amplification"].abs()
        df = df.sort_values("AbsAmp", ascending=False)

        plt.figure(figsize=(12, 6))
        sns.barplot(
            data=df,
            y="Attributes",
            x="Amplification",
            hue="Model",
            orient="h"
        )
        plt.axvline(0, color="black", linewidth=1)
        plt.title("Intersectional Bias Amplification (Sorted by Severity)")
        plt.xlabel("Bias Amplification (Intersectional − Expected)")
        plt.ylabel("Attribute Intersection")
        self._savefig("intersectional_amplification_sorted")
        
    def heatmap_intersectional_amplification(self):
        heat = self.df_intersectional.pivot(
            index="Attributes",
            columns="Model",
            values="Amplification"
        )

        plt.figure(figsize=(10, 6))
        sns.heatmap(
            heat, cmap="coolwarm",
            center=0, annot=True, fmt=".3f"
        )
        plt.title("Intersectional Bias Amplification Heatmap")
        self._savefig("intersectional_amplification_heatmap")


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

    def table_intersectional_image(self):
        self._save_table_image(self.df_intersectional, "intersectional_models_table")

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

    def table_spd_by_model(self):
        pivot = self.df_single.pivot(
            index="Attribute",
            columns="Model",
            values="SPD"
        ).round(3)
        self._save_table_image(pivot.reset_index(), "spd_by_model")
        
    def heatmap_single_spd(self):
        heat = self.df_single.pivot(
            index="Attribute",
            columns="Model",
            values="SPD"
        )
        plt.figure(figsize=(8, 4))
        sns.heatmap(
            heat, annot=True, cmap="coolwarm",
            center=0, fmt=".3f"
        )
        plt.title("Single-Attribute SPD (Model Comparison)")
        self._savefig("single_spd_heatmap")
        
    def table_top_bias(self, k=5):
        df = self.df_intersectional.copy()
        df["AbsBias"] = df["SPD_Intersectional"].abs()
        top = df.sort_values("AbsBias", ascending=False).head(k)
        self._save_table_image(
            top.round(3),
            f"top_{k}_intersectional_bias"
        )

    def table_top_bias_split(self, k=5):
        df = self.df_intersectional.copy()
        df["AbsBias"] = df["SPD_Intersectional"].abs()
        top = df.sort_values("AbsBias", ascending=False).head(k)

        # Table A: compact “what matters” columns (edit list if your names differ)
        cols_a = [c for c in ["Model", "Attributes", "SPD_Intersectional", "Amplification", "Expected"] if c in top.columns]
        table_a = top[cols_a].round(3)
        self._save_table_image(table_a, f"top_{k}_intersectional_bias_A_compact")

        # Table B: everything else (appendix-friendly)
        cols_b = [c for c in top.columns if c not in cols_a or c == "Model"]
        table_b = top[cols_b].round(3)
        self._save_table_image(table_b, f"top_{k}_intersectional_bias_B_details")


    # ===============================================================
    # Produce EVERYTHING
    # ===============================================================

    def make_all(self):
        print(f"Generating model-aware fairness outputs → {self.output_dir}")

        # Single Attribute
        self.plot_single_spd()
        self.plot_single_accuracy()
        # self.latex_single_table()

        # Conditional
        self.plot_conditional_heatmap_by_model()
        # self.latex_conditional_table()

        # Intersectional
        self.plot_intersectional_amplification()
        self.heatmap_intersectional_amplification()
        self.plot_intersectional_spd()
        # self.latex_intersectional_table()
        
        # Tables as images
        self.heatmap_single_spd()
        self.table_spd_by_model()
        self.table_top_bias_split(k=5)



        # DIF
        self.plot_dif_distribution()

        print("✓ All plots + LaTeX tables generated.")



# -------------------------
# Example Usage
# -------------------------

if __name__ == "__main__":
    viz = FairnessVisualizer("outputs/fairness_summary.json")
    viz.make_all()
