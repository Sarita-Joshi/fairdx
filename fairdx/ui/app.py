from __future__ import annotations

from pathlib import Path
import pandas as pd
import gradio as gr
import plotly.express as px

from fairdx.ui.loaders import (
    load_fairness_summary,
    load_raw_predictions,
)

# ============================================================
# Styling
# ============================================================

CSS = """
#app-container {
    max-width: 1200px;
    margin: auto;
}
.dataframe table {
    font-size: 12px;
}
"""

EPS = 1e-6


# ============================================================
# Helpers
# ============================================================

def clean_numeric(df: pd.DataFrame) -> pd.DataFrame:
    for c in df.select_dtypes(include="number").columns:
        df[c] = df[c].apply(lambda x: 0.0 if abs(x) < EPS else round(x, 4))
    return df


# ============================================================
# UI
# ============================================================

def launch_ui(metrics_path: str, raw_path: str | None = None):

    metrics = load_fairness_summary(metrics_path)
    df_single = clean_numeric(metrics["single_attribute"])
    df_cond = clean_numeric(metrics["conditional"])
    df_inter = clean_numeric(metrics["intersectional"])

    df_raw = load_raw_predictions(raw_path) if raw_path else None

    models = sorted(
        set(df_single["model"])
        | set(df_cond["model"])
        | set(df_inter["model"])
    )

    attributes = sorted(df_single["attribute"].unique())

    # --------------------------------------------------------
    # Build UI
    # --------------------------------------------------------
    with gr.Blocks(css=CSS) as demo:
        with gr.Column(elem_id="app-container"):

            gr.Markdown("## FairDX Interactive Fairness Explorer")

            with gr.Tabs():

                # =================================================
                # TAB 1 — FAIRNESS METRICS
                # =================================================
                with gr.Tab("Fairness Metrics"):

                    with gr.Row():
                        view = gr.Radio(
                            ["single_attribute", "conditional", "intersectional"],
                            value="single_attribute",
                            label="View",
                        )
                        model_dd = gr.Dropdown(
                            models, value=models[0], label="Model"
                        )

                    with gr.Row():
                        primary_dd = gr.Dropdown(
                            attributes, label="Primary Attribute", visible=False
                        )
                        secondary_dd = gr.Dropdown(
                            attributes, label="Secondary Attribute", visible=False
                        )

                    table = gr.Dataframe(interactive=False)

                    with gr.Row():
                        plot_left = gr.Plot()
                        plot_right = gr.Plot()

                # =================================================
                # TAB 2 — DATASET OVERVIEW
                # =================================================
                with gr.Tab("Dataset Overview"):
                    if df_raw is not None:
                        gr.Markdown("### Dataset Summary")
                        summary = (
                            df_raw.describe(include="all")
                            .transpose()
                            .reset_index()
                        )
                        gr.Dataframe(summary, interactive=False)
                    else:
                        gr.Markdown("No raw dataset provided.")

                # =================================================
                # TAB 3 — RAW DATA EXPLORER
                # =================================================
                with gr.Tab("Raw Data Explorer"):
                    if df_raw is not None:
                        with gr.Row():
                            raw_model = gr.Dropdown(
                                sorted(df_raw["model"].unique()),
                                label="Model",
                            )
                            raw_variant = gr.Dropdown(
                                sorted(df_raw["variant_type"].unique()),
                                label="Variant Type",
                            )

                        raw_table = gr.Dataframe(
                            df_raw.head(200), interactive=False
                        )
                    else:
                        gr.Markdown("No raw dataset provided.")

            # ====================================================
            # CALLBACKS
            # ====================================================

            def update(view, model, primary, secondary):

                # ------------------------------
                # SINGLE ATTRIBUTE
                # ------------------------------
                if view == "single_attribute":
                    df = df_single[df_single["model"] == model]

                    show_cols = [
                        "model",
                        "attribute",
                        "spd",
                        "acc_priv",
                        "acc_disadv",
                        "n_priv",
                        "n_disadv",
                    ]
                    df_show = df[show_cols]

                    fig1 = px.bar(
                        df_show,
                        x="attribute",
                        y="spd",
                        title="Single-Attribute SPD",
                        color="spd",
                        color_continuous_scale="RdBu",
                    )

                    fig2 = px.bar(
                        df_show,
                        x="attribute",
                        y=df_show["acc_priv"] - df_show["acc_disadv"],
                        title="Accuracy Gap (Priv − Disadv)",
                    )

                    return (
                        gr.update(visible=False),
                        gr.update(visible=False),
                        df_show,
                        fig1,
                        fig2,
                    )

                # ------------------------------
                # CONDITIONAL
                # ------------------------------
                if view == "conditional":
                    df = df_cond[
                        (df_cond["model"] == model)
                        & (df_cond["primary"] == primary)
                    ]

                    fig1 = px.bar(
                        df,
                        x="secondary",
                        y="spd",
                        title="Conditional SPD",
                    )

                    fig2 = px.bar(
                        df,
                        x="secondary",
                        y=df["acc_priv"] - df["acc_disadv"],
                        title="Conditional Accuracy Gap",
                    )

                    return (
                        gr.update(visible=True),
                        gr.update(visible=True),
                        df,
                        fig1,
                        fig2,
                    )

                # ------------------------------
                # INTERSECTIONAL
                # ------------------------------
                if view == "intersectional":
                    df = df_inter[df_inter["model"] == model]

                    fig1 = px.bar(
                        df,
                        x="attributes",
                        y="spd_intersectional",
                        title="Intersectional SPD",
                    )

                    fig2 = px.bar(
                        df,
                        x="attributes",
                        y="amplification",
                        title="Bias Amplification",
                    )

                    return (
                        gr.update(visible=False),
                        gr.update(visible=False),
                        df,
                        fig1,
                        fig2,
                    )

            view.change(
                update,
                inputs=[view, model_dd, primary_dd, secondary_dd],
                outputs=[primary_dd, secondary_dd, table, plot_left, plot_right],
            )

            model_dd.change(
                update,
                inputs=[view, model_dd, primary_dd, secondary_dd],
                outputs=[primary_dd, secondary_dd, table, plot_left, plot_right],
            )

    demo.launch()
