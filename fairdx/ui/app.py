from __future__ import annotations

from pathlib import Path
import gradio as gr

from fairdx.ui.loaders import (
    load_fairness_summary,
    load_raw_predictions,
)

from fairdx.ui.components.fairness_views import render_fairness_views
from fairdx.ui.components.eval_viz import render_eval_visualizations
from fairdx.ui.components.dataset_explorer import render_dataset_explorer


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


# ============================================================
# Main UI entry
# ============================================================

def launch_ui(
    metrics_path: str,
    raw_path: str | None = None,
    viz_path: str | None = None,
):
    """
    Launch FairDX interactive UI.

    Parameters
    ----------
    metrics_path : str
        Path to fairness_summary.json
    raw_path : str | None
        Path to combined_results.csv
    viz_path : str | None
        Path to evaluation.visualizations_output directory
    """

    # --------------------------------------------------------
    # Load data (authoritative loaders ONLY)
    # --------------------------------------------------------
    metrics = load_fairness_summary(metrics_path)

    df_single = metrics["single_attribute"]
    df_cond = metrics["conditional"]
    df_inter = metrics["intersectional"]

    df_raw = load_raw_predictions(raw_path) if raw_path else None

    # --------------------------------------------------------
    # Shared UI state
    # --------------------------------------------------------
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

                # ---------------------------------------------
                # Interactive fairness exploration
                # ---------------------------------------------
                render_fairness_views(
                    df_single=df_single,
                    df_cond=df_cond,
                    df_inter=df_inter,
                    models=models,
                    attributes=attributes,
                )

                # ---------------------------------------------
                # Static evaluation figures (from evaluator)
                # ---------------------------------------------
                render_eval_visualizations(viz_path)

                # ---------------------------------------------
                # Dataset + raw predictions explorer
                # ---------------------------------------------
                render_dataset_explorer(df_raw)

    demo.launch()
