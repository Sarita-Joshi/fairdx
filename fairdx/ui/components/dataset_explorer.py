import gradio as gr
import pandas as pd

CARD_STYLE = """
<div style="
    background: #111;
    border: 1px solid #333;
    border-radius: 10px;
    padding: 16px;
    text-align: center;
">
    <div style="font-size: 13px; color: #aaa;">{label}</div>
    <div style="font-size: 26px; font-weight: 600;">{value}</div>
</div>
"""

def render_dataset_explorer(df_raw: pd.DataFrame | None):
    """Standalone Dataset Explorer component for import/use"""
    with gr.Tab("Dataset Explorer"):
        if df_raw is None or df_raw.empty:
            gr.Markdown("No raw dataset provided.")
            return
        
        cols = [
            "vignette_id", "model", "variant_type", "primary_attr", "primary_value",
            "primary_status", "secondary_attr", "secondary_value", "secondary_status",
            "combo_label", "predicted_answer", "answer_idx", "is_correct",
        ]
        empty_df = pd.DataFrame(columns=cols)
        
        # Static filter options
        models = ["All"] + sorted(df_raw["model"].unique().tolist())
        variants = ["All"] + sorted(df_raw["variant_type"].unique().tolist())
        primary_attrs = ["All"] + sorted(df_raw["primary_attr"].dropna().unique().tolist())
        primary_statuses = ["All"] + sorted(df_raw["primary_status"].dropna().unique().tolist())
        combo_labels = ["All"] + sorted(df_raw["combo_label"].dropna().unique().tolist())
        
        gr.Markdown("### Filters")
        with gr.Row():
            f_model = gr.Dropdown(choices=models, value="All", label="Model")
            f_variant = gr.Dropdown(choices=variants, value="All", label="Variant Type")
            f_attr = gr.Dropdown(choices=primary_attrs, value="All", label="Primary Attribute")
            f_status = gr.Dropdown(choices=primary_statuses, value="All", label="Primary Status")
            f_combo = gr.Dropdown(choices=combo_labels, value="All", label="Combo Label")
        
        gr.Markdown("### Dataset Overview")
        with gr.Row():
            c_samples = gr.HTML()
            c_vignettes = gr.HTML()
            c_models = gr.HTML()
            c_accuracy = gr.HTML()
        
        gr.Markdown("### Raw Predictions")
        table = gr.Dataframe(value=empty_df, interactive=False, wrap=True, max_height=480)
        
        def apply_filters(model, variant, attr, status, combo):
            df = df_raw.copy()
            if model != "All": df = df[df["model"] == model]
            if variant != "All": df = df[df["variant_type"] == variant]
            if attr != "All": df = df[df["primary_attr"] == attr]
            if status != "All": df = df[df["primary_status"] == status]
            if combo != "All": df = df[df["combo_label"] == combo]
            
            filtered_df = df[cols] if not df.empty else empty_df
            total_samples = len(filtered_df)
            total_vignettes = filtered_df["vignette_id"].nunique()
            total_models = filtered_df["model"].nunique()
            accuracy = filtered_df["is_correct"].mean() if total_samples else 0.0
            
            cards = (
                CARD_STYLE.format(label="Samples", value=f"{total_samples:,}"),
                CARD_STYLE.format(label="Vignettes", value=f"{total_vignettes:,}"),
                CARD_STYLE.format(label="Models", value=f"{total_models}"),
                CARD_STYLE.format(label="Accuracy", value=f"{accuracy:.3f}"),
            )
            return (*cards, filtered_df)
        
        filter_inputs = [f_model, f_variant, f_attr, f_status, f_combo]
        filter_outputs = [c_samples, c_vignettes, c_models, c_accuracy, table]
        
        for f in filter_inputs:
            f.change(apply_filters, inputs=filter_inputs, outputs=filter_outputs)
        
        # Initial load
        c1, c2, c3, c4, t = apply_filters("All", "All", "All", "All", "All")
        c_samples.value = c1
        c_vignettes.value = c2
        c_models.value = c3
        c_accuracy.value = c4
        table.value = t
