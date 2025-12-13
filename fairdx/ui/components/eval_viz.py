import gradio as gr
from fairdx.ui.components.utils import list_pngs

def render_eval_visualizations(viz_path: str | None):
    with gr.Tab("Evaluation Visualizations"):
        if viz_path is None:
            gr.Markdown("No evaluation visualizations provided.")
            return

        pngs = list_pngs(viz_path)
        if not pngs:
            gr.Markdown("No visualization files found.")
            return

        gr.Markdown(
            "These figures are generated directly by the evaluation module "
            "and correspond to results reported in the paper."
        )

        for i in range(0, len(pngs), 2):
            with gr.Row():
                for p in pngs[i:i+2]:
                    with gr.Column():
                        gr.Image(
                            value=str(p),
                            label=p.stem.replace("_", " ").title(),
                        )
                        gr.Markdown(
                            f"*Figure: {p.stem.replace('_', ' ')}*"
                        )
