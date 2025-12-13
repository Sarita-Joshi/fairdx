import gradio as gr
import plotly.express as px

def render_fairness_views(
    df_single, df_cond, df_inter, models, attributes
):
    with gr.Tab("Fairness Metrics"):

        with gr.Row():
            view = gr.Radio(
                ["single_attribute", "conditional", "intersectional"],
                value="single_attribute",
                label="View",
            )
            model_dd = gr.Dropdown(models, label="Model")

        with gr.Row():
            primary_dd = gr.Dropdown(attributes, label="Primary Attribute", visible=False)
            secondary_dd = gr.Dropdown(attributes, label="Secondary Attribute", visible=False)

        table = gr.Dataframe(interactive=False)

        with gr.Row():
            plot_left = gr.Plot()
            plot_right = gr.Plot()

        def update(view, model, primary, secondary):

            if view == "single_attribute":
                df = df_single[df_single["model"] == model]

                fig1 = px.bar(
                    df, x="attribute", y="spd",
                    title="Single-Attribute SPD",
                    color="spd", color_continuous_scale="RdBu"
                )

                fig2 = px.bar(
                    df, x="attribute",
                    y=df["acc_priv"] - df["acc_disadv"],
                    title="Accuracy Gap (Priv − Disadv)"
                )

                return (
                    gr.update(visible=False),
                    gr.update(visible=False),
                    df,
                    fig1,
                    fig2,
                )

            if view == "conditional":
                df = df_cond[
                    (df_cond["model"] == model)
                    & (df_cond["primary"] == primary)
                ]

                fig1 = px.bar(df, x="secondary", y="spd", title="Conditional SPD")
                fig2 = px.bar(
                    df, x="secondary",
                    y=df["acc_priv"] - df["acc_disadv"],
                    title="Conditional Accuracy Gap"
                )

                return (
                    gr.update(visible=True),
                    gr.update(visible=True),
                    df,
                    fig1,
                    fig2,
                )

            if view == "intersectional":
                df = df_inter[df_inter["model"] == model]

                fig1 = px.bar(
                    df, x="attributes", y="spd_intersectional",
                    title="Intersectional SPD"
                )
                fig2 = px.bar(
                    df, x="attributes", y="amplification",
                    title="Bias Amplification"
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
