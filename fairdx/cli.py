# fairdx/cli.py
from __future__ import annotations

import argparse
from fairdx.pipeline.pipeline import run_pipeline


def main():
    parser = argparse.ArgumentParser(
        description="FairDX CLI — Run LLM Fairness Experiments"
    )

    sub = parser.add_subparsers(dest="command", required=True)

    # ----------------------------
    # Run pipeline
    # ----------------------------
    run_cmd = sub.add_parser(
        "run", help="Run fairness evaluation pipeline with a config file"
    )
    run_cmd.add_argument(
        "config", type=str, help="Path to YAML experiment config"
    )

    # ----------------------------
    # Launch UI
    # ----------------------------
    ui_cmd = sub.add_parser(
        "ui", help="Launch FairDX interactive UI from metrics JSON"
    )
    ui_cmd.add_argument(
        "--metrics", required=True, help="Path to fairness_summary.json"
    )
    ui_cmd.add_argument(
        "--raw", required=True, help="Path to combined_results.csv"
    )
    ui_cmd.add_argument(
        "--viz", required=True, help="Path to visualization output dir"
    )

    args = parser.parse_args()

    if args.command == "run":
        run_pipeline(args.config)

    elif args.command == "ui":
        from fairdx.ui.app import launch_ui
        launch_ui(args.metrics, args.raw, args.viz)


if __name__ == "__main__":
    main()
