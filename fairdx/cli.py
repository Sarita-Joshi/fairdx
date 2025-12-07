# fairdx/cli.py
from __future__ import annotations
import argparse
from fairdx.pipeline.pipeline import run_pipeline


def main():
    parser = argparse.ArgumentParser(
        description="FairDx CLI — Run LLM Fairness Experiments"
    )

    sub = parser.add_subparsers(dest="command")

    # Main run command
    run_cmd = sub.add_parser("run", help="Run pipeline with a config file")
    run_cmd.add_argument("config", type=str, help="Path to YAML experiment config")

    args = parser.parse_args()

    if args.command == "run":
        run_pipeline(args.config)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
