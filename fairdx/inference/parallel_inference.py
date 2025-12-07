# fairdx/inference/parallel_runner.py
from __future__ import annotations
import os
from multiprocessing import Process
from pathlib import Path
import pandas as pd
import logging
logger = logging.getLogger("fairdx")

from fairdx.inference.batch_inference import BatchInference


class ParallelInference:
    """
    One process per model.
    Each model gets its own output CSV.
    """

    def __init__(self, cfg):
        self.cfg = cfg   # full ExperimentConfig

    # ----------------------------------------------------------
    def _run_single_model(self, model_name: str, df_path: str, results_root: str):
        """
        Worker process for a single model.
        """
        df = pd.read_csv(df_path)

        # model-specific directory
        model_dir = Path(results_root) / model_name
        model_dir.mkdir(parents=True, exist_ok=True)

        out_path = model_dir / "results.csv"

        logger.info(f"[{model_name}] -> saving to {out_path}")

        batch = BatchInference([model_name], rate_limit=self.cfg.meta.rate_limit)
        batch.run(df, output_root=model_dir)

    # ----------------------------------------------------------
    def run(self, df: pd.DataFrame, save_combined_path: str = None):
        """
        Parallel inference — one process per model.
        After all processes finish, optionally write combined output.
        """

        results_root = Path(self.cfg.paths["results"])
        results_root.mkdir(parents=True, exist_ok=True)

        df_temp = results_root / "INPUT_FOR_PARALLEL.csv"
        df.to_csv(df_temp, index=False)

        procs = []

        logger.info("\nLaunching parallel inference (1 process per model)...\n")

        for model_name in self.cfg.models.enabled:
            p = Process(
                target=self._run_single_model,
                args=(model_name, str(df_temp), str(results_root)),
            )
            p.start()
            procs.append(p)

        # Wait for all worker processes
        for p in procs:
            p.join()

        logger.info("\n All parallel jobs finished.\n")

        # ----------------------------------------------------------
        # Optional: combine all model outputs into one file
        # ----------------------------------------------------------
        if save_combined_path:
            logger.info(f"-> Combining per-model outputs -> {save_combined_path}")

            dfs = []
            for model_name in self.cfg.models.enabled:
                path = results_root / model_name / "results.csv"
                if path.exists():
                    dfs.append(pd.read_csv(path))
                else:
                    logger.info(f"Missing output for model: {model_name}")

            combined = pd.concat(dfs, ignore_index=True)

            Path(save_combined_path).parent.mkdir(parents=True, exist_ok=True)
            combined.to_csv(save_combined_path, index=False)

            logger.info(f" Combined results written -> {save_combined_path}\n")
