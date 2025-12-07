# fairdx/inference/batch_inference.py

import csv
from multiprocessing import Process
import os
from pathlib import Path
from typing import List
from tqdm import tqdm
from fairdx.inference.registry import get_llm
import pandas as pd
import logging
logger = logging.getLogger("fairdx")

class BatchInference:

    def __init__(self, model_names: List[str], rate_limit: int = 20):
        self.model_names = model_names
        self.models = {m: get_llm(m) for m in model_names}
        self.rate_limit = rate_limit

    def run(self, df, output_root: str, save_combined_path: str = None):
        """
        Sequential inference — ALWAYS per-model dirs:
            <output_root>/<model_name>/results.csv

        If save_combined_path is provided:
            merge all model results -> write combined CSV
        """
        df = df.head(1)
        output_root = Path(output_root)
        output_root.mkdir(parents=True, exist_ok=True)

        per_model_paths = []   # store paths to merge later

        for model_name, model in self.models.items():

            model_dir = output_root / model_name
            model_dir.mkdir(parents=True, exist_ok=True)

            out_path = model_dir / "results.csv"
            write_header = not out_path.exists()

            logger.info(f"\n-> Running {model_name} (sequential)")
            logger.info(f"  saving to {out_path}")

            per_model_paths.append(out_path)

            with open(out_path, "a", newline="", encoding="utf-8") as f:
                writer = csv.writer(f)
                base_cols = list(df.columns)

                if write_header:
                    writer.writerow(base_cols + ["model", "predicted_answer", "full_response"])

                for _, row in tqdm(df.iterrows(), total=len(df), desc=model_name):
                    prompt = model.create_prompt(row["variant_text"], row["options"])
                    result = model.generate(prompt)

                    writer.writerow(
                        list(row.values) + [model_name, result["answer"], result["response"]]
                    )

        # ----------------------------------------------------------
        # Optional: save combined output
        # ----------------------------------------------------------
        if save_combined_path:
            dfs = [pd.read_csv(path) for path in per_model_paths]

            combined = pd.concat(dfs, ignore_index=True)
            Path(save_combined_path).parent.mkdir(parents=True, exist_ok=True)
            combined.to_csv(save_combined_path, index=False)
            
        logger.info("\n inference complete.")
        
    
    def _print_summary(self):
        logger.info("\nMODEL SUMMARY")
        for name, model in self.models.items():
            logger.info(f"- {name}: {model.api_calls} calls, est cost ${model.total_cost:.4f}")

if __name__ == "__main__":
    import pandas as pd

    # Load any augmented file (single or double)
    df = pd.read_csv("data/augmented/augmented_single_attr_vignettes.csv")

    # Choose models
    models = [
        "gemini-2.5-flash",
    ]

    batch = BatchInference(models, rate_limit=20)

    batch.run(
        df,
        save_path="data/results/inference_results.csv"
    )
