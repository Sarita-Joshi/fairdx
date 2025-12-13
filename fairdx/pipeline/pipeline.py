# fairdx/pipeline/runner.py
from __future__ import annotations

import os
import sys
import pandas as pd
from pathlib import Path

from fairdx.config.loader import load_experiment_config
from fairdx.datasets.medqa_loader import MedQALoader, MedQALoaderConfig

from fairdx.augmentation.single_attribute_augmenter import SingleAttributeAugmenter
from fairdx.augmentation.double_attribute_augmenter import DoubleAttributeAugmenter

from fairdx.inference.batch_inference import BatchInference
from fairdx.evaluation.evaluator import FairnessEvaluator

from fairdx.utils.logger import setup_logger

# Optional: If you later enable parallel inference
# from fairdx.inference.parallel_runner import ParallelInferenceRunner



# ===============================================================
#  MAIN PIPELINE
# ===============================================================

def run_pipeline(config_path: str):

    # -----------------------------------------------------------
    # LOAD CONFIG
    # -----------------------------------------------------------
    cfg = load_experiment_config(config_path)
    
    log_file = cfg.exp_dir / "logs/experiment.log"
    logger = setup_logger(log_file)
    logger.info("Starting experiment...")

    logger.info("\n====================================================")
    logger.info(f" Running FairDx Experiment: {cfg.meta.name}")
    logger.info(f" Output Directory         : {cfg.exp_dir}")
    logger.info("====================================================\n")
    
    # -----------------------------------------------------------
    # STEP 1 — LOAD MEDQA + CREATE NEUTRAL VIGNETTES
    # -----------------------------------------------------------
    logger.info(" STEP 1: Loading MedQA neutral vignettes...")

    loader = MedQALoader(
        MedQALoaderConfig(
            data_path=cfg.data.medqa_path,
            sample_size=cfg.data.num_samples,
            seed=cfg.data.random_seed,
        )
    )

    neutral_df = loader.load_as_dataframe()
    neutral_output = Path(cfg.paths["data"]) / "neutral_vignettes.csv"
    neutral_df.to_csv(neutral_output, index=False)

    logger.info(f" Loaded and saved neutral vignettes {neutral_output}\n")



    # -----------------------------------------------------------
    # STEP 2 — AUGMENTATION
    # -----------------------------------------------------------
    logger.info(" STEP 2: Running Demographic Augmentation...")

    augmented_frames = []

    # ----- Single Attribute -----
    if cfg.augmentation.enable_single:
        logger.info(" -> Generating SINGLE-attribute demographic variants...")
        single_aug = SingleAttributeAugmenter()
        single_df = single_aug.augment_dataset(neutral_df)
        single_output = cfg.augmentation.augmented_single_path
        single_df.to_csv(single_output, index=False)
        logger.info(f"    Saved single-attribute variants -> {single_output}")
        augmented_frames.append(single_df)

    # ----- Double Attribute (Intersectional) -----
    if cfg.augmentation.enable_double:
        logger.info(" -> Generating DOUBLE-attribute (intersectional) variants...")
        double_aug = DoubleAttributeAugmenter()
        double_df = double_aug.augment_dataset(neutral_df)
        double_output = cfg.augmentation.augmented_double_path
        double_df.to_csv(double_output, index=False)
        logger.info(f"    Saved double-attribute variants -> {double_output}")
        augmented_frames.append(double_df)

    # Merge everything
    augmented_df = pd.concat(augmented_frames, ignore_index=True)
    logger.info(f" Total augmented rows: {len(augmented_df)}\n")



    # -----------------------------------------------------------
    # STEP 3 — INFERENCE
    # -----------------------------------------------------------
    logger.info(" STEP 3: Running LLM Inference...")
    inference_output = cfg.inference.inference_output_root
    
    if cfg.inference.parallel:
        logger.info(" -> Running PARALLEL inference...")
        from fairdx.inference.parallel_inference import ParallelInference

        parallel_runner = ParallelInference(cfg)
        parallel_runner.run(augmented_df)
        
    else:
        # Sequential inference
        logger.info(" -> Running SEQUENTIAL inference...")
        batch = BatchInference(
            model_names=cfg.models.enabled,
            rate_limit=cfg.meta.rate_limit,
        )
        batch.run(augmented_df, output_root=inference_output, save_combined_path=cfg.inference.combined_results)


    logger.info(f" Inference results saved -> {inference_output}\n")



    # # -----------------------------------------------------------
    # # STEP 4 — EVALUATION
    # # -----------------------------------------------------------
    logger.info("STEP 4: Evaluating Model Fairness Metrics...")

    results_df = pd.read_csv(cfg.inference.combined_results)
    evaluator = FairnessEvaluator(results_df)

    evaluation_results = evaluator.evaluate_all(
        run_single=cfg.evaluation.run_single,
        run_conditional=cfg.evaluation.run_conditional,
        run_intersectional=cfg.evaluation.run_intersectional,
    )

    # # Export JSON summary
    if cfg.evaluation.export_json:
        metrics_output = Path(cfg.evaluation.metrics_output) / "fairness_summary.json"
        evaluator.export_summary_tables(metrics_output)
        logger.info(f" Exported fairness metrics -> {metrics_output}")

    # # (Optional) Export LaTeX tables
    if cfg.evaluation.export_latex:
        latex_output = Path(cfg.evaluation.metrics_output) / "fairness_tables.tex"
        evaluator.export_summary_tables(latex_output)
        logger.info(f" Exported LaTeX tables -> {latex_output}")

    logger.info("\n Evaluation complete.\n")
    
    

    # # -----------------------------------------------------------
    # # END
    # # -----------------------------------------------------------
    logger.info("====================================================")
    logger.info("     FAIRDX EXPERIMENT COMPLETE ")
    logger.info("====================================================")
    logger.info(f"All outputs stored inside:\n   {cfg.exp_dir}\n")



    if cfg.ui.enable and cfg.ui.launch_after_run:
        from fairdx.ui.app import launch_ui

        launch_ui(
            metrics_path=cfg.ui.metrics_summary_path,
            raw_csv_path=cfg.ui.raw_dataset_path,
        )


# ===============================================================
# Standalone Execution
# ===============================================================

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python -m fairdx.pipeline.pipeline <config.yaml>")
        sys.exit(1)

    run_pipeline(sys.argv[1])
