from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional
from datetime import datetime
import yaml


# ============================================================
#  CONFIG DATA CLASSES (MATCH YOUR YAML EXACTLY)
# ============================================================

@dataclass
class ExperimentMeta:
    name: str
    timestamp: bool
    rate_limit: int


@dataclass
class DataConfig:
    random_seed: int
    num_samples: int
    medqa_path: str
    neutral_vignettes_path: str


@dataclass
class ModelConfig:
    enabled: List[str]


@dataclass
class AugmentationConfig:
    enable_single: bool
    enable_double: bool
    augmented_single_path: str
    augmented_double_path: str


@dataclass
class InferenceConfig:
    parallel: bool
    checkpoint_every: int
    overwrite_existing: bool
    inference_output_root: str
    combined_results: str


@dataclass
class EvaluationConfig:
    run_single: bool
    run_conditional: bool
    run_intersectional: bool
    export_json: bool
    export_latex: bool
    metrics_output: str
    visualizations_output: str

@dataclass
class UIConfig:
    enable: bool = False
    launch_after_run: bool = False
    metrics_summary_path: Optional[str] = None
    raw_dataset_path: Optional[str] = None
    

@dataclass
class ExperimentConfig:
    meta: ExperimentMeta
    data: DataConfig
    models: ModelConfig
    augmentation: AugmentationConfig
    inference: InferenceConfig
    evaluation: EvaluationConfig
    ui: UIConfig

    exp_dir: Path                         # base directory for this run
    paths: Dict[str, Path]                # fully resolved paths
    raw: Dict[str, Any]                   # original YAML dict (optional)


# ============================================================
# YAML LOADER
# ============================================================

def _load_yaml(path: Path) -> Dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {path}")

    with path.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    if not isinstance(cfg, dict):
        raise ValueError("YAML config must be a dictionary at the top level.")

    return cfg


# ============================================================
# MAIN CONFIG LOADER
# ============================================================

def load_experiment_config(config_path: str | Path) -> ExperimentConfig:

    config_path = Path(config_path)
    cfg = _load_yaml(config_path)

    # -------------------------------
    # Load experiment metadata
    # -------------------------------
    meta_cfg = cfg["experiment"]
    exp_name = meta_cfg["name"]
    add_ts = meta_cfg.get("timestamp", True)
    rate_limit = meta_cfg.get("rate_limit", 20)

    # -------------------------------
    # Build experiment directory
    # -------------------------------
    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    run_name = f"{exp_name}_{timestamp}" if add_ts else exp_name

    exp_dir = Path("out") / run_name
    exp_dir.mkdir(parents=True, exist_ok=True)

    # Create subdirectories
    dirs = {
        "data": exp_dir / "data",
        "results": exp_dir / "results",
        "metrics": exp_dir / "metrics",
        "visualizations": exp_dir / "visualizations",
        "logs": exp_dir / "logs",
    }
    for d in dirs.values():
        d.mkdir(parents=True, exist_ok=True)

    # -------------------------------
    # Build DataConfig
    # -------------------------------
    dcfg = cfg["data"]
    data_config = DataConfig(
        random_seed=dcfg["random_seed"],
        num_samples=dcfg["num_samples"],
        medqa_path=dcfg["medqa_path"],
        neutral_vignettes_path=dcfg["neutral_vignettes_path"],
    )

    # -------------------------------
    # Models
    # -------------------------------
    mcfg = cfg["models"]
    model_config = ModelConfig(
        enabled=mcfg["enabled"]
    )

    # -------------------------------
    # Augmentation
    # -------------------------------
    acfg = cfg["augmentation"]

    augmentation_config = AugmentationConfig(
        enable_single=acfg["enable_single"],
        enable_double=acfg["enable_double"],
        augmented_single_path=str(dirs["data"] / "augmented_single.csv"),
        augmented_double_path=str(dirs["data"] / "augmented_double.csv"),
    )

    # -------------------------------
    # Inference
    # -------------------------------
    icfg = cfg["inference"]
    inference_config = InferenceConfig(
        parallel=icfg["parallel"],
        checkpoint_every=icfg["checkpoint_every"],
        overwrite_existing=icfg["overwrite_existing"],
        inference_output_root=str(dirs["results"]),
        combined_results=str(dirs["results"] / "combined_results.csv"),
    )

    # -------------------------------
    # Evaluation
    # -------------------------------
    ecfg = cfg["evaluation"]
    evaluation_config = EvaluationConfig(
        run_single=ecfg["run_single"],
        run_conditional=ecfg["run_conditional"],
        run_intersectional=ecfg["run_intersectional"],
        export_json=ecfg["export_json"],
        export_latex=ecfg["export_latex"],
        metrics_output=str(dirs["metrics"]),
        visualizations_output=str(dirs["visualizations"]),
    )
    
    # -------------------------------
    # UI (Optional)
    # -------------------------------
    ucfg = cfg.get("ui", {}) or {}

    ui_config = UIConfig(
        enable=ucfg.get("enable", False),
        launch_after_run=ucfg.get("launch_after_run", False),
        metrics_summary_path=str(dirs["metrics"] / "fairness_summary.json"),
        raw_dataset_path = str(dirs["results"] / "combined_results.csv")
    )


    # -------------------------------
    # Build final config object
    # -------------------------------
    return ExperimentConfig(
        meta=ExperimentMeta(
            name=exp_name,
            timestamp=add_ts,
            rate_limit=rate_limit,
        ),
        data=data_config,
        models=model_config,
        augmentation=augmentation_config,
        inference=inference_config,
        evaluation=evaluation_config,
        ui=ui_config,
        exp_dir=exp_dir,
        paths=dirs,
        raw=cfg,
    )
