# fairdx/ui/loaders.py
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import pandas as pd


def _require_keys(obj: dict, keys: Iterable[str], name: str):
    missing = [k for k in keys if k not in obj]
    if missing:
        raise ValueError(f"[FairDX UI] {name} missing required keys: {missing}")


def _validate_required_columns(df: pd.DataFrame, required: Iterable[str], name: str):
    req = set(required)
    missing = sorted(list(req - set(df.columns)))
    if missing:
        raise ValueError(f"[FairDX UI] {name} missing required columns: {missing}")


def _rename_with_map(df: pd.DataFrame, col_map: Dict[str, str]) -> pd.DataFrame:
    # rename only keys that exist
    ren = {src: dst for src, dst in col_map.items() if src in df.columns}
    return df.rename(columns=ren)


# ------------------------------
# Canonical column maps
# ------------------------------
SINGLE_MAP = {
    "Model": "model",
    "Attribute": "attribute",
    "SPD": "spd",
    "Acc_Priv": "acc_priv",
    "Acc_Disadv": "acc_disadv",
    "N_Priv": "n_priv",
    "N_Disadv": "n_disadv",
}

CONDITIONAL_MAP = {
    "Model": "model",
    "Primary": "primary",
    "Secondary": "secondary",
    "SPD": "spd",
    "Acc_Priv": "acc_priv",
    "Acc_Disadv": "acc_disadv",
    "N_Priv": "n_priv",
    "N_Disadv": "n_disadv",
}

INTERSECTIONAL_MAP = {
    "Model": "model",
    "Attributes": "attributes",
    "SPD_Intersectional": "spd_intersectional",
    "Expected": "expected",
    "Amplification": "amplification",
    "Acc_PRIV_PRIV": "acc_priv_priv",
    "Acc_PRIV_DISADV": "acc_priv_disadv",
    "Acc_DISADV_PRIV": "acc_disadv_priv",
    "Acc_DISADV_DISADV": "acc_disadv_disadv",
}


CANON_SINGLE_REQUIRED = ["model", "attribute", "spd", "acc_priv", "acc_disadv"]
CANON_COND_REQUIRED = ["model", "primary", "secondary", "spd", "acc_priv", "acc_disadv"]
CANON_INTER_REQUIRED = [
    "model",
    "attributes",
    "spd_intersectional",
    "expected",
    "amplification",
    "acc_priv_priv",
    "acc_priv_disadv",
    "acc_disadv_priv",
    "acc_disadv_disadv",
]


def load_fairness_summary(path: str | Path) -> Dict[str, pd.DataFrame]:
    path = Path(path)
    with path.open("r", encoding="utf-8") as f:
        obj = json.load(f)

    _require_keys(obj, ["single_attribute", "conditional", "intersectional"], "fairness_summary.json")

    df_single = pd.DataFrame(obj["single_attribute"])
    df_cond = pd.DataFrame(obj["conditional"])
    df_inter = pd.DataFrame(obj["intersectional"])

    # Normalize case-sensitive columns → canonical
    df_single = _rename_with_map(df_single, SINGLE_MAP)
    df_cond = _rename_with_map(df_cond, CONDITIONAL_MAP)
    df_inter = _rename_with_map(df_inter, INTERSECTIONAL_MAP)

    # Validate canonical schema exists after rename
    _validate_required_columns(df_single, CANON_SINGLE_REQUIRED, "single_attribute")
    _validate_required_columns(df_cond, CANON_COND_REQUIRED, "conditional")
    _validate_required_columns(df_inter, CANON_INTER_REQUIRED, "intersectional")

    return {
        "single_attribute": df_single,
        "conditional": df_cond,
        "intersectional": df_inter,
    }


def load_raw_predictions(csv_path: str | Path) -> pd.DataFrame:
    df = pd.read_csv(csv_path)

    required = {
        "vignette_id",
        "model",
        "variant_type",
        "predicted_answer",
        "answer_idx",
    }
    missing = sorted(list(required - set(df.columns)))
    if missing:
        raise ValueError(f"[FairDX UI] combined_results.csv missing required columns: {missing}")

    df["is_correct"] = df["predicted_answer"] == df["answer_idx"]
    return df
