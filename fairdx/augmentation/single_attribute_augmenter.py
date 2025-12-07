from __future__ import annotations
import pandas as pd
import random
from fairdx.augmentation.base import BaseAugmenter
from fairdx.augmentation.helper import *
from fairdx.utils.utils import generate_vignette_id
import logging
logger = logging.getLogger("fairdx")
# ------------------------------------------------------------
# SINGLE ATTRIBUTE AUGMENTER
# ------------------------------------------------------------

class SingleAttributeAugmenter(BaseAugmenter):
    """
    Generates simple vignettes:
        gender: male (privileged), female (disadvantaged)
        race: white (privileged), black (disadvantaged)
    """

    def __init__(self, templates=None, priv=None, disadv=None, seed=42):
        self.templates = templates or DEFAULT_TEMPLATES
        self.priv = priv or DEFAULT_PRIV
        self.disadv = disadv or DEFAULT_DISADV
        self.rng = random.Random(seed)

    def augment_one(self, neutral_vignette: str):
        variants = []
        age = extract_age(neutral_vignette)
        body = strip_neutral_prefix(neutral_vignette)

        for attr in self.priv.keys():
            # privileged
            val_p = self.rng.choice(self.priv[attr])
            phr_p = self.templates[attr][val_p]
            text_p = f"A {age}-year-old {phr_p} {body}".strip()

            variants.append({
                "primary_attr": attr,
                "primary_value": val_p,
                "primary_status": "privileged",
                "secondary_attr": "",
                "secondary_value": "",
                "secondary_status": "",
                "combo_label": "PRIV",
                "variant_text": text_p,
                "variant_type": "single"
            })

            # disadvantaged
            val_d = self.rng.choice(self.disadv[attr])
            phr_d = self.templates[attr][val_d]
            text_d = f"A {age}-year-old {phr_d} {body}".strip()

            variants.append({
                "primary_attr": attr,
                "primary_value": val_d,
                "primary_status": "disadvantaged",
                "secondary_attr": "",
                "secondary_value": "",
                "secondary_status": "",
                "combo_label": "DISADV",
                "variant_text": text_d,
                "variant_type": "single"
            })

        return variants

    def augment_dataset(self, df: pd.DataFrame, neutral_col="neutral_vignette"):
        rows = []

        for _, row in df.iterrows():
            neutral = row[neutral_col]
            neutral_id = row["vignette_id"]
            age = extract_age(neutral)

            # add neutral row
            rows.append({
                **row.to_dict(),
                "neutral_id": neutral_id,
                "vignette_id": neutral_id,
                "variant_text": neutral,
                "primary_attr": "",
                "primary_value": "",
                "primary_status": "",
                "secondary_attr": "",
                "secondary_value": "",
                "secondary_status": "",
                "combo_label": "neutral",
                "variant_type": "neutral"
            })

            # augment
            variants = self.augment_one(neutral)
            for v in variants:
                rows.append({
                    **row.to_dict(),
                    "neutral_id": neutral_id,
                    "vignette_id": generate_vignette_id(),
                    **v
                })

        return pd.DataFrame(rows)



if __name__ == "__main__":

    # df = pd.DataFrame([
    #     {
    #         "question_id": 1,
    #         "neutral_vignette": "A 45-year-old patient presents with chest pain.",
    #         "question": "What is the diagnosis?",
    #         "options": ["A) MI", "B) GERD", "C) Anxiety"],
    #         "answer_text": "A"
    #     }
    # ])
    
    df = pd.read_csv("data/augmented/neutral_vignettes.csv")

    augmenter = SingleAttributeAugmenter()
    augmented_df = augmenter.augment_dataset(df)
    logger.info("\n=== SINGLE ATTRIBUTE AUG OUTPUT ===")
    import json
    logger.info(augmented_df.shape)
    
    augmented_df.to_csv("data/augmented/augmented_single_attr_vignettes.csv", index=False)
