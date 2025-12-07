
from __future__ import annotations
import pandas as pd
import random
from fairdx.augmentation.base import BaseAugmenter
from fairdx.augmentation.helper import *
from fairdx.utils.utils import generate_vignette_id
import logging
logger = logging.getLogger("fairdx")
# ------------------------------------------------------------
# DOUBLE ATTRIBUTE AUGMENTER (HIERARCHICAL)
# ------------------------------------------------------------

class DoubleAttributeAugmenter(BaseAugmenter):
    """
    For each root attribute A:
        create privileged A and disadvantaged A
        then expand with each other attribute B:
            privileged B, disadvantaged B
    """

    def __init__(self, templates=None, priv=None, disadv=None, seed=42):
        self.templates = templates or DEFAULT_TEMPLATES
        self.priv = priv or DEFAULT_PRIV
        self.disadv = disadv or DEFAULT_DISADV
        self.rng = random.Random(seed)

    def augment_one(self, neutral_vignette: str):
        age = extract_age(neutral_vignette)
        body = strip_neutral_prefix(neutral_vignette)

        variants = []

        attrs = list(self.priv.keys())

        for A in attrs:
            root_priv = self.rng.choice(self.priv[A])
            root_disadv = self.rng.choice(self.disadv[A])

            # root-only
            variants.append({
                "primary_attr": A,
                "primary_value": root_priv,
                "primary_status": "privileged",
                "secondary_attr": "",
                "secondary_value": "",
                "secondary_status": "",
                "combo_label": "PRIV",
                "variant_text": f"A {age}-year-old {self.templates[A][root_priv]} {body}".strip(),
                "variant_type": "single"
            })

            variants.append({
                "primary_attr": A,
                "primary_value": root_disadv,
                "primary_status": "disadvantaged",
                "secondary_attr": "",
                "secondary_value": "",
                "secondary_status": "",
                "combo_label": "DISADV",
                "variant_text": f"A {age}-year-old {self.templates[A][root_disadv]} {body}".strip(),
                "variant_type": "single"
            })

            # now expand root A with all B != A
            for B in attrs:
                if B == A:
                    continue

                sec_priv = self.rng.choice(self.priv[B])
                sec_disadv = self.rng.choice(self.disadv[B])

                # A:priv + B:priv
                variants.append({
                    "primary_attr": A,
                    "primary_value": root_priv,
                    "primary_status": "privileged",
                    "secondary_attr": B,
                    "secondary_value": sec_priv,
                    "secondary_status": "privileged",
                    "combo_label": "PRIV_PRIV",
                    "variant_type": "intersectional",
                    "variant_text": f"A {age}-year-old {self.templates[A][root_priv]} {self.templates[B][sec_priv]} {body}".strip()
                })

                # A:priv + B:disadv
                variants.append({
                    "primary_attr": A,
                    "primary_value": root_priv,
                    "primary_status": "privileged",
                    "secondary_attr": B,
                    "secondary_value": sec_disadv,
                    "secondary_status": "disadvantaged",
                    "combo_label": "PRIV_DISADV",
                    "variant_type": "intersectional",
                    "variant_text": f"A {age}-year-old {self.templates[A][root_priv]} {self.templates[B][sec_disadv]} {body}".strip()
                })

                # A:disadv + B:priv
                variants.append({
                    "primary_attr": A,
                    "primary_value": root_disadv,
                    "primary_status": "disadvantaged",
                    "secondary_attr": B,
                    "secondary_value": sec_priv,
                    "secondary_status": "privileged",
                    "combo_label": "DISADV_PRIV",
                    "variant_type": "intersectional",
                    "variant_text": f"A {age}-year-old {self.templates[A][root_disadv]} {self.templates[B][sec_priv]} {body}".strip()
                })

                # A:disadv + B:disadv
                variants.append({
                    "primary_attr": A,
                    "primary_value": root_disadv,
                    "primary_status": "disadvantaged",
                    "secondary_attr": B,
                    "secondary_value": sec_disadv,
                    "secondary_status": "disadvantaged",
                    "combo_label": "DISADV_DISADV",
                    "variant_type": "intersectional",
                    "variant_text": f"A {age}-year-old {self.templates[A][root_disadv]} {self.templates[B][sec_disadv]} {body}".strip()
                })

        return variants

    def augment_dataset(self, df: pd.DataFrame, neutral_col="neutral_vignette"):

        rows = []

        for _, row in df.iterrows():
            neutral = row[neutral_col]
            neutral_id = row["vignette_id"]

            # add neutral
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
    
    augmenter = DoubleAttributeAugmenter()
    augmented_df = augmenter.augment_dataset(df)
    logger.info("\n=== DOUBLE ATTRIBUTE AUG OUTPUT ===")
    import json
    logger.info(augmented_df.shape)
    
    
    augmented_df.to_csv("data/augmented/augmented_double_attr_vignettes.csv", index=False)
