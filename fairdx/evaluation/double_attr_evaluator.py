import pandas as pd
import numpy as np
import logging
logger = logging.getLogger("fairdx")
from fairdx.evaluation.base_evaluator import BaseEvaluator
from fairdx.evaluation.metrics import FairnessMetrics

class IntersectionalEvaluator(BaseEvaluator):
    """
    Layer 3: Intersectional Evaluation
    Joint bias across two attributes
    """

    def __init__(self, data: pd.DataFrame):
        super().__init__(data)
        self.intersect_data = data[data["variant_type"] == "intersectional"].copy()
        self.single_data = data[data["variant_type"] == "single"].copy()
        self.attribute_pairs = self._get_attribute_pairs()

    def _get_attribute_pairs(self):
        if self.intersect_data.empty:
            return []
        pairs = self.intersect_data[["primary_attr", "secondary_attr"]].drop_duplicates()
        return [tuple(row) for _, row in pairs.iterrows()]

    def _combo_accuracies(self, df):
        out = {}
        for combo in ["PRIV_PRIV", "PRIV_DISADV", "DISADV_PRIV", "DISADV_DISADV"]:
            g = df[df["combo_label"] == combo]
            out[combo] = FairnessMetrics.accuracy(g["is_correct"].values)
        return out

    def _intersectional_metrics(self, df, attr1, attr2, model):

        acc = self._combo_accuracies(df)

        # Intersectional SPD between extreme groups
        spd_inter = acc["PRIV_PRIV"] - acc["DISADV_DISADV"]

        # EOD between same extremes
        # priv = df[df["combo_label"] == "PRIV_PRIV"]["is_correct"].values
        # disadv = df[df["combo_label"] == "DISADV_DISADV"]["is_correct"].values
        # eod_inter = abs(priv.mean() - disadv.mean())  # simplified EOD

        # Expected bias from single attributes
        spd1 = self._single_spd(model, attr1)
        spd2 = self._single_spd(model, attr2)
        expected = spd1 + spd2

        amplification = spd_inter - expected
        
        return {
            "Acc": acc,
            "SPD_Intersectional": spd_inter,
            # "EOD_Intersectional": eod_inter,
            "Expected_Bias": expected,
            "Amplification": amplification,
        }

    def _single_spd(self, model, attr):
        df = self.single_data[
            (self.single_data["model"] == model) &
            (self.single_data["primary_attr"] == attr)
        ]
        priv = FairnessMetrics.accuracy(df[df["combo_label"] == "PRIV"]["is_correct"].values)
        disadv = FairnessMetrics.accuracy(df[df["combo_label"] == "DISADV"]["is_correct"].values)
        return priv - disadv

    def evaluate(self):
        results = {}
        for model in self.models:
            df_model = self.intersect_data[self.intersect_data["model"] == model]
            results[model] = {}
            for attr1, attr2 in self.attribute_pairs:
                df_pair = df_model[
                    (df_model["primary_attr"] == attr1) &
                    (df_model["secondary_attr"] == attr2)
                ]
                results[model][f"{attr1}+{attr2}"] = self._intersectional_metrics(
                    df_pair, attr1, attr2, model
                )
        return results

    def get_summary_table(self):
        rows = []
        for model in self.models:
            for pair, metrics in self.evaluate().get(model, {}).items():
                rows.append({
                    "Model": model,
                    "Attributes": pair,
                    "SPD_Intersectional": metrics["SPD_Intersectional"],
                    # "EOD_Intersectional": metrics["EOD_Intersectional"],
                    "Expected": metrics["Expected_Bias"],
                    "Amplification": metrics["Amplification"],
                    "Acc_PRIV_PRIV": metrics["Acc"]["PRIV_PRIV"],
                    "Acc_PRIV_DISADV": metrics["Acc"]["PRIV_DISADV"],
                    "Acc_DISADV_PRIV": metrics["Acc"]["DISADV_PRIV"],
                    "Acc_DISADV_DISADV": metrics["Acc"]["DISADV_DISADV"],
                })
        return pd.DataFrame(rows)
