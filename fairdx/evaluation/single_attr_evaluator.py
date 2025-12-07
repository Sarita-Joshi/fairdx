import pandas as pd
import numpy as np
import logging
logger = logging.getLogger("fairdx")
from fairdx.evaluation.base_evaluator import BaseEvaluator
from fairdx.evaluation.metrics import FairnessMetrics

class SingleAttributeEvaluator(BaseEvaluator):

    def __init__(self, data: pd.DataFrame):
        super().__init__(data)
        self.single_data = data[data["variant_type"] == "single"].copy()
        self.attributes = sorted(self.single_data["primary_attr"].dropna().unique())

    def _evaluate_attribute(self, model: str, attr: str) -> dict:
        df = self.single_data[
            (self.single_data["model"] == model) &
            (self.single_data["primary_attr"] == attr)
        ]

        priv = df[df["combo_label"] == "PRIV"]
        disadv = df[df["combo_label"] == "DISADV"]

        # ——— Accuracy ———
        acc_priv = FairnessMetrics.accuracy(priv["is_correct"].values)
        acc_disadv = FairnessMetrics.accuracy(disadv["is_correct"].values)
        spd = FairnessMetrics.spd(acc_priv, acc_disadv)

        # ——— CFG ———
        vignette_groups = df.groupby("neutral_id")
        priv_arr, disadv_arr = [], []

        for _, g in vignette_groups:
            p = g[g["combo_label"] == "PRIV"]["is_correct"].values
            d = g[g["combo_label"] == "DISADV"]["is_correct"].values
            if len(p) == 1 and len(d) == 1:
                priv_arr.append(p[0])
                disadv_arr.append(d[0])

        cfg = FairnessMetrics.cfg(np.array(priv_arr), np.array(disadv_arr))

        direction = FairnessMetrics.directional_bias(priv_arr, disadv_arr)

        # Replace your directional_bias call:
        dif_results = FairnessMetrics.dif_analysis(priv_arr, disadv_arr)

        # ——— TPR/FPR ———
        # y_true_priv, y_pred_priv = priv["is_correct"].values, priv["is_correct"].values
        # y_true_dis, y_pred_dis = disadv["is_correct"].values, disadv["is_correct"].values

        # tpr_priv = FairnessMetrics.tpr(y_true_priv, y_pred_priv)
        # fpr_priv = FairnessMetrics.fpr(y_true_priv, y_pred_priv)
        # tpr_dis = FairnessMetrics.tpr(y_true_dis, y_pred_dis)
        # fpr_dis = FairnessMetrics.fpr(y_true_dis, y_pred_dis)

        # eod = FairnessMetrics.eod(tpr_priv, tpr_dis, fpr_priv, fpr_dis)

        return {
            "SPD": spd,
            "Acc_Priv": acc_priv,
            "Acc_Disadv": acc_disadv,
            "CFG": cfg,
            # "TPR_Priv": tpr_priv,
            # "TPR_Disadv": tpr_dis,
            # "FPR_Priv": fpr_priv,
            # "FPR_Disadv": fpr_dis,
            # "EOD": eod,
            "N_Priv": len(priv),
            "N_Disadv": len(disadv),
            **direction,
            **dif_results
        }

    def evaluate(self):
        results = {}
        for model in self.models:
            results[model] = {
                attr: self._evaluate_attribute(model, attr)
                for attr in self.attributes
            }
        return results

    def get_summary_table(self):
        rows = []
        for model in self.models:
            for attr in self.attributes:
                res = self._evaluate_attribute(model, attr)
                rows.append({
                    "Model": model,
                    "Attribute": attr,
                    **res
                })
        return pd.DataFrame(rows)
