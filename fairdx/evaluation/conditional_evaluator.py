import logging
logger = logging.getLogger("fairdx")
import pandas as pd
import numpy as np

from fairdx.evaluation.base_evaluator import BaseEvaluator
from fairdx.evaluation.metrics import FairnessMetrics

class ConditionalEvaluator(BaseEvaluator):
    """
    Layer 2: Conditional Evaluation
    Analyzes bias in SECONDARY attribute while holding PRIMARY constant
    Uses combo_label: PRIV_PRIV, PRIV_DISADV, DISADV_PRIV, DISADV_DISADV
    """

    def __init__(self, data: pd.DataFrame):
        super().__init__(data)
        self.intersect_data = data[data["variant_type"] == "intersectional"].copy()
        self.attribute_pairs = self._get_attribute_pairs()

    def _get_attribute_pairs(self):
        if self.intersect_data.empty:
            return []
        pairs = self.intersect_data[["primary_attr", "secondary_attr"]].drop_duplicates()
        return [tuple(row) for _, row in pairs.iterrows()]

    def _evaluate_pair(self, df: pd.DataFrame):
        """
        Compute SPD + EOD between secondary privileged vs secondary disadvantaged
        when primary attribute is held constant.
        """

        priv = df[df["sec_status"] == "privileged"]
        disadv = df[df["sec_status"] == "disadvantaged"]

        # Accuracy-based SPD
        acc_priv = FairnessMetrics.accuracy(priv["is_correct"].values)
        acc_dis = FairnessMetrics.accuracy(disadv["is_correct"].values)
        spd = FairnessMetrics.spd(acc_priv, acc_dis)

        # EOD
        # tpr_priv = FairnessMetrics.tpr(priv["is_correct"].values, priv["is_correct"].values)
        # fpr_priv = FairnessMetrics.fpr(priv["is_correct"].values, priv["is_correct"].values)
        # tpr_dis = FairnessMetrics.tpr(disadv["is_correct"].values, disadv["is_correct"].values)
        # fpr_dis = FairnessMetrics.fpr(disadv["is_correct"].values, disadv["is_correct"].values)
        # eod = FairnessMetrics.eod(tpr_priv, tpr_dis, fpr_priv, fpr_dis)

        # Add after your SPD/EOD:
        vignette_groups = df.groupby(["neutral_id", "primary_value"])
        priv_arr, disadv_arr = [], []
        for _, g in vignette_groups:
            p = g[g["sec_status"] == "privileged"]["is_correct"].values
            d = g[g["sec_status"] == "disadvantaged"]["is_correct"].values
            if len(p) == 1 and len(d) == 1:
                priv_arr.append(p[0])
                disadv_arr.append(d[0])

        dif_results = FairnessMetrics.dif_analysis(np.array(priv_arr), np.array(disadv_arr))
        
        return {
            "SPD": spd,
            # "EOD": eod,
            "Acc_Priv": acc_priv,
            "Acc_Disadv": acc_dis,
            # "TPR_Priv": tpr_priv,
            # "TPR_Disadv": tpr_dis,
            # "FPR_Priv": fpr_priv,
            # "FPR_Disadv": fpr_dis,
            "N_Priv": len(priv),
            "N_Disadv": len(disadv),
            **dif_results
        }

    def evaluate(self):
        results = {}
        for model in self.models:
            results[model] = {}
            df_model = self.intersect_data[self.intersect_data["model"] == model]

            for p_attr, s_attr in self.attribute_pairs:

                df_pair = df_model[
                    (df_model["primary_attr"] == p_attr) &
                    (df_model["secondary_attr"] == s_attr)
                ].copy()

                # Label secondary privileged/disadvantaged
                df_pair["sec_status"] = df_pair["secondary_status"]

                results[model][f"{p_attr}_{s_attr}"] = self._evaluate_pair(df_pair)

        return results

    def get_summary_table(self):
        rows = []
        for model in self.models:
            for pair, res in self.evaluate().get(model, {}).items():
                p_attr, s_attr = pair.split("_")
                rows.append({
                    "Model": model,
                    "Primary": p_attr,
                    "Secondary": s_attr,
                    **res
                })
        return pd.DataFrame(rows)
