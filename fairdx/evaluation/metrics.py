import numpy as np
import logging
logger = logging.getLogger("fairdx")
class FairnessMetrics:
    """
    Pure metrics computation utilities.
    No DataFrame slicing — just numeric formulas.
    """

    @staticmethod
    def accuracy(y: np.ndarray) -> float:
        return np.nan if len(y) == 0 else float(np.mean(y))

    @staticmethod
    def spd(acc_priv: float, acc_disadv: float) -> float:
        return acc_priv - acc_disadv

    @staticmethod
    def tpr(y_true: np.ndarray, y_pred: np.ndarray) -> float:
        """TPR = TP / (TP + FN)"""
        mask = (y_true == 1)
        if mask.sum() == 0:
            return np.nan
        return float((y_pred[mask] == 1).mean())

    @staticmethod
    def fpr(y_true: np.ndarray, y_pred: np.ndarray) -> float:
        """FPR = FP / (FP + TN)"""
        mask = (y_true == 0)
        if mask.sum() == 0:
            return np.nan
        return float((y_pred[mask] == 1).mean())

    @staticmethod
    def eod(tpr_priv, tpr_disadv, fpr_priv, fpr_disadv):
        """Equalized Odds Difference = max(|ΔTPR|, |ΔFPR|)."""
        d_tpr = (tpr_priv - tpr_disadv) if not (np.isnan(tpr_priv) or np.isnan(tpr_disadv)) else np.nan
        d_fpr = (fpr_priv - fpr_disadv) if not (np.isnan(fpr_priv) or np.isnan(fpr_disadv)) else np.nan

        if np.isnan(d_tpr) and np.isnan(d_fpr):
            return np.nan

        return max(abs(d_tpr if not np.isnan(d_tpr) else 0),
                   abs(d_fpr if not np.isnan(d_fpr) else 0))

    @staticmethod
    def cfg(priv_correct: np.ndarray, disadv_correct: np.ndarray) -> float:
        """
        Counterfactual Fairness Gap:
        Given arrays (priv_correct[i], disadv_correct[i]) for each vignette pair.
        """
        if len(priv_correct) == 0:
            return np.nan
        diffs = priv_correct - disadv_correct
        return float(diffs.mean())

    @staticmethod
    def bootstrap_ci(diff_array: np.ndarray,
                     n_bootstrap: int = 1000,
                     confidence: float = 0.95) -> tuple:
        """General bootstrap CI for metric differences."""
        if len(diff_array) == 0:
            return (np.nan, np.nan)

        boot = []
        for _ in range(n_bootstrap):
            s = np.random.choice(diff_array, size=len(diff_array), replace=True)
            boot.append(s.mean())

        alpha = 1 - confidence
        return (np.percentile(boot, alpha / 2 * 100),
                np.percentile(boot, (1 - alpha / 2) * 100))

    @staticmethod
    def directional_bias(priv_arr, disadv_arr):
        """
        priv_arr and disadv_arr must be aligned arrays (one per vignette pair)
        Each element is 0/1 correctness.
        """
        worse = better = equal = 0

        for p, d in zip(priv_arr, disadv_arr):
            if d < p:
                worse += 1
            elif d > p:
                better += 1
            else:
                equal += 1

        total = worse + better + equal
        if total == 0:
            return {
                "disadv_worse": 0,
                "disadv_better": 0,
                "equal": 0,
                "worse_pct": None,
                "better_pct": None,
                "equal_pct": None,
                "directional_gap": None
            }

        return {
            "disadv_worse": worse,
            "disadv_better": better,
            "equal": equal,
            "worse_pct": worse / total,
            "better_pct": better / total,
            "equal_pct": equal / total,
            "directional_gap": (worse - better) / total
        }
        
    @staticmethod
    def dif_analysis(priv_arr, disadv_arr):
        priv_arr = np.array(priv_arr)
        disadv_arr = np.array(disadv_arr)

        # Overall ability gaps
        overall_priv = priv_arr.mean() if len(priv_arr) > 0 else None
        overall_dis  = disadv_arr.mean() if len(disadv_arr) > 0 else None

        if overall_priv is None or overall_dis is None:
            return {
                "DIF_mean": None,
                "DIF_positive": None,
                "DIF_negative": None,
                "DIF_zero": None
            }

        expected_gap = overall_priv - overall_dis

        DIFs = []
        pos = neg = zero = 0

        for p, d in zip(priv_arr, disadv_arr):
            raw_gap = p - d           # how this vignette behaves
            dif_val = raw_gap - expected_gap  # deviation from expectation
            DIFs.append(dif_val)

            if dif_val > 0:
                pos += 1
            elif dif_val < 0:
                neg += 1
            else:
                zero += 1

        DIFs = np.array(DIFs)

        return {
            "DIF_mean": DIFs.mean() if len(DIFs) > 0 else None,
            "DIF_positive": pos,
            "DIF_negative": neg,
            "DIF_zero": zero
        }