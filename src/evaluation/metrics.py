"""
Evaluation metrics and A/B testing framework.
"""
import numpy as np
from scipy import stats
from sklearn.metrics import roc_auc_score, log_loss
from typing import List, Dict


def compute_metrics(labels: np.ndarray, preds: np.ndarray) -> Dict[str, float]:
    """Compute AUC and Logloss."""
    return {
        "auc": roc_auc_score(labels, preds),
        "logloss": log_loss(labels, preds)
    }


def gauc(labels: np.ndarray, preds: np.ndarray, groups: np.ndarray) -> float:
    """
    Group AUC (GAUC): weighted average of per-user AUC.
    More robust than global AUC for recommendation.
    """
    unique_groups = np.unique(groups)
    aucs, weights = [], []
    for g in unique_groups:
        mask = groups == g
        y_true = labels[mask]
        y_pred = preds[mask]
        if len(np.unique(y_true)) < 2:
            continue
        aucs.append(roc_auc_score(y_true, y_pred))
        weights.append(mask.sum())
    return np.average(aucs, weights=weights)


def ab_test(
    control_preds: np.ndarray,
    treatment_preds: np.ndarray,
    labels: np.ndarray,
    alpha: float = 0.05
) -> Dict:
    """
    A/B test comparing two models using paired t-test on per-sample log loss.
    
    Returns:
        dict with metrics and statistical significance
    """
    control_ll = -labels * np.log(control_preds + 1e-7) - (1 - labels) * np.log(1 - control_preds + 1e-7)
    treatment_ll = -labels * np.log(treatment_preds + 1e-7) - (1 - labels) * np.log(1 - treatment_preds + 1e-7)

    t_stat, p_value = stats.ttest_rel(control_ll, treatment_ll)
    
    control_metrics = compute_metrics(labels, control_preds)
    treatment_metrics = compute_metrics(labels, treatment_preds)
    
    logloss_lift = (control_metrics["logloss"] - treatment_metrics["logloss"]) / control_metrics["logloss"] * 100

    return {
        "control": control_metrics,
        "treatment": treatment_metrics,
        "logloss_lift_pct": logloss_lift,
        "auc_delta": treatment_metrics["auc"] - control_metrics["auc"],
        "p_value": p_value,
        "significant": p_value < alpha,
        "t_stat": t_stat,
    }


def print_ab_report(result: Dict):
    print("=" * 50)
    print("A/B Test Report")
    print("=" * 50)
    print(f"Control   | AUC: {result['control']['auc']:.4f} | Logloss: {result['control']['logloss']:.4f}")
    print(f"Treatment | AUC: {result['treatment']['auc']:.4f} | Logloss: {result['treatment']['logloss']:.4f}")
    print(f"Logloss lift: {result['logloss_lift_pct']:.2f}%")
    print(f"AUC delta: {result['auc_delta']:+.4f}")
    print(f"p-value: {result['p_value']:.4f} ({'significant' if result['significant'] else 'not significant'})")
