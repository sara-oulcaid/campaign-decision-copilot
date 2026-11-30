"""Préparer le prochain test : taille d'échantillon et effet minimal détectable."""
import numpy as np
from scipy import stats


def sample_size_proportion(baseline, lift, alpha=0.05, power=0.8, control_share=0.5):
    """Clients nécessaires pour détecter une hausse de `lift` points sur un taux de base `baseline`."""
    p1, p2 = baseline, baseline + lift
    za, zb = stats.norm.ppf(1 - alpha / 2), stats.norm.ppf(power)
    k = control_share / (1 - control_share)
    var = p2 * (1 - p2) + p1 * (1 - p1) / k
    n_treated = (za + zb) ** 2 * var / lift ** 2
    return {"traites": int(np.ceil(n_treated)), "temoins": int(np.ceil(n_treated * k)),
            "total": int(np.ceil(n_treated * (1 + k)))}


def minimum_detectable_effect(baseline, n_treated, n_control, alpha=0.05, power=0.8):
    za, zb = stats.norm.ppf(1 - alpha / 2), stats.norm.ppf(power)
    se = np.sqrt(baseline * (1 - baseline) * (1 / n_treated + 1 / n_control))
    return (za + zb) * se
