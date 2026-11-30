"""Mesure d'impact quand les clients ont été tirés au sort (test A/B)."""
import numpy as np
import pandas as pd
from scipy import stats


def _diff_proportions(x1, n1, x0, n0, z=1.96):
    p1, p0 = x1 / n1, x0 / n0
    se = np.sqrt(p1 * (1 - p1) / n1 + p0 * (1 - p0) / n0)
    pooled = (x1 + x0) / (n1 + n0)
    se0 = np.sqrt(pooled * (1 - pooled) * (1 / n1 + 1 / n0))
    p_value = 2 * stats.norm.sf(abs(p1 - p0) / se0) if se0 > 0 else 1.0
    return p1 - p0, p1 - p0 - z * se, p1 - p0 + z * se, p_value


def _diff_means(a, b, z=1.96):
    diff = a.mean() - b.mean()
    se = np.sqrt(a.var(ddof=1) / len(a) + b.var(ddof=1) / len(b))
    p_value = stats.ttest_ind(a, b, equal_var=False).pvalue
    return diff, diff - z * se, diff + z * se, p_value


def check_split(df, group_col, expected_shares=None):
    """Vérifie que la taille des groupes correspond au tirage prévu (sample ratio mismatch)."""
    counts = df[group_col].value_counts()
    if expected_shares is None:
        return {"groupes": counts.to_dict(), "p_value": None, "alerte": False}
    expected = np.array([expected_shares[g] for g in counts.index]) * counts.sum()
    p = stats.chisquare(counts.values, expected).pvalue
    return {"groupes": counts.to_dict(), "p_value": p, "alerte": p < 0.01}


def check_balance(df, group_col, control, covariates):
    """Différence standardisée de chaque variable entre chaque groupe et le témoin (> 0.1 = déséquilibre)."""
    rows = []
    ctrl = df[df[group_col] == control]
    for g in df[group_col].unique():
        if g == control:
            continue
        treat = df[df[group_col] == g]
        for c in covariates:
            pooled_sd = np.sqrt((treat[c].var() + ctrl[c].var()) / 2)
            smd = (treat[c].mean() - ctrl[c].mean()) / pooled_sd if pooled_sd > 0 else 0.0
            rows.append({"groupe": g, "variable": c, "ecart_standardise": smd})
    out = pd.DataFrame(rows)
    out["desequilibre"] = out["ecart_standardise"].abs() > 0.1
    return out


def measure_ab(df, group_col, control, converted="converted", value_cols=("revenue", "margin")):
    """Effet de chaque offre contre le témoin : taux de conversion et valeur moyenne par client, avec IC à 95 %."""
    ctrl = df[df[group_col] == control]
    rows = []
    for g in [g for g in df[group_col].unique() if g != control]:
        treat = df[df[group_col] == g]
        d, lo, hi, p = _diff_proportions(treat[converted].sum(), len(treat), ctrl[converted].sum(), len(ctrl))
        rows.append({"groupe": g, "indicateur": "taux de conversion", "traite": treat[converted].mean(),
                     "temoin": ctrl[converted].mean(), "effet": d, "ic_bas": lo, "ic_haut": hi, "p_value": p,
                     "n_traite": len(treat), "n_temoin": len(ctrl)})
        for col in value_cols:
            d, lo, hi, p = _diff_means(treat[col], ctrl[col])
            rows.append({"groupe": g, "indicateur": f"{col} par client", "traite": treat[col].mean(),
                         "temoin": ctrl[col].mean(), "effet": d, "ic_bas": lo, "ic_haut": hi, "p_value": p,
                         "n_traite": len(treat), "n_temoin": len(ctrl)})
    return pd.DataFrame(rows)
