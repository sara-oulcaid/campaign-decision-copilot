"""Ce que les outils de mesure classiques ne voient pas : aubaine, anticipation, réduction de variance."""
import numpy as np
import pandas as pd
from scipy import stats


def windfall(df, group_col, treated, control, converted="converted", discount=None):
    """Part des acheteurs traités qui auraient acheté sans la campagne, et ce que leurs remises ont coûté."""
    t = df[df[group_col] == treated]
    rate_t, rate_c = t[converted].mean(), df[df[group_col] == control][converted].mean()
    share = min(rate_c / rate_t, 1.0) if rate_t > 0 else np.nan
    out = {"taux_traite": rate_t, "taux_temoin": rate_c, "part_acheteurs_aubaine": share,
           "acheteurs_aubaine": share * t[converted].sum()}
    if discount is not None:
        out["remises_offertes"] = t[discount].sum()
        out["remises_perdues_en_aubaine"] = share * t[discount].sum()
    return out


def cuped(df, group_col, treated, control, metric, covariate):
    """Effet sur `metric` corrigé par sa valeur avant campagne : même estimation, intervalle plus étroit."""
    d = df[df[group_col].isin([treated, control])].copy()
    theta = np.cov(d[metric], d[covariate])[0, 1] / d[covariate].var()
    d["_adj"] = d[metric] - theta * (d[covariate] - d[covariate].mean())
    rows = {}
    for name, col in [("brut", metric), ("cuped", "_adj")]:
        a, b = d.loc[d[group_col] == treated, col], d.loc[d[group_col] == control, col]
        diff = a.mean() - b.mean()
        se = np.sqrt(a.var() / len(a) + b.var() / len(b))
        rows[name] = {"effet": diff, "ic_bas": diff - 1.96 * se, "ic_haut": diff + 1.96 * se,
                      "p_value": 2 * stats.norm.sf(abs(diff / se))}
    rows["reduction_variance"] = 1 - (rows["cuped"]["ic_haut"] - rows["cuped"]["ic_bas"]) ** 2 / \
        (rows["brut"]["ic_haut"] - rows["brut"]["ic_bas"]) ** 2
    return rows


def pull_forward(panel, unit, time, metric, treated, post, after):
    """Après la campagne, les zones traitées achètent-elles moins que prévu ? Un creux = achats seulement avancés."""
    from .did import measure_did
    d = panel[~panel[post].astype(bool) | panel[after].astype(bool)].copy()
    return measure_did(d, unit, time, metric, treated, after)
