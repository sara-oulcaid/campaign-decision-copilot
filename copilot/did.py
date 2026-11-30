"""Mesure d'impact quand la campagne a touché certaines zones et pas d'autres, sans tirage au sort."""
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf


def _fit(panel, unit, time, metric, treated, post):
    d = panel.assign(_did=panel[treated].astype(int) * panel[post].astype(int))
    model = smf.ols(f"{metric} ~ _did + C({unit}) + C({time})", data=d)
    res = model.fit(cov_type="cluster", cov_kwds={"groups": d[unit]})
    lo, hi = res.conf_int().loc["_did"]
    return res.params["_did"], lo, hi, res.pvalues["_did"]


def pretrend_test(panel, unit, time, metric, treated, post):
    """Avant la campagne, les zones traitées évoluaient-elles comme les autres ? Pente relative traitée/témoin."""
    pre = panel[~panel[post].astype(bool)].copy()
    order = {t: i for i, t in enumerate(sorted(pre[time].unique()))}
    pre["_t"] = pre[time].map(order)
    pre["_trend_treated"] = pre["_t"] * pre[treated].astype(int)
    res = smf.ols(f"{metric} ~ _trend_treated + C({unit}) + C({time})", data=pre).fit(
        cov_type="cluster", cov_kwds={"groups": pre[unit]})
    return {"pente_relative": res.params["_trend_treated"], "p_value": res.pvalues["_trend_treated"],
            "alerte": res.pvalues["_trend_treated"] < 0.05}


def placebo_test(panel, unit, time, metric, treated, post):
    """Fausse campagne placée au milieu de la période d'avant : on ne devrait trouver aucun effet."""
    pre = panel[~panel[post].astype(bool)].copy()
    periods = sorted(pre[time].unique())
    if len(periods) < 4:
        return None
    cut = periods[len(periods) // 2]
    pre["_fake_post"] = pre[time] >= cut
    eff, lo, hi, p = _fit(pre, unit, time, metric, treated, "_fake_post")
    return {"effet_fictif": eff, "ic_bas": lo, "ic_haut": hi, "p_value": p, "alerte": p < 0.05}


def measure_did(panel, unit, time, metric, treated="treated", post="post"):
    """Différence de différences avec effets fixes zone et période, erreurs groupées par zone."""
    eff, lo, hi, p = _fit(panel, unit, time, metric, treated, post)
    return {"indicateur": metric, "effet": eff, "ic_bas": lo, "ic_haut": hi, "p_value": p,
            "tendances_paralleles": pretrend_test(panel, unit, time, metric, treated, post),
            "placebo": placebo_test(panel, unit, time, metric, treated, post),
            "n_zones_traitees": int(panel.loc[panel[treated].astype(bool), unit].nunique()),
            "n_zones_temoins": int(panel.loc[~panel[treated].astype(bool), unit].nunique())}


def event_study(panel, unit, time, metric, treated="treated", post="post"):
    """Écart traité/témoin période par période, centré sur l'écart moyen d'avant campagne."""
    d = panel.copy()
    periods = sorted(d[time].unique())
    first_post = min(d.loc[d[post].astype(bool), time])
    ref = max(t for t in periods if t < first_post)
    terms = []
    for t in periods:
        if t == ref:
            continue
        name = f"_e{t}"
        d[name] = ((d[time] == t) & d[treated].astype(bool)).astype(int)
        terms.append((t, name))
    formula = f"{metric} ~ " + " + ".join(n for _, n in terms) + f" + C({unit}) + C({time})"
    res = smf.ols(formula, data=d).fit(cov_type="cluster", cov_kwds={"groups": d[unit]})
    ci = res.conf_int()
    rows = [{"periode": t, "ecart": res.params[n], "ic_bas": ci.loc[n, 0], "ic_haut": ci.loc[n, 1],
             "apres_lancement": t >= first_post} for t, n in terms]
    rows.append({"periode": ref, "ecart": 0.0, "ic_bas": 0.0, "ic_haut": 0.0, "apres_lancement": False})
    out = pd.DataFrame(rows).sort_values("periode").reset_index(drop=True)
    shift = out.loc[~out["apres_lancement"], "ecart"].mean()
    out[["ecart", "ic_bas", "ic_haut"]] -= shift
    return out


def suspicious_pre_periods(study, z=2.0):
    """Périodes d'avant campagne dont l'écart s'éloigne de plus de `z` écarts-types de l'écart habituel."""
    pre = study[~study["apres_lancement"]]
    sd = pre["ecart"].std()
    return pre.loc[(pre["ecart"] - pre["ecart"].mean()).abs() > z * sd, "periode"].tolist()


def sensitivity(panel, unit, time, metric, drop_periods, treated="treated", post="post"):
    """Même mesure en retirant des périodes douteuses : si le résultat tient, il est solide."""
    full = measure_did(panel, unit, time, metric, treated, post)
    trimmed = measure_did(panel[~panel[time].isin(drop_periods)], unit, time, metric, treated, post)
    return {"avec": full, "sans": trimmed}
