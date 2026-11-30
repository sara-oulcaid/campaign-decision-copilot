"""Lit n'importe quel fichier de campagne, reconnaît la situation et lance les bonnes méthodes."""
import re
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

from .ab_test import measure_ab, check_balance
from .did import measure_did, event_study, suspicious_pre_periods, sensitivity
from .methods_extra import propensity_weighting, synthetic_control, complier_effect

CONTROL_WORDS = {"temoin", "témoin", "control", "controle", "contrôle", "no e-mail", "none", "aucun", "0",
                 "false", "non", "holdout", "c"}

HINTS = {
    "date": r"date|jour|day|week|semaine|mois|month|period",
    "zone": r"zone|region|région|ville|city|store|magasin|geo|dma|pays|country|market|marche|marché|location|outlet|agence|branch",
    "group": r"group|groupe|segment|arm|variant|offre|offer|cell|bras|traitement|treatment",
    "exposed": r"expos|recu|reçu|contact|sent|envoy|treated|traite|campagne|campaign|promo",
    "converted": r"achat|achet|conver|bought|purchase|visit|retention|retenu",
    "revenue": r"revenue|ca\b|chiffre|spend|sales|vente|montant|amount",
    "margin": r"marge|margin|profit",
    "opened": r"ouvert|open|clic|click",
    "id": r"^id$|client|customer|user",
}


def guess_columns(df):
    """Propose un rôle pour chaque colonne d'après son nom et son contenu."""
    guess = {}
    for role, pattern in HINTS.items():
        for c in df.columns:
            if c in guess.values():
                continue
            if re.search(pattern, str(c), re.I):
                guess[role] = c
                break
    if "date" in guess and (not _is_date_like(df[guess["date"]])
                            or re.search(r"depuis|since|recen|ancien|age|nb|nombre|count", str(guess["date"]), re.I)):
        guess.pop("date")
    best = _find_group_column(df)
    if best is not None:
        guess = {k: v for k, v in guess.items() if v != best}
        guess["group"] = best
    return guess


def _find_group_column(df):
    """La colonne de groupe : peu de valeurs distinctes, beaucoup de lignes par valeur, pas un résultat."""
    outcome = re.compile(HINTS["converted"] + "|" + HINTS["revenue"] + "|" + HINTS["margin"] + "|" + HINTS["opened"], re.I)
    candidates = []
    for c in df.columns:
        n = df[c].nunique()
        if not 2 <= n <= 8 or outcome.search(str(c)) or df[c].value_counts().min() < 20:
            continue
        score = 0
        if any(_is_control(v) for v in df[c].dropna().unique()):
            score += 3
        if re.search(HINTS["group"] + "|" + HINTS["exposed"], str(c), re.I):
            score += 2
        if not pd.api.types.is_numeric_dtype(df[c]):
            score += 1
        if score:
            candidates.append((score, -n, c))
    return max(candidates)[2] if candidates else None


def guess_control(df, group_col):
    """Le témoin : une valeur qui en a le nom, sinon un groupe nettement plus petit que les autres."""
    values = df[group_col].dropna().unique()
    named = [v for v in values if _is_control(v)]
    if named:
        return named[0], "nom"
    shares = df[group_col].value_counts(normalize=True)
    if len(shares) >= 2 and shares.iloc[-1] < 0.6 * shares.iloc[-2]:
        return shares.index[-1], "taille"
    return None, None


def _is_date_like(s):
    if pd.api.types.is_datetime64_any_dtype(s):
        return True
    if pd.api.types.is_numeric_dtype(s):
        return s.nunique() < len(s) / 2 and s.nunique() > 3
    try:
        pd.to_datetime(s.dropna().astype(str).head(50))
        return True
    except (ValueError, TypeError):
        return False


def _is_control(v):
    return str(v).strip().lower() in CONTROL_WORDS


def detect_design(df, m):
    """Renvoie la situation reconnue, la méthode principale, les méthodes complémentaires et les raisons."""
    reasons = []
    if m.get("date") and m.get("zone") and df.duplicated([m["zone"]]).any():
        flag = m.get("exposed") or m.get("group")
        treated_zones = df.groupby(m["zone"])[flag].apply(lambda s: bool(_to_binary(s).any()))
        n_t, n_c = int(treated_zones.sum()), int((~treated_zones).sum())
        reasons.append(f"Données par zone et par période : {n_t} zones touchées, {n_c} jamais touchées.")
        if n_c >= 2:
            extra = ["synth"] if n_t <= 3 else []
            reasons.append("Des zones n'ont jamais eu la campagne : on compare les évolutions (différence de différences).")
            return {"situation": "zones", "principale": "did", "complements": ["event"] + extra, "raisons": reasons}
        offers = df[flag].dropna().unique()
        if len(offers) >= 2 and not pd.api.types.is_bool_dtype(df[flag]) and \
                df.groupby(m["zone"])[flag].nunique().max() == 1 and not set(map(str, offers)) <= {"0", "1"}:
            reasons.append(f"Chaque zone a reçu une offre différente ({', '.join(map(str, offers))}) : "
                           "on compare les offres entre zones, à période égale.")
            return {"situation": "zones", "principale": "offres", "complements": [], "raisons": reasons}
        reasons.append("Toutes les zones ont eu la campagne : on prédit ce qui se serait passé sans elle.")
        return {"situation": "serie", "principale": "its", "complements": [], "raisons": reasons}

    g = m.get("group") or m.get("exposed")
    values = df[g].dropna().unique()
    reasons.append(f"Une ligne par client, colonne « {g} » avec {len(values)} valeurs : {', '.join(map(str, values[:6]))}.")
    control, how = (m["control"], "choix") if m.get("control") else guess_control(df, g)
    if control is not None and m.get("randomized", True):
        why = {"nom": "son nom", "taille": "c'est un groupe nettement plus petit, comme souvent un témoin",
               "choix": "vous l'avez indiqué"}[how]
        reasons.append(f"Groupe témoin : « {control} » ({why}). Test A/B, après vérification que les groupes se ressemblent.")
        comp = ["iv"] if m.get("opened") else []
        return {"situation": "clients", "principale": "ab", "temoin": control, "complements": comp, "raisons": reasons}
    if control is None and len(values) >= 2 and m.get("randomized", True):
        ref = sorted(values, key=str)[0]
        reasons.append("Aucun groupe témoin : on compare les offres entre elles (laquelle fait le mieux), "
                       "pas leur effet par rapport à « rien ».")
        return {"situation": "clients", "principale": "ab", "temoin": ref, "complements": [], "sans_temoin": True,
                "raisons": reasons}
    reasons.append("Pas de tirage au sort : on compare des clients semblables (score de propension).")
    return {"situation": "clients", "principale": "ipw", "complements": [], "raisons": reasons}


def _to_binary(s):
    if pd.api.types.is_numeric_dtype(s):
        return (s.astype(float) > 0).astype(int)
    return (~s.map(_is_control)).astype(int)


def run(df, m, design, covariates=()):
    """Lance la méthode principale, ses vérifications et ses compléments."""
    out = {"design": design, "alertes": []}
    if design["principale"] == "ab":
        g, ctrl = m["group"] if m.get("group") else m["exposed"], design["temoin"]
        values = [c for c in ("revenue", "margin") if m.get(c)]
        d = df.rename(columns={m[c]: c for c in values})
        conv = m.get("converted")
        if conv is None:
            d["converted"] = (d[values[0]] > 0).astype(int) if values else 0
            conv = "converted"
        out["effets"] = measure_ab(d, g, ctrl, converted=conv, value_cols=tuple(values))
        if covariates:
            bal = check_balance(d.dropna(subset=list(covariates)), g, ctrl, list(covariates))
            out["equilibre"] = bal
            if bal["desequilibre"].any():
                out["alertes"].append("Les groupes ne se ressemblent pas avant la campagne : le tirage au sort est "
                                      "douteux. Résultat à confirmer par score de propension.")
        if "iv" in design["complements"]:
            d["_assigned"] = (d[g] != ctrl).astype(int)
            d["_open"] = d[m["opened"]].fillna(0).astype(float).clip(0, 1)
            out["effet_ouvreurs"] = complier_effect(d, conv, "_assigned", "_open")
    elif design["principale"] == "ipw":
        flag = m.get("exposed") or m.get("group")
        d = df.assign(_t=_to_binary(df[flag]))
        target = m.get("converted") or m.get("revenue") or m.get("margin")
        out["effet"] = propensity_weighting(d, target, "_t", list(covariates))
        if out["effet"]["part_clients_comparables"] < 0.8:
            out["alertes"].append("Beaucoup de clients exposés n'ont pas d'équivalent non exposé : résultat fragile.")
    elif design["principale"] == "offres":
        metric = m.get("margin") or m.get("revenue") or m.get("converted")
        d = df.rename(columns={m["group"]: "_g", m["zone"]: "_z", m["date"]: "_t", metric: "_y"})
        d["_g"] = d["_g"].astype(str)
        ref = sorted(d["_g"].unique())[0]
        res = smf.ols(f"_y ~ C(_g, Treatment('{ref}')) + C(_t)", data=d).fit(cov_type="cluster", cov_kwds={"groups": d["_z"]})
        ci = res.conf_int()
        rows = [{"offre": ref, "ecart_vs_reference": 0.0, "ic_bas": 0.0, "ic_haut": 0.0, "p_value": None,
                 "moyenne": d.loc[d["_g"] == ref, "_y"].mean()}]
        for name in res.params.index:
            if name.startswith("C(_g"):
                offer = name.split("[T.")[1].rstrip("]")
                rows.append({"offre": offer, "ecart_vs_reference": res.params[name], "ic_bas": ci.loc[name, 0],
                             "ic_haut": ci.loc[name, 1], "p_value": res.pvalues[name],
                             "moyenne": d.loc[d["_g"] == offer, "_y"].mean()})
        out["offres"] = pd.DataFrame(rows).sort_values("moyenne", ascending=False)
        out["indicateur"] = metric
        out["alertes"].append("Sans groupe témoin, on sait quelle offre fait le mieux, pas combien chacune "
                              "rapporte par rapport à ne rien faire.")
        if d["_z"].nunique() < 20:
            out["alertes"].append(f"Seulement {d['_z'].nunique()} zones : les fourchettes sont larges.")
    else:
        d = df.copy()
        d["_t"] = pd.to_datetime(d[m["date"]]) if not pd.api.types.is_numeric_dtype(d[m["date"]]) else d[m["date"]]
        flag = m.get("exposed") or m.get("group")
        d["_on"] = _to_binary(d[flag])
        metric = m.get("margin") or m.get("revenue") or m.get("converted")
        if design["principale"] == "did":
            d["treated"] = d.groupby(m["zone"])["_on"].transform("max").astype(bool)
            first = d.loc[d["_on"] == 1, "_t"].min()
            d["post"] = d["_t"] >= first
            out["effet"] = measure_did(d, m["zone"], "_t", metric)
            st = event_study(d, m["zone"], "_t", metric)
            out["etude"], flagged = st, suspicious_pre_periods(st)
            for k in ("tendances_paralleles", "placebo"):
                if out["effet"][k] and out["effet"][k]["alerte"]:
                    out["alertes"].append({"tendances_paralleles": "Les tendances avant campagne divergent.",
                                           "placebo": "Le test placebo trouve un effet fictif."}[k])
            if flagged:
                out["sensibilite"] = sensitivity(d, m["zone"], "_t", metric, flagged)
                out["alertes"].append(f"Période(s) inhabituelle(s) avant le lancement : {flagged}.")
            if "synth" in design["complements"]:
                agg = d.assign(_u=np.where(d["treated"], "Zones touchées", d[m["zone"]].astype(str)))
                agg = agg.groupby(["_u", "_t"])[metric].mean().reset_index()
                out["synthetique"] = synthetic_control(agg, "Zones touchées", "_t", "_u", metric, first)
        else:
            s = d.groupby("_t").agg(y=(metric, "sum"), on=("_on", "max")).reset_index()
            first = s.loc[s["on"] == 1, "_t"].min()
            s["trend"] = np.arange(len(s))
            s["dow"] = pd.to_datetime(s["_t"]).dt.dayofweek if not pd.api.types.is_numeric_dtype(s["_t"]) else 0
            pre = s["_t"] < first

            def gap_after(train, test):
                fit = smf.ols("y ~ trend + C(dow)", data=s[train]).fit()
                pred = fit.get_prediction(s[test]).summary_frame()
                g = s.loc[test, "y"].values - pred["mean"].values
                resid = fit.resid.values
                rho = np.corrcoef(resid[:-1], resid[1:])[0, 1] if len(resid) > 3 else 0
                inflate = np.sqrt((1 + max(rho, 0)) / (1 - max(rho, 0)))
                return fit, pred, g, np.sqrt(fit.scale * test.sum()) * inflate

            fit, pred, gap, se = gap_after(pre, ~pre)
            out["effet"] = {"effet_cumule": gap.sum(), "ic_bas": gap.sum() - 1.96 * se,
                            "ic_haut": gap.sum() + 1.96 * se, "r2_avant": fit.rsquared,
                            "effet_relatif": gap.sum() / pred["mean"].sum()}
            idx = np.where(pre)[0]
            if len(idx) >= 14:
                cut = idx[len(idx) // 2]
                fake_train = pre & (np.arange(len(s)) < cut)
                fake_test = pre & (np.arange(len(s)) >= cut)
                _, fp, fg, _ = gap_after(fake_train, fake_test)
                out["effet"]["placebo_relatif"] = fg.sum() / fp["mean"].sum()
                if abs(out["effet"]["placebo_relatif"]) > abs(out["effet"]["effet_relatif"]) / 2:
                    out["alertes"].append("Une fausse campagne placée avant le lancement trouve déjà un écart de "
                                          f"{100 * out['effet']['placebo_relatif']:+.0f} % : le modèle ne prévoit pas "
                                          "bien les ventes, le résultat n'est pas fiable.")
            out["serie"] = pd.DataFrame({"periode": s.loc[~pre, "_t"].values, "reel": s.loc[~pre, "y"].values,
                                         "prevu": pred["mean"].values})
            out["alertes"].append("Sans aucun groupe de comparaison, l'effet repose sur une prédiction : "
                                  "c'est une estimation, pas une preuve.")
    return out
