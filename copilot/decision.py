"""Transforme les résultats en recommandation, avec ses raisons."""


def recommend(conversion_effect, economics, reliability_alerts=()):
    reasons = []
    if reliability_alerts:
        reasons += list(reliability_alerts)
        return {"decision": "Résultat peu fiable : refaire la mesure", "raisons": reasons}

    lift_significant = conversion_effect is not None and conversion_effect["ic_bas"] > 0
    if conversion_effect is not None:
        reasons.append(("La campagne a un effet significatif sur les ventes." if lift_significant
                        else "L'effet sur les ventes n'est pas démontré."))

    if economics["bilan_bas"] > 0:
        reasons.append("Le bilan sur la marge est positif, même dans le pire cas.")
        decision = "Étendre la campagne"
    elif economics["bilan_haut"] < 0:
        reasons.append("Le bilan sur la marge est négatif, même dans le meilleur cas.")
        decision = "Arrêter ou repenser la campagne"
    elif economics["bilan_net"] > 0:
        reasons.append("Le bilan est positif en moyenne, mais il peut être négatif.")
        decision = "Prolonger en test, sur une cible plus réactive"
    else:
        reasons.append("Le bilan est négatif en moyenne, sans certitude.")
        decision = "Ne pas étendre : retester avec une autre offre ou une autre cible"
    return {"decision": decision, "raisons": reasons}
