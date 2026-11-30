"""Choisit les méthodes adaptées à la situation de la campagne, comme le ferait un analyste."""

METHODS = {
    "ab": ("Test A/B", "Clients tirés au sort : la comparaison directe avec le témoin donne l'effet causal."),
    "ancova": ("Test A/B ajusté (ANCOVA, CUPED)", "Même effet, intervalle plus étroit grâce à l'historique des clients."),
    "iv": ("Effet sur les exposés (variable instrumentale)", "Tout le monde n'a pas ouvert le message : "
           "le tirage au sort sert d'instrument pour mesurer l'effet sur ceux qui l'ont vu."),
    "uplift": ("Ciblage par uplift", "Prédit l'effet client par client pour savoir qui contacter."),
    "did": ("Différence de différences + étude d'événement", "Zones touchées et non touchées sans tirage : "
            "on compare leurs évolutions, en vérifiant les tendances avant."),
    "synth": ("Contrôle synthétique", "Une seule zone (ou très peu) touchée : on construit une zone jumelle pondérée."),
    "rdd": ("Régression sur discontinuité", "La cible est définie par un seuil (ancienneté, montant) : "
            "on compare les clients juste de part et d'autre."),
    "ipw": ("Pondération par score de propension", "Exposés et non exposés sans tirage : on repondère "
            "pour comparer des clients semblables."),
    "its": ("Série contrefactuelle (type CausalImpact)", "Pas de témoin : on prédit les ventes sans campagne "
            "à partir de séries non touchées."),
    "mmm": ("Marketing Mix Modeling", "Plusieurs canaux financés sur une longue période : on estime l'apport de chacun."),
}


def advise(randomized, has_untreated_zones=False, n_treated_zones=0, eligibility_threshold=False,
           exposure_measured=False, has_untreated_customers=False, multi_channel_history=False, n_customers=0):
    picks = []
    if randomized:
        picks += ["ab", "ancova"]
        if exposure_measured:
            picks.append("iv")
        if n_customers >= 20000:
            picks.append("uplift")
    if has_untreated_zones:
        picks.append("did")
        if 0 < n_treated_zones <= 3:
            picks.append("synth")
    if eligibility_threshold:
        picks.append("rdd")
    if not randomized and has_untreated_customers:
        picks.append("ipw")
    if not randomized and not has_untreated_zones:
        picks.append("its")
    if multi_channel_history:
        picks.append("mmm")
    return [(k, *METHODS[k]) for k in dict.fromkeys(picks)]
