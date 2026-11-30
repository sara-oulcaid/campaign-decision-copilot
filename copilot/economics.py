"""Bilan économique sur la marge, avec sa fourchette d'incertitude."""


def campaign_economics(margin_effect_per_unit, ci_low, ci_high, n_units, variable_cost, fixed_cost):
    gain = margin_effect_per_unit * n_units
    cost = variable_cost + fixed_cost
    return {"marge_incrementale": gain, "couts": cost, "bilan_net": gain - cost,
            "bilan_bas": ci_low * n_units - cost, "bilan_haut": ci_high * n_units - cost,
            "roi": (gain - cost) / cost if cost else None}
