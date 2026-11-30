import pandas as pd
from copilot import measure_ab, measure_did, campaign_economics, recommend
from copilot.ab_test import check_split, check_balance
from adapters.maison_atlas import reveil_atlas, look_complet, PILOT_REGIONS

DATA = "data/atlas"
pd.set_option("display.width", 200)

print("=== Réveil Atlas : test A/B ===")
c1 = reveil_atlas(DATA)
print(check_split(c1, "offer", {"Offre A (-20 %)": .4, "Offre B (livraison)": .4, "Témoin": .2}))
print(check_balance(c1.dropna(subset=["age"]), "offer", "Témoin", ["age"]).round(3))
res = measure_ab(c1, "offer", "Témoin")
print(res.round(4).to_string())
for offer, budget_share in [("Offre A (-20 %)", .5), ("Offre B (livraison)", .5)]:
    g = c1[c1["offer"] == offer]
    m = res[(res["groupe"] == offer) & (res["indicateur"] == "margin par client")].iloc[0]
    conv = res[(res["groupe"] == offer) & (res["indicateur"] == "taux de conversion")].iloc[0]
    eco = campaign_economics(m["effet"], m["ic_bas"], m["ic_haut"], len(g), g["contact_cost"].sum(), 25000 * budget_share)
    print(offer, {k: round(v, 2) for k, v in eco.items()})
    print(recommend(conv, eco))

print("\n=== Look Complet : différence de différences ===")
panel, active = look_complet(DATA)
for metric in ["margin_per_client", "revenue_per_client", "orders_per_client"]:
    r = measure_did(panel, "ville", "week", metric)
    print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()})
r = measure_did(panel, "ville", "week", "margin_per_client")
n_treated = active["region"].isin(PILOT_REGIONS).sum()
weeks = panel.loc[panel["post"], "week"].nunique()
eco = campaign_economics(r["effet"] * weeks, r["ic_bas"] * weeks, r["ic_haut"] * weeks, n_treated, 0, 60000)
print({k: round(v, 0) for k, v in eco.items() if v is not None})
alerts = [a for a, t in [("Les tendances avant campagne divergent.", r["tendances_paralleles"]["alerte"]),
                         ("Le test placebo trouve un effet fictif.", r["placebo"] and r["placebo"]["alerte"])] if t]
print(recommend(None, eco, alerts))
