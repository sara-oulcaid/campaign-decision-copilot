import pandas as pd
from copilot.hidden_effects import windfall, cuped, pull_forward
from copilot.targeting import uplift_scores, targeting_curve
from copilot.planning import sample_size_proportion, minimum_detectable_effect
from copilot import measure_did
from adapters.maison_atlas import reveil_atlas, look_complet
pd.set_option("display.width", 200)
c1 = reveil_atlas("data/atlas")
for offer in ["Offre A (-20 %)", "Offre B (livraison)"]:
    print(offer, {k: round(v, 3) for k, v in windfall(c1, "offer", offer, "Témoin", discount="discount").items()})
    print(" cuped", {k: (round(v, 4) if isinstance(v, float) else {a: round(b, 2) for a, b in v.items()}) for k, v in cuped(c1, "offer", offer, "Témoin", "margin", "margin_12m").items()})
b = c1[c1["offer"].isin(["Offre B (livraison)", "Témoin"])].reset_index(drop=True)
feats = ["recency_days", "orders_12m", "revenue_12m", "age", "niveau_fidelite", "canal_prefere", "application_installee"]
b["age"] = b["age"].fillna(b["age"].median())
s = uplift_scores(b, feats, "treated", "margin")
curve = targeting_curve(b, s, "treated", "margin", cost_per_contact=b.loc[b.treated == 1, "contact_cost"].mean())
print(curve.round(1).to_string())
print(sample_size_proportion(0.12, 0.02, control_share=0.2), minimum_detectable_effect(0.12, 2025, 1010))
panel, _ = look_complet("data/atlas")
r = pull_forward(panel, "ville", "week", "revenue_per_client", "treated", "post", "after")
print("pull forward revenue", round(r["effet"], 2), round(r["ic_bas"], 2), round(r["ic_haut"], 2), round(r["p_value"], 3))
r = pull_forward(panel, "ville", "week", "margin_per_client", "treated", "post", "after")
print("pull forward margin", round(r["effet"], 2), round(r["ic_bas"], 2), round(r["ic_haut"], 2), round(r["p_value"], 3))
