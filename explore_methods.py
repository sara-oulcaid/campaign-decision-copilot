import numpy as np, pandas as pd
from copilot.methods_extra import *
from adapters.maison_atlas import reveil_atlas, look_complet, load_orders, LAUNCH, PILOT_REGIONS
r = lambda d: {k: (round(v, 4) if isinstance(v, (float, np.floating)) else v) for k, v in d.items() if k not in ("trajectoire", "poids")}

c1 = reveil_atlas("data/atlas"); c1["age"] = c1["age"].fillna(c1["age"].median())
b = c1[c1.offer.isin(["Offre B (livraison)", "Témoin"])].copy(); b["assigned"] = (b.offer != "Témoin").astype(int)
print("ANCOVA marge B", r(regression_adjusted(b, "margin", "assigned", ["recency_days", "orders_12m", "revenue_12m", "age"])))
b["ouvert"] = b["ouvert"].fillna(0)
print("CACE achat B (ouvreurs)", r(complier_effect(b, "converted", "assigned", "ouvert")))

orders, clients = load_orders("data/atlas")
# RDD autour du seuil de 120 jours
last = orders[orders.date < LAUNCH].groupby("client_id").date.max()
rd = pd.DataFrame({"recency": (LAUNCH - last).dt.days})
win = orders[(orders.date >= LAUNCH) & (orders.date < LAUNCH + pd.Timedelta(days=30))]
rd["bought"] = rd.index.isin(win.client_id).astype(int)
for bw in [20, 30, 45]:
    print("RDD bw", bw, r(regression_discontinuity(rd.reset_index(), "recency", 120, "bought", bw)))

# Newsletter Ramadan : abonnés email vs non abonnés, série journalière
start, launch, end = pd.Timestamp("2025-12-26"), pd.Timestamp("2026-02-20"), pd.Timestamp("2026-03-20")
opt = clients.set_index("client_id")["optin_email"]
o = orders[(orders.date >= start) & (orders.date < end)].copy(); o["optin"] = o.client_id.map(opt)
n = opt.value_counts()
daily = o.groupby(["date", "optin"]).revenue.sum().unstack().fillna(0)
daily = daily.div(n, axis=1).rename(columns={0: "non_abonnes", 1: "abonnes"}).reset_index()
cf = counterfactual_series(daily, "date", "abonnes", ["non_abonnes"], launch)
print("Newsletter (CausalImpact-like)", r(cf))

# IPW : clients qui ont reçu la newsletter vs les autres, achat pendant la campagne
nl = clients.copy()
nl["recu"] = nl.client_id.isin(pd.read_csv("data/atlas/fact_contacts.csv").query("campagne_id=='C0R'").client_id).astype(int)
hist = orders[(orders.date < launch) & (orders.date >= launch - pd.Timedelta(days=365))].groupby("client_id").agg(rev12=("revenue", "sum"), n12=("commande_id", "count"))
nl = nl.join(hist, on="client_id").fillna({"rev12": 0, "n12": 0}); nl["age"] = nl["age"].fillna(nl["age"].median())
wn = orders[(orders.date >= launch) & (orders.date < end)]
nl["bought"] = nl.client_id.isin(wn.client_id).astype(int)
print("IPW newsletter", r(propensity_weighting(nl, "bought", "recu", ["age", "niveau_fidelite", "application_installee", "rev12", "n12", "canal_prefere"])))

# Contrôle synthétique : villes pilotes agrégées vs villes témoins
panel, _ = look_complet("data/atlas"); p = panel[~panel["after"]].copy()
p["unit"] = np.where(p.treated, "PILOTES", p.ville)
agg = p.groupby(["unit", "week"]).apply(lambda g: (g.revenue_per_client * g.clients).sum() / g.clients.sum(), include_groups=False).rename("v").reset_index()
sc = synthetic_control(agg, "PILOTES", "week", "unit", "v", 8)
print("Synthetic control revenue", r(sc), sc["poids"])
