"""Transforme la base Maison Atlas au format attendu par le Copilot."""
from pathlib import Path
import pandas as pd

LAUNCH = pd.Timestamp("2026-09-08")
PILOT_REGIONS = {"Casablanca-Settat", "Rabat-Salé-Kénitra"}


def load_orders(folder):
    f = Path(folder)
    orders = pd.read_csv(f / "fact_commandes.csv", dtype={"code_promo": str}).drop_duplicates()
    lines = pd.read_csv(f / "fact_lignes_commande.csv").drop_duplicates()
    products = pd.read_csv(f / "dim_produit.csv")
    returns = pd.read_csv(f / "fact_retours.csv").drop_duplicates()
    clients = pd.read_csv(f / "dim_client.csv").drop_duplicates("client_id")

    orders = orders[orders["client_id"].isin(clients["client_id"])]
    lines = lines.merge(products[["produit_id", "cout_unitaire_mad"]], on="produit_id")
    lines["cost"] = lines["quantite"] * lines["cout_unitaire_mad"]
    per_order = lines.groupby("commande_id").agg(revenue=("montant_net_mad", "sum"),
                                                 discount=("remise_mad", "sum"),
                                                 cost=("cost", "sum"), items=("quantite", "sum"))
    returns = returns.merge(lines[["ligne_id", "cout_unitaire_mad"]], on="ligne_id")
    returns["cost_back"] = returns["quantite_retournee"] * returns["cout_unitaire_mad"]
    ret = returns.groupby("commande_id").agg(refunded=("montant_rembourse_mad", "sum"),
                                             cost_back=("cost_back", "sum"))

    o = orders.merge(per_order, on="commande_id").join(ret, on="commande_id").fillna({"refunded": 0, "cost_back": 0})
    o["date"] = pd.to_datetime(o["date_id"].astype(str), format="%Y%m%d")
    o["margin"] = (o["revenue"] - o["cost"] + o["frais_livraison_factures_mad"] - o["cout_livraison_mad"]
                   - o["refunded"] + o["cost_back"])
    return o, clients


def reveil_atlas(folder, window_days=30):
    """Campagne C1 : un client = une ligne, avec son groupe tiré au sort et ce qu'il a acheté pendant la fenêtre."""
    orders, clients = load_orders(folder)
    contacts = pd.read_csv(Path(folder) / "fact_contacts.csv")
    c1 = contacts[contacts["campagne_id"] == "C1"].drop_duplicates("client_id")
    window = orders[(orders["date"] >= LAUNCH) & (orders["date"] < LAUNCH + pd.Timedelta(days=window_days))]
    spend = window.groupby("client_id").agg(revenue=("revenue", "sum"), margin=("margin", "sum"),
                                            discount=("discount", "sum"))
    df = c1.join(spend, on="client_id").fillna({"revenue": 0, "margin": 0, "discount": 0})
    history = orders[(orders["date"] < LAUNCH) & (orders["date"] >= LAUNCH - pd.Timedelta(days=365))]
    h = history.groupby("client_id").agg(last=("date", "max"), orders_12m=("commande_id", "count"),
                                         revenue_12m=("revenue", "sum"), margin_12m=("margin", "sum"))
    h["recency_days"] = (LAUNCH - h["last"]).dt.days
    df = df.join(h.drop(columns="last"), on="client_id")
    df[["orders_12m", "revenue_12m", "margin_12m"]] = df[["orders_12m", "revenue_12m", "margin_12m"]].fillna(0)
    df["recency_days"] = df["recency_days"].fillna(366)
    df["converted"] = (df["revenue"] > 0).astype(int)
    df["offer"] = df["offre_id"].map({"C1-A": "Offre A (-20 %)", "C1-B": "Offre B (livraison)", "C1-T": "Témoin"})
    df["contact_cost"] = df["cout_contact_mad"].fillna(0)
    df["treated"] = (df["groupe"] == "Traitement").astype(int)
    keep = ["client_id", "age", "region", "niveau_fidelite", "canal_prefere", "application_installee"]
    return df.merge(clients[keep], on="client_id", how="left")


def look_complet(folder, weeks_before=8, weeks_after=4, weeks_follow=2):
    """Campagne C2 : panel ville x semaine des clients actifs, pilote dans deux régions sans tirage au sort."""
    orders, clients = load_orders(folder)
    recent = orders[(orders["date"] >= LAUNCH - pd.Timedelta(days=120)) & (orders["date"] < LAUNCH)]
    active = clients[clients["client_id"].isin(recent["client_id"])][["client_id", "ville", "region"]]

    start = LAUNCH - pd.Timedelta(weeks=weeks_before)
    end = LAUNCH + pd.Timedelta(weeks=weeks_after + weeks_follow)
    o = orders[(orders["date"] >= start) & (orders["date"] < end)].merge(active, on="client_id")
    o["week"] = ((o["date"] - start).dt.days // 7).astype(int)

    weekly = o.groupby(["ville", "week"]).agg(revenue=("revenue", "sum"), margin=("margin", "sum"),
                                              orders=("commande_id", "count")).reset_index()
    size = active.groupby("ville").agg(clients=("client_id", "count"), region=("region", "first"))
    grid = pd.MultiIndex.from_product([size.index, range(weeks_before + weeks_after + weeks_follow)], names=["ville", "week"])
    panel = weekly.set_index(["ville", "week"]).reindex(grid, fill_value=0).reset_index().join(size, on="ville")
    panel = panel[panel["clients"] >= 50]
    for m in ["revenue", "margin", "orders"]:
        panel[f"{m}_per_client"] = panel[m] / panel["clients"]
    panel["treated"] = panel["region"].isin(PILOT_REGIONS)
    panel["post"] = panel["week"].between(weeks_before, weeks_before + weeks_after - 1)
    panel["after"] = panel["week"] >= weeks_before + weeks_after
    return panel, active
