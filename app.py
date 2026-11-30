from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from copilot import measure_ab, measure_did, campaign_economics, recommend
from copilot.ab_test import check_split, check_balance
from copilot.hidden_effects import windfall, pull_forward
from copilot.did import event_study, suspicious_pre_periods, sensitivity
from copilot.planning import sample_size_proportion, minimum_detectable_effect
from adapters.maison_atlas import reveil_atlas, look_complet
from copilot.targeting import uplift_scores, targeting_curve
from copilot.methods_extra import (regression_adjusted, complier_effect, regression_discontinuity,
                                   synthetic_control, counterfactual_series, propensity_weighting)
from copilot.advisor import advise
from copilot.auto import guess_columns, detect_design, guess_control, run as auto_run
from adapters.maison_atlas import load_orders, LAUNCH

st.set_page_config(page_title="Campaign Decision Copilot", layout="wide")
NAVY, TEAL, CORAL, GREY = "#0A3D5C", "#105B85", "#9FBD41", "#9AA5AD"


ATLAS_AVAILABLE = Path("data/atlas/fact_commandes.csv").exists()


@st.cache_data(show_spinner="Préparation des données…")
def load_case(case):
    if case == "ab":
        return reveil_atlas("data/atlas")
    return look_complet("data/atlas")[0]


@st.cache_data(show_spinner="Chargement de Hillstrom…")
def load_hillstrom():
    return pd.read_csv("data/hillstrom.csv")


@st.cache_data(show_spinner="Le modèle d'uplift apprend sur 42 000 clients…")
def hillstrom_curve():
    h = load_hillstrom()
    m = h[h["segment"].isin(["Mens E-Mail", "No E-Mail"])].reset_index(drop=True)
    m["treated"] = (m["segment"] == "Mens E-Mail").astype(int)
    feats = ["recency", "history", "mens", "womens", "zip_code", "newbie", "channel"]
    return targeting_curve(m, uplift_scores(m, feats, "treated", "visit"), "treated", "visit")


@st.cache_data(show_spinner="Calcul du seuil des 120 jours…")
def rdd_table():
    orders, _ = load_orders("data/atlas")
    last = orders[orders["date"] < LAUNCH].groupby("client_id")["date"].max()
    rd = pd.DataFrame({"recency": (LAUNCH - last).dt.days})
    win = orders[(orders["date"] >= LAUNCH) & (orders["date"] < LAUNCH + pd.Timedelta(days=30))]
    rd["bought"] = rd.index.isin(win["client_id"]).astype(int)
    return regression_discontinuity(rd.reset_index(), "recency", 120, "bought", 45)


@st.cache_data(show_spinner="Préparation de la newsletter…")
def newsletter_data():
    orders, clients = load_orders("data/atlas")
    start, launch, end = pd.Timestamp("2025-12-26"), pd.Timestamp("2026-02-20"), pd.Timestamp("2026-03-20")
    opt = clients.set_index("client_id")["optin_email"]
    o = orders[(orders["date"] >= start) & (orders["date"] < end)].copy()
    o["optin"] = o["client_id"].map(opt)
    daily = o.groupby(["date", "optin"])["revenue"].sum().unstack().fillna(0).div(opt.value_counts(), axis=1)
    daily = daily.rename(columns={0: "non_abonnes", 1: "abonnes"}).reset_index()
    nl = clients.copy()
    sent = pd.read_csv("data/atlas/fact_contacts.csv").query("campagne_id == 'C0R'")["client_id"]
    nl["recu"] = nl["client_id"].isin(sent).astype(int)
    hist = orders[(orders["date"] < launch) & (orders["date"] >= launch - pd.Timedelta(days=365))]
    hist = hist.groupby("client_id").agg(rev12=("revenue", "sum"), n12=("commande_id", "count"))
    nl = nl.join(hist, on="client_id").fillna({"rev12": 0, "n12": 0})
    nl["age"] = nl["age"].fillna(nl["age"].median())
    nl["bought"] = nl["client_id"].isin(orders[(orders["date"] >= launch) & (orders["date"] < end)]["client_id"]).astype(int)
    return nl, daily


def fmt_mad(x):
    return f"{x:,.0f} MAD".replace(",", " ")


def ci_chart(rows, title, unit):
    fig = go.Figure()
    for i, r in enumerate(rows):
        fig.add_trace(go.Scatter(x=[r["effet"]], y=[r["label"]], mode="markers", marker=dict(size=12, color=CORAL, line=dict(color=TEAL, width=2)),
                                 error_x=dict(type="data", symmetric=False, array=[r["ic_haut"] - r["effet"]],
                                              arrayminus=[r["effet"] - r["ic_bas"]], color=NAVY, thickness=2),
                                 showlegend=False, hovertemplate=f"%{{x:.2f}} {unit}<extra></extra>"))
    fig.add_vline(x=0, line_color=GREY, line_dash="dot")
    fig.update_layout(title=dict(text=title, font=dict(color=NAVY, size=15)), height=110 + 60 * len(rows),
                      margin=dict(l=10, r=10, t=40, b=10), xaxis_title=unit, plot_bgcolor="white",
                      font=dict(family="Inter, sans-serif", color=NAVY))
    return fig


def decision_box(dec):
    color = {"Étendre": "green", "Arrêter": "red"}.get(dec["decision"].split()[0], "orange")
    st.markdown(f"### :{color}[{dec['decision']}]")
    for r in dec["raisons"]:
        st.markdown(f"- {r}")


st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');
html, body, [class*="css"], .stMarkdown, .stMetric, button, input, select { font-family: 'Inter', sans-serif; }
.block-container { padding-top: 0 !important; max-width: 1250px; }
header[data-testid="stHeader"] { background: transparent; }
.ma-banner { background: #105B85; color: #fff; margin: 0 -4rem 1.6rem -4rem; padding: 1.6rem 4rem 1.3rem 4rem; }
.ma-banner h1 { color: #fff; font-size: 2rem; font-weight: 700; margin: 0; padding: 0; }
.ma-banner p { color: #DCE8F0; margin: .25rem 0 0 0; font-size: 1rem; }
h2, h3 { color: #0A3D5C !important; font-weight: 600 !important; }
[data-testid="stMetric"] { background: #fff; border-radius: 10px; border-top: 4px solid #105B85;
  padding: .9rem 1.1rem; box-shadow: 0 1px 3px rgba(10,61,92,.08); }
[data-testid="stMetricValue"] { color: #105B85; font-weight: 700; }
[data-testid="stPlotlyChart"], [data-testid="stDataFrame"] { background: #fff; border-radius: 10px;
  padding: .6rem; box-shadow: 0 1px 3px rgba(10,61,92,.08); }
[data-testid="stSidebar"] { background: #fff; border-right: 1px solid #E3E8EC; }
[data-testid="stSidebar"] [data-testid="stAlert"] { background: #EAF1F6; color: #0A3D5C; }
.ma-foot { color: #9AA5AD; font-size: .8rem; margin-top: 2rem; }
</style>
<div class="ma-banner"><h1>Campaign Decision Copilot</h1>
<p>Mesurer l'effet réel d'une campagne · comprendre ce qu'elle a vraiment rapporté · décider de la suite</p></div>
""", unsafe_allow_html=True)

case = st.sidebar.radio("Campagne à analyser",
                        ["Importer mes données",
                         "Réveil Atlas : clients tirés au sort", "Look Complet : pilote régional",
                         "Hillstrom : vraie campagne e-mail, 64 000 clients",
                         "Newsletter Ramadan : sans groupe témoin",
                         "Assistant : quelle méthode pour ma campagne ?"])
if not case.startswith("Assistant"):
    st.sidebar.markdown("**Méthode choisie par l'outil**")

if case.startswith("Importer"):
    st.sidebar.info("Chargez un fichier : l'outil reconnaît la situation et choisit la méthode.")
    st.subheader("1. Vos données")
    examples = {"Aucun": None, "Exemple : clients tirés au sort (Réveil Atlas)": "data/exemple_clients.csv",
                "Exemple : villes pilotes et témoins (Look Complet)": "data/exemple_zones.csv",
                "Exemple : ventes quotidiennes sans témoin (newsletter)": "data/exemple_serie.csv",
                "Exemple : vraie campagne e-mail (Hillstrom)": "data/hillstrom.csv"}
    up = st.file_uploader("Fichier CSV ou Excel", type=["csv", "xlsx"])
    ex = st.selectbox("… ou un fichier d'exemple", list(examples), index=1)
    if up is not None:
        data = pd.read_excel(up) if up.name.endswith("xlsx") else pd.read_csv(up)
        source = up.name
    elif examples[ex]:
        data = pd.read_csv(examples[ex])
        source = ex
    else:
        st.stop()
    st.dataframe(data.head(), use_container_width=True)

    st.subheader("2. Le rôle de chaque colonne")
    st.caption("L'outil propose un rôle pour chaque colonne ; corrigez si besoin.")
    guess = guess_columns(data)
    roles = {"group": "Groupe (offre / témoin)", "exposed": "Exposé à la campagne (oui/non)", "date": "Date ou période",
             "zone": "Zone (région, magasin)", "converted": "A acheté (0/1)", "revenue": "Chiffre d'affaires",
             "margin": "Marge", "opened": "A ouvert / cliqué"}
    cols = ["—"] + list(data.columns)
    m, grid = {}, st.columns(4)
    for i, (role, label) in enumerate(roles.items()):
        pick = grid[i % 4].selectbox(label, cols, index=cols.index(guess[role]) if role in guess else 0,
                                   key=f"{role}|{source}")
        if pick != "—":
            m[role] = pick
    if not (m.get("group") or m.get("exposed")):
        st.info("Indiquez au moins la colonne de groupe ou d'exposition.")
        st.stop()
    others = [c for c in data.columns if c not in m.values() and pd.api.types.is_numeric_dtype(data[c])
              and data[c].nunique() > 2]
    covs = st.multiselect("Caractéristiques des clients avant la campagne (pour vérifier ou corriger)", others,
                          default=others[:4], key=f"covs|{source}")

    st.subheader("3. Ce que l'outil reconnaît")
    design = detect_design(data, m)
    if design["situation"] == "clients":
        a_, b_ = st.columns(2)
        randomized = a_.radio("Les groupes ont-ils été tirés au sort ?", ["Oui", "Non", "Je ne sais pas"],
                              key=f"rnd|{source}") != "Non"
        gcol = m.get("group") or m.get("exposed")
        guessed, _ = guess_control(data, gcol)
        options = list(map(str, data[gcol].dropna().unique())) + ["Aucun témoin"]
        default = options.index(str(guessed)) if guessed is not None else len(options) - 1
        pick = b_.selectbox("Quel groupe est le témoin ?", options, index=default, key=f"ctrl|{source}",
                            help="Proposé par l'outil d'après le nom ou la taille des groupes ; corrigez si besoin.")
        m["randomized"] = randomized
        if pick != "Aucun témoin":
            m["control"] = data[gcol].dropna().unique()[options.index(pick)]
        design = detect_design(data, m)
    names = {"ab": "Test A/B", "ipw": "Score de propension", "offres": "Comparaison des offres entre zones", "did": "Différence de différences",
             "its": "Série contrefactuelle", "synth": "Contrôle synthétique", "event": "Étude d'événement",
             "iv": "Effet sur les ouvreurs (variable instrumentale)", "uplift": "Ciblage par uplift"}
    for r_ in design["raisons"]:
        st.markdown(f"- {r_}")
    st.success(f"Méthode principale : **{names[design['principale']]}**"
               + (f" · compléments : {', '.join(names[c] for c in design['complements'])}" if design["complements"] else ""))
    if design["principale"] == "its":
        event = st.checkbox("Un événement (fêtes, Ramadan, soldes, rentrée) a eu lieu pendant la campagne")

    st.subheader("4. Résultats")
    res = auto_run(data, m, design, covariates=tuple(covs))
    for a in res["alertes"]:
        st.warning(a)
    if design["principale"] == "ab":
        e = res["effets"]
        conv = e[e["indicateur"] == "taux de conversion"]
        st.plotly_chart(ci_chart([{"label": r.groupe, "effet": 100 * r.effet, "ic_bas": 100 * r.ic_bas,
                                   "ic_haut": 100 * r.ic_haut} for r in conv.itertuples()],
                                 "Conversion en plus par rapport au témoin", "points"), use_container_width=True)
        st.dataframe(e.round(3), use_container_width=True)
        if "effet_ouvreurs" in res:
            iv = res["effet_ouvreurs"]
            st.markdown(f"Effet sur ceux qui ont vraiment vu le message : **{100 * iv['effet_sur_exposes']:+.1f} points** "
                        f"[{100 * iv['ic_bas']:.1f} ; {100 * iv['ic_haut']:.1f}] ({100 * iv['taux_exposition']:.0f} % d'ouverture).")
    elif design["principale"] == "offres":
        o = res["offres"]
        best = o.iloc[0]
        st.markdown(f"Meilleure offre : **{best['offre']}** ({res['indicateur']} moyen : {best['moyenne']:.2f}).")
        st.plotly_chart(ci_chart([{"label": f"Offre {r.offre}", "effet": r.ecart_vs_reference, "ic_bas": r.ic_bas,
                                   "ic_haut": r.ic_haut} for r in o.itertuples()],
                                 f"Écart avec l'offre {o.sort_values('offre').iloc[0]['offre']}, à semaine égale",
                                 res["indicateur"]), use_container_width=True)
        st.dataframe(o.round(3), use_container_width=True)
    elif design["principale"] == "ipw":
        e = res["effet"]
        a_, b_ = st.columns(2)
        a_.metric("Comparaison naïve", f"{e['comparaison_naive']:+.3f}")
        b_.metric("Entre clients comparables", f"{e['effet']:+.3f}", help=f"IC 95 % : {e['ic_bas']:.3f} à {e['ic_haut']:.3f}")
    elif design["principale"] == "did":
        e, stdy = res["effet"], res["etude"]
        st.markdown(f"Effet : **{e['effet']:+.2f}** par zone et par période [{e['ic_bas']:.2f} ; {e['ic_haut']:.2f}], "
                    f"p = {e['p_value']:.3f}.")
        fig = go.Figure(go.Scatter(x=stdy["periode"], y=stdy["ecart"], mode="markers+lines", line=dict(color=TEAL),
                                   error_y=dict(type="data", symmetric=False, array=stdy["ic_haut"] - stdy["ecart"],
                                                arrayminus=stdy["ecart"] - stdy["ic_bas"], color=GREY)))
        fig.add_hline(y=0, line_dash="dot", line_color=GREY)
        fig.update_layout(title="Écart zones touchées − zones témoins, période par période", height=320,
                          plot_bgcolor="white", margin=dict(t=40, b=10))
        st.plotly_chart(fig, use_container_width=True)
        if "sensibilite" in res:
            sv = res["sensibilite"]
            st.markdown(f"Sans les périodes inhabituelles : {sv['sans']['effet']:+.2f} "
                        f"[{sv['sans']['ic_bas']:.2f} ; {sv['sans']['ic_haut']:.2f}].")
    else:
        e, sr = res["effet"], res["serie"]
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=sr["periode"], y=sr["reel"], name="Réel", line=dict(color=CORAL)))
        fig.add_trace(go.Scatter(x=sr["periode"], y=sr["prevu"], name="Prévu sans campagne", line=dict(color=NAVY, dash="dash")))
        fig.update_layout(height=320, plot_bgcolor="white", margin=dict(t=10, b=10))
        st.plotly_chart(fig, use_container_width=True)
        st.markdown(f"Écart cumulé : **{e['effet_cumule']:+,.0f}** [{e['ic_bas']:,.0f} ; {e['ic_haut']:,.0f}], "
                    f"soit {100 * e['effet_relatif']:+.1f} %.".replace(",", " "))
        if event:
            st.error("Un événement a eu lieu pendant la campagne : sans groupe de comparaison, impossible de séparer "
                     "son effet de celui de la campagne. Ajoutez une série non touchée (clients non abonnés, autre "
                     "région) ou gardez un groupe témoin la prochaine fois.")

elif not case.startswith(("Hillstrom", "Assistant")) and not ATLAS_AVAILABLE:
    st.info("Cette page utilise la base Maison Atlas du cours (ESITH), qui n'est pas publiée. "
            "Utilisez « Importer mes données » avec les fichiers d'exemple, ou la page Hillstrom.")

elif case.startswith("Réveil"):
    st.sidebar.info("Les clients ont été tirés au sort entre offres et témoin → **test A/B**.")
    df = load_case("ab")
    budget = st.sidebar.number_input("Budget de création (MAD)", value=25000, step=1000)

    st.subheader("1. Le test est-il fiable ?")
    split = check_split(df, "offer", {"Offre A (-20 %)": .4, "Offre B (livraison)": .4, "Témoin": .2})
    bal = check_balance(df.dropna(subset=["age"]), "offer", "Témoin", ["age", "recency_days", "orders_12m"])
    c1, c2 = st.columns(2)
    c1.metric("Répartition 40 / 40 / 20 respectée", "Oui" if not split["alerte"] else "Non",
              help=f"Test du khi-deux, p = {split['p_value']:.2f}")
    c2.metric("Groupes comparables avant la campagne", "Oui" if not bal["desequilibre"].any() else "Non",
              help="Écart standardisé < 0,1 sur l'âge, l'ancienneté du dernier achat et le nombre de commandes")

    st.subheader("2. Quel est l'effet réel ?")
    res = measure_ab(df, "offer", "Témoin")
    conv = res[res["indicateur"] == "taux de conversion"]
    marg = res[res["indicateur"] == "margin par client"]
    a, b = st.columns(2)
    a.plotly_chart(ci_chart([{"label": r.groupe, "effet": 100 * r.effet, "ic_bas": 100 * r.ic_bas,
                              "ic_haut": 100 * r.ic_haut} for r in conv.itertuples()],
                            "Acheteurs en plus par rapport au témoin", "points"), use_container_width=True)
    b.plotly_chart(ci_chart([{"label": r.groupe, "effet": r.effet, "ic_bas": r.ic_bas, "ic_haut": r.ic_haut}
                             for r in marg.itertuples()],
                            "Marge en plus par client (retours déduits)", "MAD"), use_container_width=True)

    st.subheader("3. Ce que la mesure classique ne montre pas")
    for offer in ["Offre A (-20 %)", "Offre B (livraison)"]:
        w = windfall(df, "offer", offer, "Témoin", discount="discount")
        msg = (f"**{offer}** : {100 * w['part_acheteurs_aubaine']:.0f} % des acheteurs auraient acheté sans la campagne")
        if w["remises_offertes"] > 0:
            msg += f", soit {fmt_mad(w['remises_perdues_en_aubaine'])} de remises données sans contrepartie"
        st.markdown(msg + ".")

    with st.expander("Méthodes complémentaires : effet sur les ouvreurs, précision, seuil des 120 jours"):
        bb = df[df["offer"].isin(["Offre B (livraison)", "Témoin"])].copy()
        bb["assigned"] = (bb["offer"] != "Témoin").astype(int)
        bb["ouvert"] = bb["ouvert"].fillna(0)
        bb["age"] = bb["age"].fillna(bb["age"].median())
        iv = complier_effect(bb, "converted", "assigned", "ouvert")
        st.markdown(f"**Effet sur ceux qui ont ouvert l'e-mail (variable instrumentale)** : seuls "
                    f"{100 * iv['taux_exposition']:.0f} % ont ouvert. Pour eux, l'offre B augmente l'achat de "
                    f"**{100 * iv['effet_sur_exposes']:.0f} points** [{100 * iv['ic_bas']:.0f} ; {100 * iv['ic_haut']:.0f}]. "
                    f"C'est ce que gagnerait une campagne qui serait ouverte par tous.")
        an = regression_adjusted(bb, "margin", "assigned", ["recency_days", "orders_12m", "revenue_12m", "age"])
        st.markdown(f"**Test ajusté (ANCOVA)** : marge en plus {an['effet']:.1f} MAD [{an['ic_bas']:.1f} ; "
                    f"{an['ic_haut']:.1f}]. L'historique des clients endormis ne réduit pas l'incertitude ici.")
        rd = rdd_table()
        st.markdown(f"**Seuil des 120 jours (régression sur discontinuité)** : clients juste éligibles vs juste "
                    f"non éligibles : {100 * rd['effet']:+.1f} points [{100 * rd['ic_bas']:.1f} ; {100 * rd['ic_haut']:.1f}], "
                    f"sur {rd['n']} clients. Trop peu de clients autour du seuil pour conclure : le test A/B reste la référence.")

    st.subheader("4. Bilan et décision")
    cols = st.columns(2)
    for col, offer in zip(cols, ["Offre A (-20 %)", "Offre B (livraison)"]):
        g = df[df["offer"] == offer]
        m = marg[marg["groupe"] == offer].iloc[0]
        eco = campaign_economics(m.effet, m.ic_bas, m.ic_haut, len(g), g["contact_cost"].sum(), budget / 2)
        with col:
            st.markdown(f"#### {offer}")
            st.metric("Bilan net sur la marge", fmt_mad(eco["bilan_net"]),
                      help=f"Fourchette à 95 % : {fmt_mad(eco['bilan_bas'])} à {fmt_mad(eco['bilan_haut'])}")
            st.caption(f"Fourchette : {fmt_mad(eco['bilan_bas'])} à {fmt_mad(eco['bilan_haut'])}")
            decision_box(recommend(conv[conv["groupe"] == offer].iloc[0], eco))

    st.subheader("5. Préparer le prochain test")
    base = df[df["offer"] == "Témoin"]["converted"].mean()
    mde = minimum_detectable_effect(base, 2025, 1010)
    target = st.slider("Hausse minimale à détecter (points)", 0.5, 5.0, 2.0, 0.5)
    ss = sample_size_proportion(base, target / 100, control_share=0.2)
    st.markdown(f"Ce test pouvait détecter un effet d'au moins **{100 * mde:.1f} points**. "
                f"Pour détecter **{target:.1f} points** avec 20 % de témoin, il faut **{ss['total']:,} clients**"
                f" ({ss['traites']:,} contactés, {ss['temoins']:,} témoins).".replace(",", " "))

elif case.startswith("Hillstrom"):
    st.sidebar.info("Vraie campagne d'un distributeur américain : 64 000 clients tirés au sort → **test A/B**, "
                    "puis **ciblage par uplift**.")
    h = load_hillstrom()
    st.subheader("1. Effet de chaque e-mail")
    res = measure_ab(h, "segment", "No E-Mail", converted="visit", value_cols=("spend",))
    vis = res[res["indicateur"] == "taux de conversion"]
    st.plotly_chart(ci_chart([{"label": r.groupe, "effet": 100 * r.effet, "ic_bas": 100 * r.ic_bas,
                               "ic_haut": 100 * r.ic_haut} for r in vis.itertuples()],
                             "Visites du site en plus par rapport au groupe sans e-mail", "points"),
                    use_container_width=True)

    st.subheader("2. Qui cibler ?")
    st.markdown("Un modèle prédit, client par client, combien l'e-mail Homme augmente sa probabilité de visite. "
                "On contacte d'abord les clients les plus réceptifs.")
    curve = hillstrom_curve()
    value = st.sidebar.number_input("Valeur d'une visite (USD)", value=3.0, step=0.5)
    cost = st.sidebar.number_input("Coût d'un e-mail (USD)", value=0.10, step=0.05)
    curve["net"] = curve["gain_total"] * value - cost * curve["clients"]
    curve["net_hasard"] = curve["gain_si_hasard"] * value - cost * curve["clients"]
    best = curve.loc[curve["net"].idxmax()]
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=100 * curve["part_ciblee"], y=curve["net"], name="Ciblage par le modèle",
                             line=dict(color=TEAL, width=3)))
    fig.add_trace(go.Scatter(x=100 * curve["part_ciblee"], y=curve["net_hasard"], name="Clients pris au hasard",
                             line=dict(color=GREY, dash="dash")))
    fig.add_trace(go.Scatter(x=[100 * best["part_ciblee"]], y=[best["net"]], mode="markers",
                             marker=dict(size=13, color=CORAL), name="Meilleur ciblage"))
    fig.update_layout(height=360, plot_bgcolor="white", xaxis_title="% de clients contactés",
                      yaxis_title="Gain net (USD)", margin=dict(t=20, b=10))
    st.plotly_chart(fig, use_container_width=True)
    full = curve.iloc[-1]
    half = curve.iloc[(curve["part_ciblee"] - 0.5).abs().idxmin()]
    marginal = (full["gain_total"] - half["gain_total"]) / (full["clients"] - half["clients"])
    if best["part_ciblee"] < 0.99:
        st.markdown(f"Contacter les **{100 * best['part_ciblee']:.0f} %** les plus réceptifs rapporte "
                    f"**{best['net']:,.0f} USD**, contre **{full['net']:,.0f} USD** en contactant tout le monde, "
                    f"avec {100 * (1 - best['part_ciblee']):.0f} % d'e-mails en moins.".replace(",", " "))
    else:
        st.markdown(f"À ce coût, **contacter tout le monde reste le plus rentable** : même les clients les moins "
                    f"réceptifs rapportent plus que leur e-mail ne coûte. Le ciblage devient rentable dès que le coût "
                    f"d'un contact dépasse environ **{value * marginal:.2f} USD** (SMS, courrier, remise).")
    top = curve.iloc[(curve["part_ciblee"] - 0.1).abs().idxmin()]
    st.caption(f"Les 10 % de clients les plus réceptifs réagissent {top['effet_par_client'] / full['effet_par_client']:.1f} "
               f"fois plus que la moyenne.")

elif case.startswith("Newsletter"):
    st.sidebar.info("Tous les abonnés ont reçu la newsletter : pas de témoin tiré au sort → "
                    "**série contrefactuelle** et **pondération par score de propension**.")
    nl, daily = newsletter_data()
    st.subheader("1. Que seraient devenues les ventes sans la newsletter ?")
    cf = counterfactual_series(daily, "date", "abonnes", ["non_abonnes"], pd.Timestamp("2026-02-20"))
    t = cf["trajectoire"]
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=t["date"], y=t["reel"], name="Abonnés (réel)", line=dict(color=CORAL)))
    fig.add_trace(go.Scatter(x=t["date"], y=t["prevu"], name="Prévu sans newsletter", line=dict(color=NAVY, dash="dash")))
    fig.update_layout(height=320, plot_bgcolor="white", yaxis_title="CA par abonné (MAD / jour)", margin=dict(t=10, b=10))
    st.plotly_chart(fig, use_container_width=True)
    st.markdown(f"Chiffre d'affaires en plus par abonné sur la campagne : **{cf['effet_cumule']:+.1f} MAD** "
                f"[{cf['ic_bas']:.1f} ; {cf['ic_haut']:.1f}], soit {100 * cf['effet_relatif']:+.1f} %.")
    if cf["r2_avant"] < 0.5:
        st.warning(f"Le modèle n'explique que {100 * cf['r2_avant']:.0f} % des variations avant la campagne : "
                   "le résultat est indicatif, pas une preuve. Pour la prochaine newsletter, garder 10 % d'abonnés en témoin.")
    st.subheader("2. Abonnés contre non-abonnés : attention au biais de sélection")
    ip = propensity_weighting(nl, "bought", "recu", ["age", "niveau_fidelite", "application_installee", "rev12", "n12", "canal_prefere"])
    c1_, c2_ = st.columns(2)
    c1_.metric("Comparaison naïve", f"{100 * ip['comparaison_naive']:+.1f} points")
    c2_.metric("Après repondération (IPW)", f"{100 * ip['effet']:+.1f} points",
               help=f"IC 95 % : {100 * ip['ic_bas']:.1f} à {100 * ip['ic_haut']:.1f}")
    st.markdown("Les abonnés sont des clients plus engagés : ils achètent plus, newsletter ou pas. "
                f"En comparant des clients semblables, l'effet réel est environ "
                f"**{ip['comparaison_naive'] / ip['effet']:.0f} fois plus faible** que la comparaison naïve.")

elif case.startswith("Assistant"):
    st.subheader("Décrivez votre campagne")
    rnd = st.radio("Les clients ont-ils été tirés au sort entre campagne et témoin ?", ["Oui", "Non"]) == "Oui"
    zones = st.checkbox("Certaines zones (régions, magasins) n'ont pas eu la campagne")
    nz = st.number_input("Nombre de zones touchées", 0, 50, 2) if zones else 0
    seuil = st.checkbox("La cible est définie par un seuil (ancienneté, montant, âge…)")
    expo = st.checkbox("On sait qui a réellement vu le message (ouverture, clic)")
    untreated = st.checkbox("Des clients non exposés existent, sans tirage au sort") if not rnd else False
    mmm = st.checkbox("Plusieurs canaux financés depuis au moins 2 ans (TV, digital, promo…)")
    n = st.number_input("Nombre de clients concernés", 0, 10_000_000, 5000, step=1000)
    st.subheader("Méthodes recommandées")
    for key, name, why in advise(rnd, zones, nz, seuil, expo, untreated, mmm, n):
        st.markdown(f"**{name}** : {why}")

else:
    st.sidebar.info("Deux régions pilotes, sans tirage au sort → **différence de différences** entre villes.")
    panel = load_case("did")
    budget = st.sidebar.number_input("Budget de la campagne (MAD)", value=60000, step=1000)
    weeks = int(panel["post"].sum() / panel["ville"].nunique())

    st.subheader("1. Évolution des villes pilotes et des autres")
    metric = st.selectbox("Indicateur", ["margin_per_client", "revenue_per_client", "orders_per_client"],
                          format_func={"margin_per_client": "Marge par client actif",
                                       "revenue_per_client": "Chiffre d'affaires par client actif",
                                       "orders_per_client": "Commandes par client actif"}.get)
    trend = panel.groupby(["week", "treated"]).apply(lambda g: (g[metric] * g["clients"]).sum() / g["clients"].sum(),
                                                     include_groups=False).unstack()
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=trend.index, y=trend[True], name="Villes pilotes", line=dict(color=CORAL, width=3)))
    fig.add_trace(go.Scatter(x=trend.index, y=trend[False], name="Autres villes", line=dict(color=NAVY, width=3)))
    start = panel.loc[panel["post"], "week"].min()
    fig.add_vrect(x0=start - .5, x1=start + weeks - .5, fillcolor=TEAL, opacity=.12, line_width=0,
                  annotation_text="Campagne", annotation_position="top left")
    fig.update_layout(height=340, plot_bgcolor="white", xaxis_title="Semaine", margin=dict(t=20, b=10))
    st.plotly_chart(fig, use_container_width=True)

    base_panel = panel[~panel["after"]]
    r = measure_did(base_panel, "ville", "week", metric)
    st.subheader("2. Le résultat est-il fiable ?")
    study = event_study(base_panel, "ville", "week", metric)
    flagged = suspicious_pre_periods(study)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=study["periode"], y=study["ecart"], mode="markers+lines", line=dict(color=TEAL),
                             error_y=dict(type="data", symmetric=False, array=study["ic_haut"] - study["ecart"],
                                          arrayminus=study["ecart"] - study["ic_bas"], color=GREY),
                             showlegend=False))
    for f in flagged:
        fig.add_annotation(x=f, y=study.set_index("periode").loc[f, "ecart"], text="Semaine suspecte",
                           showarrow=True, arrowcolor=CORAL, font=dict(color=CORAL))
    fig.add_hline(y=0, line_color=GREY, line_dash="dot")
    fig.add_vline(x=start - .5, line_color=NAVY)
    fig.update_layout(title="Écart villes pilotes − autres villes, semaine par semaine", height=320,
                      plot_bgcolor="white", xaxis_title="Semaine", margin=dict(t=40, b=10))
    st.plotly_chart(fig, use_container_width=True)
    if flagged:
        sens = sensitivity(base_panel, "ville", "week", metric, flagged)
        a, b_ = sens["avec"], sens["sans"]
        same_sign = (a["ic_bas"] > 0) == (b_["ic_bas"] > 0) and (a["ic_haut"] < 0) == (b_["ic_haut"] < 0)
        st.warning(f"Semaine {', '.join(map(str, flagged))} : écart inhabituel juste avant le lancement "
                   f"(événement local, rentrée ?). Mesure refaite sans cette semaine : "
                   f"{a['effet']:.1f} → {b_['effet']:.1f} par client et par semaine. "
                   + ("La conclusion ne change pas." if same_sign else "La conclusion change : prudence."))
    c1, c2 = st.columns(2)
    c1.metric("Tendances parallèles avant la campagne", "Oui" if not r["tendances_paralleles"]["alerte"] else "Non",
              help=f"p = {r['tendances_paralleles']['p_value']:.2f}")
    c2.metric("Test placebo (fausse campagne)", "Aucun effet fictif" if not r["placebo"]["alerte"] else "Effet fictif détecté",
              help=f"p = {r['placebo']['p_value']:.2f}")

    st.subheader("3. Effet de la campagne, puis après la campagne")
    pf = pull_forward(panel, "ville", "week", metric, "treated", "post", "after")
    st.plotly_chart(ci_chart([{"label": "Pendant la campagne", **{k: r[k] for k in ("effet", "ic_bas", "ic_haut")}},
                              {"label": "Après (achats avancés ?)", **{k: pf[k] for k in ("effet", "ic_bas", "ic_haut")}}],
                             "Écart par client et par semaine, villes pilotes vs autres", "par semaine"),
                    use_container_width=True)

    with st.expander("Contrôle synthétique : une « zone jumelle » des villes pilotes"):
        pp = base_panel.copy()
        pp["unit"] = pp["ville"].where(~pp["treated"], "Villes pilotes")
        agg = pp.groupby(["unit", "week"]).apply(lambda g: (g[metric] * g["clients"]).sum() / g["clients"].sum(),
                                                 include_groups=False).rename("v").reset_index()
        sc = synthetic_control(agg, "Villes pilotes", "week", "unit", "v", start)
        t = sc["trajectoire"]
        f2 = go.Figure()
        f2.add_trace(go.Scatter(x=t.index, y=t["reel"], name="Villes pilotes", line=dict(color=CORAL, width=3)))
        f2.add_trace(go.Scatter(x=t.index, y=t["synthetique"], name="Zone jumelle", line=dict(color=NAVY, dash="dash")))
        f2.add_vline(x=start - .5, line_color=GREY)
        f2.update_layout(height=300, plot_bgcolor="white", margin=dict(t=10, b=10))
        st.plotly_chart(f2, use_container_width=True)
        poids = ", ".join(f"{k} {100 * v:.0f} %" for k, v in sc["poids"].items() if v > 0.01)
        st.markdown(f"Zone jumelle : {poids}. Écart moyen après lancement : **{sc['ecart_moyen_apres']:+.1f}** par "
                    f"client et par semaine ; seules {100 * sc['p_value_placebo']:.0f} % des villes témoins font un écart aussi grand.")

    st.subheader("4. Bilan et décision")
    rm = measure_did(panel[~panel["after"]], "ville", "week", "margin_per_client")
    n_clients = int(panel.loc[panel["treated"]].groupby("ville")["clients"].first().sum())
    eco = campaign_economics(rm["effet"] * weeks, rm["ic_bas"] * weeks, rm["ic_haut"] * weeks, n_clients, 0, budget)
    st.metric("Bilan net sur la marge", fmt_mad(eco["bilan_net"]))
    st.caption(f"Fourchette : {fmt_mad(eco['bilan_bas'])} à {fmt_mad(eco['bilan_haut'])} · {n_clients} clients actifs touchés")
    alerts = [m for m, flag in [("Les tendances avant campagne divergent.", rm["tendances_paralleles"]["alerte"]),
                                ("Le test placebo trouve un effet fictif.", rm["placebo"]["alerte"])] if flag]
    decision_box(recommend(None, eco, alerts))

st.markdown('<div class="ma-foot">Sara Oulcaid · Campaign Decision Copilot · méthodes : test A/B, ANCOVA, variable instrumentale, '
            'différence de différences, contrôle synthétique, discontinuité, score de propension, série contrefactuelle, uplift</div>',
            unsafe_allow_html=True)
