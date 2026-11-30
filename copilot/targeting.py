"""Qui cibler : effet de la campagne prédit client par client (uplift), et gain d'un ciblage."""
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.model_selection import KFold


def uplift_scores(df, features, treated_flag, outcome, n_splits=5, seed=0):
    """T-learner en validation croisée : chaque client est noté par des modèles qui ne l'ont pas vu."""
    X = pd.get_dummies(df[features], drop_first=True).astype(float).fillna(0).values
    y, w = df[outcome].values, df[treated_flag].values.astype(bool)
    scores = np.zeros(len(df))
    for train, test in KFold(n_splits, shuffle=True, random_state=seed).split(X):
        models = {}
        for arm in (True, False):
            idx = train[w[train] == arm]
            models[arm] = GradientBoostingRegressor(n_estimators=150, max_depth=3, learning_rate=0.05,
                                                    subsample=0.8, random_state=seed).fit(X[idx], y[idx])
        scores[test] = models[True].predict(X[test]) - models[False].predict(X[test])
    return scores


def targeting_curve(df, score, treated_flag, outcome, cost_per_contact=0.0, steps=20):
    """Gain cumulé si l'on ne contacte que les x % de clients au plus fort score (courbe de Qini)."""
    d = df.assign(_s=score).sort_values("_s", ascending=False).reset_index(drop=True)
    n = len(d)
    rows = []
    for k in np.linspace(0, 1, steps + 1)[1:]:
        top = d.iloc[: int(np.ceil(k * n))]
        t, c = top[top[treated_flag] == 1], top[top[treated_flag] == 0]
        if len(t) < 30 or len(c) < 30:
            continue
        lift = t[outcome].mean() - c[outcome].mean()
        reached = int(k * n)
        rows.append({"part_ciblee": k, "clients": reached, "effet_par_client": lift,
                     "gain_total": lift * reached - cost_per_contact * reached})
    curve = pd.DataFrame(rows)
    overall = curve.iloc[-1]["effet_par_client"]
    curve["gain_si_hasard"] = overall * curve["clients"] - cost_per_contact * curve["clients"]
    return curve
