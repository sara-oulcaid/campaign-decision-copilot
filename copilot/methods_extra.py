"""Méthodes pour les situations où un simple test A/B n'est pas possible ou pas suffisant."""
import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
from scipy.optimize import minimize
from sklearn.linear_model import LogisticRegression


def regression_adjusted(df, outcome, treated, covariates):
    """Effet A/B corrigé par les caractéristiques des clients (ANCOVA) : même effet, plus précis."""
    f = f"{outcome} ~ {treated} + " + " + ".join(covariates)
    res = smf.ols(f, data=df).fit(cov_type="HC1")
    lo, hi = res.conf_int().loc[treated]
    return {"effet": res.params[treated], "ic_bas": lo, "ic_haut": hi, "p_value": res.pvalues[treated]}


def complier_effect(df, outcome, assigned, exposed):
    """Variable instrumentale : effet sur ceux qui ont vraiment vu le message (ouvreurs), sans biais de sélection."""
    itt = df.loc[df[assigned] == 1, outcome].mean() - df.loc[df[assigned] == 0, outcome].mean()
    take_up = df.loc[df[assigned] == 1, exposed].mean() - df.loc[df[assigned] == 0, exposed].mean()
    late = itt / take_up
    boot = []
    rng = np.random.default_rng(0)
    for _ in range(300):
        s = df.sample(len(df), replace=True, random_state=int(rng.integers(1e9)))
        i = s.loc[s[assigned] == 1, outcome].mean() - s.loc[s[assigned] == 0, outcome].mean()
        t = s.loc[s[assigned] == 1, exposed].mean() - s.loc[s[assigned] == 0, exposed].mean()
        boot.append(i / t)
    naive = df.loc[df[exposed] == 1, outcome].mean() - df.loc[df[assigned] == 0, outcome].mean()
    return {"effet_intention": itt, "taux_exposition": take_up, "effet_sur_exposes": late,
            "ic_bas": np.percentile(boot, 2.5), "ic_haut": np.percentile(boot, 97.5), "comparaison_naive": naive}


def propensity_weighting(df, outcome, exposed, covariates):
    """Exposés vs non-exposés sans tirage au sort : on repondère pour comparer des clients semblables (IPW)."""
    X = pd.get_dummies(df[covariates], drop_first=True).astype(float).fillna(0)
    ps = LogisticRegression(max_iter=2000).fit(X, df[exposed]).predict_proba(X)[:, 1].clip(0.02, 0.98)
    w = np.where(df[exposed] == 1, 1 / ps, 1 / (1 - ps))
    t, c = df[exposed] == 1, df[exposed] == 0
    ate = np.average(df.loc[t, outcome], weights=w[t]) - np.average(df.loc[c, outcome], weights=w[c])
    naive = df.loc[t, outcome].mean() - df.loc[c, outcome].mean()
    rng = np.random.default_rng(0)
    boot = []
    for _ in range(200):
        idx = rng.integers(0, len(df), len(df))
        d, ww = df.iloc[idx], w[idx]
        tt, cc = (d[exposed] == 1).values, (d[exposed] == 0).values
        boot.append(np.average(d[outcome].values[tt], weights=ww[tt]) - np.average(d[outcome].values[cc], weights=ww[cc]))
    overlap = float(((ps > 0.05) & (ps < 0.95)).mean())
    return {"effet": ate, "ic_bas": np.percentile(boot, 2.5), "ic_haut": np.percentile(boot, 97.5),
            "comparaison_naive": naive, "part_clients_comparables": overlap}


def regression_discontinuity(df, running, cutoff, outcome, bandwidth, treated_above=True):
    """Seuil d'éligibilité (ex. 120 jours sans achat) : on compare les clients juste au-dessus et juste en dessous."""
    d = df[(df[running] >= cutoff - bandwidth) & (df[running] < cutoff + bandwidth)].copy()
    d["_x"] = d[running] - cutoff
    d["_d"] = ((d[running] >= cutoff) if treated_above else (d[running] < cutoff)).astype(int)
    d["_w"] = 1 - d["_x"].abs() / bandwidth
    res = smf.wls(f"{outcome} ~ _d + _x + _d:_x", data=d, weights=d["_w"]).fit(cov_type="HC1")
    lo, hi = res.conf_int().loc["_d"]
    return {"effet": res.params["_d"], "ic_bas": lo, "ic_haut": hi, "p_value": res.pvalues["_d"], "n": len(d)}


def _convex_weights(X, y):
    """Poids positifs qui somment à 1 et reproduisent au mieux la zone traitée avant la campagne."""
    k = X.shape[1]
    res = minimize(lambda w: np.sum((y - X @ w) ** 2), np.full(k, 1 / k), method="SLSQP",
                   bounds=[(0, 1)] * k, constraints=({"type": "eq", "fun": lambda w: w.sum() - 1},))
    return res.x


def synthetic_control(series, treated_unit, time, unit, value, first_post):
    """Une zone traitée, peu de zones témoins : on fabrique une « zone jumelle » pondérée qui suit la zone avant."""
    wide = series.pivot(index=time, columns=unit, values=value).sort_index()
    pre = wide.index < first_post
    donors = [c for c in wide.columns if c != treated_unit]
    weights = _convex_weights(wide.loc[pre, donors].values, wide.loc[pre, treated_unit].values)
    synth = wide[donors].values @ weights
    gap = wide[treated_unit].values - synth
    pre_rmse = np.sqrt(np.mean(gap[pre] ** 2))
    placebo = []
    for d in donors:
        others = [c for c in wide.columns if c not in (d, treated_unit)]
        w = _convex_weights(wide.loc[pre, others].values, wide.loc[pre, d].values)
        g = wide[d].values - wide[others].values @ w
        rmse_pre = np.sqrt(np.mean(g[pre] ** 2))
        placebo.append(np.sqrt(np.mean(g[~pre] ** 2)) / max(rmse_pre, 1e-9))
    ratio = np.sqrt(np.mean(gap[~pre] ** 2)) / max(pre_rmse, 1e-9)
    return {"poids": dict(zip(donors, weights.round(3))), "ecart_moyen_apres": gap[~pre].mean(),
            "rmse_avant": pre_rmse, "p_value_placebo": (1 + sum(p >= ratio for p in placebo)) / (1 + len(placebo)),
            "trajectoire": pd.DataFrame({"reel": wide[treated_unit].values, "synthetique": synth}, index=wide.index)}


def counterfactual_series(series, time, treated_col, control_cols, first_post, n_sim=500):
    """Pas de groupe témoin tiré au sort : on prédit la série traitée à partir de séries non touchées
    (approche de type CausalImpact), puis on mesure l'écart cumulé après le lancement."""
    d = series.sort_values(time).reset_index(drop=True)
    pre = d[time] < first_post
    X = sm.add_constant(d[control_cols])
    model = sm.OLS(d.loc[pre, treated_col], X[pre]).fit()
    pred = model.get_prediction(X[~pre]).summary_frame(alpha=0.05)
    actual = d.loc[~pre, treated_col].values
    rng = np.random.default_rng(0)
    sims = rng.multivariate_normal(model.params, model.cov_params(), n_sim) @ X[~pre].values.T
    sims += rng.normal(0, np.sqrt(model.scale), sims.shape)
    cum = actual.sum() - sims.sum(axis=1)
    return {"effet_cumule": actual.sum() - pred["mean"].sum(), "ic_bas": np.percentile(cum, 2.5),
            "ic_haut": np.percentile(cum, 97.5), "r2_avant": model.rsquared,
            "effet_relatif": actual.sum() / pred["mean"].sum() - 1,
            "trajectoire": pd.DataFrame({time: d.loc[~pre, time].values, "reel": actual,
                                         "prevu": pred["mean"].values})}
