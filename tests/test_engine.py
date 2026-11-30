import numpy as np
import pandas as pd
from copilot import measure_ab, measure_did

rng = np.random.default_rng(0)


def test_ab_recovers_known_lift():
    n = 20000
    group = rng.choice(["offre", "temoin"], n)
    p = np.where(group == "offre", 0.15, 0.10)
    converted = rng.random(n) < p
    df = pd.DataFrame({"g": group, "converted": converted.astype(int),
                       "revenue": converted * 100.0, "margin": converted * 40.0})
    r = measure_ab(df, "g", "temoin").set_index("indicateur")
    assert r.loc["taux de conversion", "ic_bas"] < 0.05 < r.loc["taux de conversion", "ic_haut"]


def test_did_recovers_known_effect_and_ignores_common_shock():
    rows = []
    for u in range(20):
        treated = u < 8
        base = rng.normal(100, 10)
        for t in range(12):
            post = t >= 8
            y = base + 3 * t + (15 if post else 0) + (5 if treated and post else 0) + rng.normal(0, 1)
            rows.append({"u": u, "t": t, "y": y, "treated": treated, "post": post})
    r = measure_did(pd.DataFrame(rows), "u", "t", "y")
    assert r["ic_bas"] < 5 < r["ic_haut"]
    assert not r["tendances_paralleles"]["alerte"]
