import numpy as np
import pandas as pd
from copilot.methods_extra import (complier_effect, propensity_weighting, regression_discontinuity,
                                   synthetic_control, regression_adjusted)
from copilot.auto import guess_columns, detect_design
from copilot.planning import sample_size_proportion, minimum_detectable_effect

rng = np.random.default_rng(1)


def test_ipw_removes_selection_bias():
    n = 20000
    engaged = rng.random(n)
    exposed = (rng.random(n) < 0.2 + 0.6 * engaged).astype(int)
    bought = (rng.random(n) < 0.05 + 0.3 * engaged + 0.03 * exposed).astype(int)
    df = pd.DataFrame({"engaged": engaged, "exposed": exposed, "bought": bought})
    r = propensity_weighting(df, "bought", "exposed", ["engaged"])
    assert r["comparaison_naive"] > 0.08
    assert r["ic_bas"] < 0.03 < r["ic_haut"]


def test_iv_recovers_effect_on_openers():
    n = 30000
    assigned = rng.integers(0, 2, n)
    opened = assigned * (rng.random(n) < 0.25)
    bought = (rng.random(n) < 0.10 + 0.20 * opened).astype(int)
    df = pd.DataFrame({"a": assigned, "o": opened, "b": bought})
    r = complier_effect(df, "b", "a", "o")
    assert r["ic_bas"] < 0.20 < r["ic_haut"]


def test_rdd_detects_jump_at_threshold():
    x = rng.uniform(60, 180, 20000)
    y = (rng.random(len(x)) < 0.10 + 0.0005 * (x - 120) + 0.08 * (x >= 120)).astype(int)
    r = regression_discontinuity(pd.DataFrame({"x": x, "y": y}), "x", 120, "y", 40)
    assert r["ic_bas"] < 0.08 < r["ic_haut"]


def test_synthetic_control_tracks_treated_unit_before_launch():
    rows = []
    base = {f"z{i}": rng.normal(100, 5) for i in range(8)}
    trend = np.cumsum(rng.normal(0, 1, 20))
    for t in range(20):
        for z, b in base.items():
            rows.append({"t": t, "u": z, "v": b + trend[t] + rng.normal(0, .5)})
        treated = 0.5 * base["z0"] + 0.5 * base["z1"] + trend[t] + (10 if t >= 14 else 0)
        rows.append({"t": t, "u": "T", "v": treated + rng.normal(0, .5)})
    r = synthetic_control(pd.DataFrame(rows), "T", "t", "u", "v", 14)
    assert 7 < r["ecart_moyen_apres"] < 13
    assert r["rmse_avant"] < 2


def test_ancova_matches_simple_difference_on_average():
    n = 10000
    t = rng.integers(0, 2, n)
    hist = rng.normal(50, 10, n)
    y = hist + 5 * t + rng.normal(0, 5, n)
    r = regression_adjusted(pd.DataFrame({"y": y, "t": t, "h": hist}), "y", "t", ["h"])
    assert r["ic_bas"] < 5 < r["ic_haut"] and r["ic_haut"] - r["ic_bas"] < 0.6


def test_auto_detection():
    clients = pd.DataFrame({"client": range(100), "groupe": ["offre"] * 80 + ["témoin"] * 20,
                            "achat": rng.integers(0, 2, 100), "ca": rng.random(100)})
    m = guess_columns(clients)
    assert m["group"] == "groupe" and detect_design(clients, m)["principale"] == "ab"

    zones = pd.DataFrame([{"semaine": w, "ville": v, "ventes": 1.0, "campagne": int(v in "AB" and w >= 5)}
                          for w in range(10) for v in "ABCDE"])
    m = guess_columns(zones)
    assert detect_design(zones, m)["principale"] == "did"

    all_zones = zones.assign(campagne=(zones["semaine"] >= 5).astype(int))
    assert detect_design(all_zones, guess_columns(all_zones))["principale"] == "its"


def test_sample_size_is_consistent_with_detectable_effect():
    ss = sample_size_proportion(0.12, 0.02, control_share=0.5)
    mde = minimum_detectable_effect(0.12, ss["traites"], ss["temoins"])
    assert abs(mde - 0.02) < 0.003
