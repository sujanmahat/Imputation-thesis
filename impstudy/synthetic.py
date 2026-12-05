"""Synthetic stand-in shaped like the raw Adult data (for offline tests)."""
import numpy as np
import pandas as pd


def make_raw_adult(n=2000, seed=0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    age = rng.integers(17, 90, n)
    edu_num = rng.integers(1, 17, n)
    hours = np.clip(rng.normal(40, 12, n), 1, 99).round()
    cg = np.where(rng.random(n) < 0.08, rng.integers(500, 99999, n), 0)
    cl = np.where(rng.random(n) < 0.05, rng.integers(100, 4000, n), 0)
    score = 0.04 * age + 0.3 * edu_num + 0.03 * hours + (cg > 0) * 1.5 - 5.5
    y = rng.random(n) < 1 / (1 + np.exp(-score))
    pick = lambda opts: rng.choice(opts, n)
    workclass = pick([" Private", " Self-emp", " Gov", " Never-worked"]).astype(object)
    occupation = pick([" Sales", " Tech-support", " Craft-repair", " Exec-managerial"]).astype(object)
    country = np.where(rng.random(n) < 0.9, " United-States", " Mexico").astype(object)
    miss = rng.random(n) < 0.06 + 0.05 * (~y)          # not MCAR on purpose
    workclass[miss] = " ?"; occupation[miss] = " ?"
    country[rng.random(n) < 0.02] = " ?"
    df = pd.DataFrame({
        "age": age, "workclass": workclass, "fnlwgt": rng.integers(10000, 500000, n),
        "education": pick([" HS-grad", " Bachelors", " Masters"]), "education-num": edu_num,
        "marital-status": pick([" Married", " Never-married"]), "occupation": occupation,
        "relationship": pick([" Husband", " Not-in-family"]), "race": pick([" White", " Black"]),
        "sex": pick([" Male", " Female"]), "capital-gain": cg, "capital-loss": cl,
        "hours-per-week": hours, "native-country": country,
    })
    labels = np.where(y, ">50K", "<=50K")
    dotted = rng.random(n) < 0.3                       # UCI test file has trailing '.'
    df["income"] = np.where(dotted, labels + ".", labels)
    return df
