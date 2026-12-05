"""Timing check: how long does one run take, and what does the full experiment cost?

Run:  python -m impstudy.timing                (real Adult)
      python -m impstudy.timing --synthetic 48842   (offline test)
"""
from __future__ import annotations

import argparse
import logging

import pandas as pd

from . import config as C
from .data import clean_adult, load_adult
from .missingness import inject_mcar, injection_columns
from .pipelines import METHODS, MODELS, fit_and_score, prepare
from .splits import make_split


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rate", type=float, default=0.40, help="worst case = 0.40")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--synthetic", type=int, default=0, help="use N synthetic rows instead of real data")
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    if a.synthetic:
        from .synthetic import make_raw_adult
        X, y = clean_adult(make_raw_adult(a.synthetic))
    else:
        X, y = load_adult()
    Xtr, Xte, ytr, yte = make_split(X, y, a.seed)
    print(f"train={len(Xtr):,}  test={len(Xte):,}  rate={a.rate:.0%}")

    rows = []
    for arm in C.INJECTION_ARMS:
        Xm, _ = inject_mcar(Xtr, a.rate, a.seed, injection_columns(arm, Xtr))
        for method in METHODS:
            prep = prepare(method, Xm, ytr, Xte)
            for model in MODELS:
                s = fit_and_score(model, prep, yte, a.seed)
                rows.append(dict(arm=arm, method=method, model=model, ok=prep.ok,
                                 n_train=prep.n_train_rows, t_preprocess=prep.t_preprocess,
                                 t_fit=s["t_fit"], f1=s["f1"], roc_auc=s["roc_auc"]))
    df = pd.DataFrame(rows)
    C.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(C.RESULTS_DIR / "timing.csv", index=False)
    print(df.round(3).to_string(index=False))

    # Rough cost: preprocessing is shared by both models; 3 injected rates x N_SEEDS (+ baseline).
    pre = df.drop_duplicates(["arm", "method"])["t_preprocess"].sum()
    fit = df["t_fit"].fillna(0).sum()
    total_h = (pre + fit) * (len(C.MISSING_RATES)) * C.N_SEEDS / 3600
    print(f"\nPer seed and rate (both arms): preprocess {pre:.0f}s + model fits {fit:.0f}s")
    print(f"Rough full-experiment estimate: {total_h:.1f} h ({C.N_SEEDS} seeds x {len(C.MISSING_RATES)} rates, worst-case rate timing)")


if __name__ == "__main__":
    main()
