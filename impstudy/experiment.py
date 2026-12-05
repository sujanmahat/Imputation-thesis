"""Experiment runner: arm x rate x seed, resumable and parallel.

Design (cite in the thesis):
* One "unit" = (arm, rate, seed). A unit draws ONE split and ONE injection and evaluates all
  3 methods x 2 models on it -> results are PAIRED across methods and models (enables paired tests).
* Rate 0 has no injection, so it is run once as arm "none" (the original-missingness baseline).
* The split depends only on the seed, so every arm/rate of a given seed shares the same test set.
* Units are ordered seed-by-seed: stopping early still leaves complete seeds.
* Each unit writes results/runs/<arm>_<rate>_<seed>.csv atomically; reruns skip finished units.

Run (pilot):  python -m impstudy.experiment --seeds 2 --max-rows 8000 --n-jobs 2
Run (full):   python -m impstudy.experiment --n-jobs 6
"""
from __future__ import annotations

import argparse
import logging
import os
from pathlib import Path

import pandas as pd
from joblib import Parallel, delayed

from . import config as C
from .data import clean_adult, load_adult
from .missingness import inject_mcar, injection_columns
from .pipelines import METHODS, MODELS, fit_and_score, imputation_error, prepare
from .splits import derive_seed, make_split

log = logging.getLogger(__name__)
Unit = tuple[str, float, int]  # (arm, rate, seed_idx)


def unit_list(rates=C.MISSING_RATES, arms=C.INJECTION_ARMS, n_seeds=C.N_SEEDS) -> list[Unit]:
    units: list[Unit] = []
    for s in range(n_seeds):
        for rate in rates:
            if rate == 0:
                units.append(("none", 0.0, s))
            else:
                units.extend((arm, rate, s) for arm in arms)
    return units


def unit_path(unit: Unit, out_dir: Path) -> Path:
    arm, rate, s = unit
    return Path(out_dir) / "runs" / f"{arm}_{rate:.2f}_{s:03d}.csv"


def pending_units(units: list[Unit], out_dir: Path) -> list[Unit]:
    return [u for u in units if not unit_path(u, out_dir).exists()]


def run_unit(X: pd.DataFrame, y: pd.Series, unit: Unit, out_dir: Path) -> Path:
    arm, rate, s = unit
    path = unit_path(unit, out_dir)
    path.parent.mkdir(parents=True, exist_ok=True)

    arm_code = 0 if arm == "none" else C.INJECTION_ARMS.index(arm) + 1
    split_seed = derive_seed(C.BASE_SEED, s, 0)
    inject_seed = derive_seed(C.BASE_SEED, s, 1, int(round(rate * 100)), arm_code)
    model_seed = derive_seed(C.BASE_SEED, s, 2)

    Xtr, Xte, ytr, yte = make_split(X, y, split_seed)
    if rate > 0:
        Xm, hidden = inject_mcar(Xtr, rate, inject_seed, injection_columns(arm, Xtr))
    else:
        Xm, hidden = Xtr, pd.DataFrame(False, index=Xtr.index, columns=Xtr.columns)
    missing_frac = float(Xm.isna().to_numpy().mean())

    rows = []
    for method in METHODS:
        prep = prepare(method, Xm, ytr, Xte)
        err = imputation_error(method, prep, Xm, Xtr, hidden)
        for model in MODELS:
            sc = fit_and_score(model, prep, yte, model_seed)
            rows.append(dict(arm=arm, rate=rate, seed=s, method=method, model=model,
                             ok=prep.ok, n_train_rows=prep.n_train_rows,
                             n_train_total=len(Xtr), pos_rate_train=prep.pos_rate_train,
                             missing_frac=missing_frac, t_preprocess=prep.t_preprocess, **sc, **err))
    tmp = path.with_suffix(".tmp")
    pd.DataFrame(rows).to_csv(tmp, index=False)
    tmp.replace(path)                       # atomic: a crash never leaves a half-written result
    return path


def collect(out_dir: Path) -> pd.DataFrame:
    files = sorted((Path(out_dir) / "runs").glob("*.csv"))
    if not files:
        return pd.DataFrame()
    df = pd.concat((pd.read_csv(f) for f in files), ignore_index=True)
    df.to_csv(Path(out_dir) / "results.csv", index=False)
    return df


def run_experiment(X, y, n_seeds=C.N_SEEDS, rates=C.MISSING_RATES, arms=C.INJECTION_ARMS,
                   out_dir: Path = C.RESULTS_DIR, n_jobs: int = 1) -> pd.DataFrame:
    units = unit_list(rates, arms, n_seeds)
    todo = pending_units(units, out_dir)
    log.info("%d units total, %d already done, %d to run (n_jobs=%d)",
             len(units), len(units) - len(todo), len(todo), n_jobs)
    if todo:
        Parallel(n_jobs=n_jobs, verbose=10)(delayed(run_unit)(X, y, u, out_dir) for u in todo)
    return collect(out_dir)


def summarise(df: pd.DataFrame) -> pd.DataFrame:
    g = df.groupby(["arm", "rate", "method", "model"])
    return g.agg(n_seeds=("seed", "nunique"), n_ok=("ok", "sum"), f1=("f1", "mean"),
                 roc_auc=("roc_auc", "mean"), bal_acc=("balanced_accuracy", "mean"),
                 n_train=("n_train_rows", "mean"), t_pre=("t_preprocess", "mean")).round(3)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=C.N_SEEDS)
    ap.add_argument("--n-jobs", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--max-rows", type=int, default=0, help="stratified subsample for pilots")
    ap.add_argument("--out", type=Path, default=C.RESULTS_DIR)
    ap.add_argument("--synthetic", type=int, default=0, help="N synthetic rows (offline test)")
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    if a.synthetic:
        from .synthetic import make_raw_adult
        X, y = clean_adult(make_raw_adult(a.synthetic))
    else:
        X, y = load_adult()
    if a.max_rows and a.max_rows < len(X):
        from sklearn.model_selection import train_test_split
        X, _, y, _ = train_test_split(X, y, train_size=a.max_rows, stratify=y, random_state=C.BASE_SEED)
        X, y = X.reset_index(drop=True), y.reset_index(drop=True)
        log.warning("PILOT: using a %d-row subsample; do not report these results", len(X))
    out = a.out / "pilot" if a.max_rows or a.synthetic else a.out
    df = run_experiment(X, y, n_seeds=a.seeds, out_dir=out, n_jobs=a.n_jobs)
    print(summarise(df).to_string())
    print(f"\nSaved {len(df)} rows to {out / 'results.csv'}")


if __name__ == "__main__":
    main()
