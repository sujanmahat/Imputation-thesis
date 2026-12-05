"""Diagnostics for two open questions in the results.

A) KNN imputation is LESS accurate than a constant (numeric NRMSE ~1.25 vs ~1.01). Where does the
   error come from? -> per-column NRMSE for median, mean and several KNN variants.
B) Why do F1 / balanced accuracy move while ROC-AUC stays flat? -> threshold and calibration check.

These are standalone checks (own sklearn code, same split/injection seeds as experiment.py);
they do not change or rerun your main experiment.

Run:  python -m impstudy.diagnostics --part a            (about 1-3 min)
      python -m impstudy.diagnostics --part b --seeds 5  (about 1-2 min)
"""
from __future__ import annotations

import argparse
import logging

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import KNNImputer, SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, balanced_accuracy_score, brier_score_loss, f1_score,
                             log_loss, precision_recall_curve, precision_score, recall_score, roc_auc_score)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from . import config as C
from .missingness import inject_mcar
from .splits import derive_seed, make_split

log = logging.getLogger(__name__)


def _num_cols(X):
    return [c for c in C.NUMERIC_COLS if c in X.columns]


def _cat_cols(X):
    return [c for c in C.CATEGORICAL_COLS if c in X.columns]


# ------------------------------------------------------------------ Part A
def per_column_nrmse(X: pd.DataFrame, rate: float, seed: int, k_values=(5, 20),
                     max_rows: int = 15000) -> pd.DataFrame:
    """NRMSE (RMSE / std of the true column) per numeric column on the cells hidden by MCAR injection.
    NRMSE = 1 means 'as bad as always guessing the column mean'. Rows: columns; cols: imputers."""
    num = _num_cols(X)
    X = X.sample(n=min(max_rows, len(X)), random_state=seed).reset_index(drop=True)
    Xm, hidden = inject_mcar(X, rate, seed, num)
    truth, mask = X[num].to_numpy(float), hidden[num].to_numpy()

    def nrmse(imp):
        return pd.Series([np.sqrt(np.mean((imp[mask[:, j], j] - truth[mask[:, j], j]) ** 2)) / truth[:, j].std()
                          for j in range(len(num))], index=num)

    out = {"median": nrmse(SimpleImputer(strategy="median").fit_transform(Xm[num])),
           "mean": nrmse(SimpleImputer(strategy="mean").fit_transform(Xm[num]))}
    sc = StandardScaler().fit(Xm[num])
    Z = sc.transform(Xm[num])
    for k in k_values:                                  # the study's KNN (standardise, then impute)
        out[f"knn_k{k}"] = nrmse(sc.inverse_transform(KNNImputer(n_neighbors=k).fit_transform(Z)))
    # variant: log1p on zero-inflated, heavy-tailed columns before computing distances
    skewed = [c for c in ("capital_gain", "capital_loss") if c in num]
    L = Xm[num].copy()
    L[skewed] = np.log1p(L[skewed])
    sc2 = StandardScaler().fit(L)
    imp = sc2.inverse_transform(KNNImputer(n_neighbors=5).fit_transform(sc2.transform(L)))
    for c in skewed:
        imp[:, num.index(c)] = np.expm1(imp[:, num.index(c)])
    out["knn_k5_log1p"] = nrmse(imp)
    res = pd.DataFrame(out)
    res.loc["MEAN"] = res.mean()
    return res


# ------------------------------------------------------------------ Part B
def _preprocessor(X):
    num = Pipeline([("i", SimpleImputer(strategy="median")), ("s", StandardScaler())])
    cat = Pipeline([("i", SimpleImputer(strategy="most_frequent")),
                    ("o", OneHotEncoder(handle_unknown="ignore", sparse_output=False))])
    return ColumnTransformer([("num", num, _num_cols(X)), ("cat", cat, _cat_cols(X))])


def _metrics(y, p):
    pred = (p >= 0.5).astype(int)
    prec, rec, _ = precision_recall_curve(y, p)
    f1s = np.divide(2 * prec * rec, prec + rec, out=np.zeros_like(prec), where=(prec + rec) > 0)
    return {"roc_auc": roc_auc_score(y, p), "avg_precision": average_precision_score(y, p),
            "log_loss": log_loss(y, p), "brier": brier_score_loss(y, p),
            "mean_pred_prob": p.mean(), "test_pos_rate": y.mean(), "pred_pos_rate@0.5": pred.mean(),
            "precision@0.5": precision_score(y, pred, zero_division=0), "recall@0.5": recall_score(y, pred),
            "f1@0.5": f1_score(y, pred), "bal_acc@0.5": balanced_accuracy_score(y, pred),
            "best_f1 (oracle threshold)": f1s.max()}


def threshold_check(X: pd.DataFrame, y: pd.Series, seeds, rate: float = 0.4,
                    arm: str = "numeric_only") -> pd.DataFrame:
    """Logistic regression, simple imputation vs complete-case, baseline vs injected.
    If 'best_f1' is stable while 'f1@0.5' moves, the F1 change is a threshold/calibration effect."""
    arm_code = C.INJECTION_ARMS.index(arm) + 1
    rows = []
    for s in seeds:
        Xtr, Xte, ytr, yte = make_split(X, y, derive_seed(C.BASE_SEED, s, 0))
        for cond, r in (("baseline 0%", 0.0), (f"{arm} {int(rate * 100)}%", rate)):
            Xm = Xtr
            if r > 0:
                cols = _num_cols(Xtr) if arm == "numeric_only" else list(Xtr.columns)
                Xm, _ = inject_mcar(Xtr, r, derive_seed(C.BASE_SEED, s, 1, int(round(r * 100)), arm_code), cols)
            for method in ("simple", "complete_case"):
                Xf, yf = Xm, ytr
                if method == "complete_case":
                    keep = np.flatnonzero(Xm.notna().all(axis=1).to_numpy())
                    Xf, yf = Xm.iloc[keep], ytr.iloc[keep]
                if len(yf) < C.MIN_TRAIN_ROWS or yf.nunique() < 2:
                    continue
                pre = _preprocessor(Xf)
                clf = LogisticRegression(max_iter=1000).fit(pre.fit_transform(Xf), yf)
                p = clf.predict_proba(pre.transform(Xte))[:, 1]
                rows.append(dict(seed=s, condition=cond, method=method, **_metrics(yte.to_numpy(), p)))
    df = pd.DataFrame(rows)
    return df.drop(columns="seed").groupby(["condition", "method"]).mean().T


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", choices=["a", "b", "both"], default="both")
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--rate", type=float, default=0.2, help="injection rate for part A")
    ap.add_argument("--max-rows", type=int, default=15000, help="subsample size for part A (KNN is slow)")
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    from .data import load_adult
    X, y = load_adult()
    pd.set_option("display.width", 200)
    if a.part in ("a", "both"):
        print(f"\n=== A) per-column NRMSE at {a.rate:.0%} numeric injection (1.0 = guessing the mean) ===")
        print(per_column_nrmse(X, a.rate, C.BASE_SEED, max_rows=a.max_rows).round(3).to_string())
    if a.part in ("b", "both"):
        print(f"\n=== B) logistic regression, numeric-only 40%, mean over {a.seeds} seeds ===")
        print(threshold_check(X, y, range(a.seeds)).round(4).to_string())


if __name__ == "__main__":
    main()
