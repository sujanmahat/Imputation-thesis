"""Imputation strategies, models, and scoring.

Design notes (cite in the Methodology chapter):
* Every preprocessing step is fitted on TRAINING data only (no leakage).
* Numeric: simple = median impute -> standardise. knn = standardise -> KNNImputer, because
  KNN uses distances and unscaled capital_gain (0..99,999) would dominate age or hours.
* Categorical: most-frequent impute -> one-hot (identical for simple and knn, per the proposal).
* complete_case: training rows with any missing predictor are dropped, then the same pipeline runs
  (its imputers are then no-ops). Test data is always clean.
* Preprocessing is fitted ONCE per (method, data) and reused by both models, so runtime is
  reported separately: t_preprocess (imputation) and t_fit (model).
"""
from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import KNNImputer, SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, balanced_accuracy_score, brier_score_loss, f1_score,
                             log_loss, precision_recall_curve, precision_score, recall_score, roc_auc_score)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from . import config as C
from .data import column_types

METHODS = ("complete_case", "simple", "knn")
MODELS = ("logreg", "rf")

# Extra diagnostics stored with every run (threshold / calibration behaviour behind F1 and balanced accuracy).
EXTRA_KEYS = ("avg_precision", "log_loss", "brier", "mean_pred_prob", "test_pos_rate",
              "pred_pos_rate", "precision", "recall", "f1_oracle")


def _oracle_f1(y_true: np.ndarray, proba: np.ndarray) -> float:
    """Best F1 over all thresholds on the test set. A DIAGNOSTIC ONLY (it uses test labels): it shows
    how much F1 the model could reach if the threshold were ideal, separating ranking quality from
    the fixed-0.5-threshold behaviour."""
    prec, rec, _ = precision_recall_curve(y_true, proba)
    f1 = np.divide(2 * prec * rec, prec + rec, out=np.zeros_like(prec), where=(prec + rec) > 0)
    return float(f1.max())


def make_numeric_imputer(method: str):
    if method == "knn":
        return KNNImputer(n_neighbors=C.KNN_K, weights="uniform")
    return SimpleImputer(strategy="median")


def build_preprocessor(method: str, numeric_cols: list[str], categorical_cols: list[str]) -> ColumnTransformer:
    if method == "knn":
        num = Pipeline([("scale", StandardScaler()), ("impute", make_numeric_imputer("knn"))])
    else:
        num = Pipeline([("impute", make_numeric_imputer(method)), ("scale", StandardScaler())])
    cat = Pipeline([("impute", SimpleImputer(strategy="most_frequent")),
                    ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False))])
    return ColumnTransformer([("num", num, numeric_cols), ("cat", cat, categorical_cols)])


@dataclass
class Prepared:
    method: str
    ok: bool
    reason: str
    n_train_rows: int
    pos_rate_train: float
    t_preprocess: float
    X_train: np.ndarray | None = None
    y_train: np.ndarray | None = None
    X_test: np.ndarray | None = None
    pre: ColumnTransformer | None = None


def prepare(method: str, X_train: pd.DataFrame, y_train: pd.Series, X_test: pd.DataFrame) -> Prepared:
    """Apply a missing-data strategy; fit on train only, transform train and test."""
    if method not in METHODS:
        raise ValueError(f"unknown method: {method}")
    t0 = perf_counter()
    if method == "complete_case":
        keep = np.flatnonzero(X_train.notna().all(axis=1).to_numpy())
        X_train, y_train = X_train.iloc[keep], y_train.iloc[keep]
    n = len(y_train)
    pos = float(y_train.mean()) if n else float("nan")
    if n < C.MIN_TRAIN_ROWS or y_train.nunique() < 2:
        return Prepared(method, False, f"only {n} usable training rows or a single class",
                        n, pos, perf_counter() - t0)
    num, cat = column_types(X_train)
    pre = build_preprocessor(method, num, cat)
    Xtr = pre.fit_transform(X_train)
    Xte = pre.transform(X_test)
    return Prepared(method, True, "", n, pos, perf_counter() - t0, Xtr, y_train.to_numpy(), Xte, pre)


def make_model(name: str, seed: int):
    if name == "logreg":
        return LogisticRegression(max_iter=1000, random_state=seed)
    if name == "rf":
        return RandomForestClassifier(n_estimators=C.RF_TREES, n_jobs=C.RF_N_JOBS, random_state=seed)
    raise ValueError(f"unknown model: {name}")


def fit_and_score(model_name: str, prep: Prepared, y_test: pd.Series, seed: int) -> dict:
    """Fit on prepared training data, score on the clean test set. Failed runs give NaN scores."""
    out = {"f1": np.nan, "roc_auc": np.nan, "balanced_accuracy": np.nan, "t_fit": np.nan,
           **{k: np.nan for k in EXTRA_KEYS}}
    if not prep.ok:
        return out
    clf = make_model(model_name, seed)
    t0 = perf_counter()
    clf.fit(prep.X_train, prep.y_train)
    out["t_fit"] = perf_counter() - t0
    yt = y_test.to_numpy()
    proba = clf.predict_proba(prep.X_test)[:, 1]
    pred = (proba >= 0.5).astype(int)
    out["f1"] = f1_score(yt, pred)
    out["roc_auc"] = roc_auc_score(yt, proba)
    out["balanced_accuracy"] = balanced_accuracy_score(yt, pred)
    out["avg_precision"] = average_precision_score(yt, proba)
    out["log_loss"] = log_loss(yt, proba)
    out["brier"] = brier_score_loss(yt, proba)
    out["mean_pred_prob"] = float(proba.mean())
    out["test_pos_rate"] = float(yt.mean())
    out["pred_pos_rate"] = float(pred.mean())
    out["precision"] = precision_score(yt, pred, zero_division=0)
    out["recall"] = recall_score(yt, pred)
    out["f1_oracle"] = _oracle_f1(yt, proba)
    return out


def imputation_error(method: str, prep: Prepared, X_miss: pd.DataFrame, X_true: pd.DataFrame,
                     hidden: pd.DataFrame) -> dict:
    """Direct imputation quality on the cells that injection hid (no extra imputation fit).

    numeric_nrmse: RMSE / std of the true column, averaged over columns (scale-free). The imputed
        numeric values are recovered from the already-fitted preprocessor by undoing its scaler.
    categorical_accuracy: share of hidden categorical cells restored correctly (pooled).
    complete_case imputes nothing -> NaN.
    """
    res = {"numeric_nrmse": np.nan, "categorical_accuracy": np.nan}
    if method == "complete_case" or not prep.ok:
        return res
    num, cat = column_types(X_miss)

    if num:
        scaler = prep.pre.named_transformers_["num"].named_steps["scale"]
        imp = scaler.inverse_transform(prep.X_train[:, :len(num)])   # numeric block comes first
        truth, mask = X_true[num].to_numpy(dtype=float), hidden[num].to_numpy()
        errs = []
        for j in range(len(num)):
            if mask[:, j].any():
                rmse = np.sqrt(np.mean((imp[mask[:, j], j] - truth[mask[:, j], j]) ** 2))
                errs.append(rmse / np.nanstd(truth[:, j]))
        if errs:
            res["numeric_nrmse"] = float(np.mean(errs))

    if cat:
        imp = SimpleImputer(strategy="most_frequent").fit_transform(X_miss[cat])
        truth, mask = X_true[cat].to_numpy(dtype=object), hidden[cat].to_numpy()
        if mask.any():
            res["categorical_accuracy"] = float(np.mean(imp[mask] == truth[mask]))
    return res
