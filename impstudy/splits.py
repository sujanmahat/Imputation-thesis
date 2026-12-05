"""Train/test protocol and seed derivation."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from . import config as C


def derive_seed(base: int, *keys: int) -> int:
    """Independent, reproducible seed per (base, key1, key2, ...). Use for split/injection/model."""
    return int(np.random.SeedSequence([base, *keys]).generate_state(1)[0])


def make_split(X: pd.DataFrame, y: pd.Series, seed: int):
    """Stratified split with a CLEAN test set.

    The test set (TEST_SIZE of all rows) is drawn only from rows with no original missing
    values, so every method is scored on identical, fully observed data. All rows with original
    missingness stay in the training set. Returns X_train, X_test, y_train, y_test.
    """
    complete_idx = np.flatnonzero(X.notna().all(axis=1).to_numpy())
    n_test = int(round(C.TEST_SIZE * len(X)))
    if n_test >= len(complete_idx):
        raise ValueError("not enough complete rows for the requested test size")
    test_idx, _ = train_test_split(complete_idx, train_size=n_test,
                                   stratify=y.iloc[complete_idx], random_state=seed)
    test_idx = np.sort(test_idx)
    train_idx = np.setdiff1d(np.arange(len(X)), test_idx)
    return (X.iloc[train_idx].reset_index(drop=True), X.iloc[test_idx].reset_index(drop=True),
            y.iloc[train_idx].reset_index(drop=True), y.iloc[test_idx].reset_index(drop=True))
