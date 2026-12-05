"""Missing-data injection (MCAR) and helpers for the experimental design."""
from __future__ import annotations

import numpy as np
import pandas as pd


def inject_mcar(X: pd.DataFrame, rate: float, seed: int,
                columns: list[str] | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Hide a fraction `rate` of the *currently observed* cells in `columns`.

    Missing Completely At Random: every observed cell in the eligible block has the
    same probability of being hidden, independent of any value. The number of hidden
    cells is fixed (round(rate * n_observed)) so the realised rate is exact, which keeps
    the 10/20/40% levels comparable across seeds.

    Returns
    -------
    X_missing : copy of X with the chosen cells set to NaN
    hidden    : boolean DataFrame, True where a cell was hidden. Keep it: it lets you
                score the imputations directly (RMSE / accuracy vs. the true values).
    """
    if not 0.0 <= rate < 1.0:
        raise ValueError("rate must be in [0, 1)")
    cols = list(columns) if columns is not None else list(X.columns)
    rng = np.random.default_rng(seed)

    observed = X[cols].notna().to_numpy()
    candidates = np.flatnonzero(observed.ravel())
    n_hide = int(round(rate * candidates.size))
    chosen = rng.choice(candidates, size=n_hide, replace=False)

    flat = np.zeros(observed.size, dtype=bool)
    flat[chosen] = True
    hidden_block = flat.reshape(observed.shape)

    X_out = X.copy()
    for j, col in enumerate(cols):
        X_out[col] = X_out[col].mask(hidden_block[:, j])
    hidden = pd.DataFrame(False, index=X.index, columns=X.columns)
    hidden[cols] = hidden_block
    return X_out, hidden


def expected_complete_fraction(rate: float, n_columns: int) -> float:
    """P(row fully observed) if each cell is hidden independently with prob `rate`.
    Explains why complete-case analysis collapses when injecting into many columns."""
    return (1.0 - rate) ** n_columns


def complete_case_retention(X: pd.DataFrame) -> float:
    return float(X.notna().all(axis=1).mean())


def injection_columns(arm: str, X: pd.DataFrame) -> list[str]:
    """Columns eligible for injection in each experimental arm."""
    from .data import column_types
    if arm == "all_columns":
        return list(X.columns)
    if arm == "numeric_only":
        return column_types(X)[0]
    raise ValueError(f"unknown arm: {arm}")
