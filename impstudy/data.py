"""Loading and cleaning the UCI Adult Income dataset."""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from . import config as C

log = logging.getLogger(__name__)
RAW_CACHE = C.RAW_DIR / "adult_raw.csv"


def _fetch_raw() -> pd.DataFrame:
    """Download Adult (train+test merged, 48,842 rows). Tries ucimlrepo, then OpenML."""
    try:
        from ucimlrepo import fetch_ucirepo

        ds = fetch_ucirepo(id=2)  # UCI "Adult"
        df = ds.data.features.copy()
        df[C.TARGET] = ds.data.targets.iloc[:, 0].to_numpy()
        return df
    except Exception as exc:  # network, package missing, schema change ...
        log.warning("ucimlrepo failed (%s); falling back to OpenML", exc)
    from sklearn.datasets import fetch_openml

    bunch = fetch_openml("adult", version=2, as_frame=True)
    df = bunch.data.copy()
    df[C.TARGET] = bunch.target.to_numpy()
    return df


def clean_adult(raw: pd.DataFrame, drop_cols=C.DROP_COLS) -> tuple[pd.DataFrame, pd.Series]:
    """Pure function (testable offline): raw frame -> (X, y).

    * column names: lower-case, hyphens -> underscores
    * strings: strip whitespace; '?' and '' -> NaN (the dataset's missing marker)
    * target: strip, remove the trailing '.' found in the UCI test file, map to {0,1}
    * numeric columns are cast to float so NaN can be injected later without dtype surprises
    """
    df = raw.copy()
    df.columns = [c.strip().lower().replace("-", "_") for c in df.columns]
    # OpenML calls the target "class"; normalise.
    if "class" in df.columns and C.TARGET not in df.columns:
        df = df.rename(columns={"class": C.TARGET})

    expected = set(C.NUMERIC_COLS + C.CATEGORICAL_COLS + [C.TARGET])
    missing_cols = expected - set(df.columns)
    if missing_cols:
        raise ValueError(f"Unexpected schema, missing columns: {sorted(missing_cols)}")

    def _clean_str(v):
        if isinstance(v, str):
            v = v.strip()
            return np.nan if v in ("?", "") else v
        return v

    for col in C.CATEGORICAL_COLS:
        df[col] = df[col].astype(object).map(_clean_str)
    for col in C.NUMERIC_COLS:
        df[col] = pd.to_numeric(df[col], errors="coerce").astype(float)

    target = df[C.TARGET].astype(str).str.strip().str.rstrip(".")
    unknown = set(target.unique()) - {"<=50K", ">50K"}
    if unknown:
        raise ValueError(f"Unexpected target labels: {unknown}")
    y = (target == ">50K").astype(int).rename(C.TARGET)

    X = df[[c for c in C.NUMERIC_COLS + C.CATEGORICAL_COLS if c not in drop_cols]]
    return X.reset_index(drop=True), y.reset_index(drop=True)


def load_adult(use_cache: bool = True, drop_cols=C.DROP_COLS) -> tuple[pd.DataFrame, pd.Series]:
    """Load Adult as (X, y). The raw download is cached in data/raw/."""
    if use_cache and RAW_CACHE.exists():
        raw = pd.read_csv(RAW_CACHE)
    else:
        raw = _fetch_raw()
        C.RAW_DIR.mkdir(parents=True, exist_ok=True)
        raw.to_csv(RAW_CACHE, index=False)
        log.info("Cached raw data to %s", RAW_CACHE)
    return clean_adult(raw, drop_cols)


def column_types(X: pd.DataFrame) -> tuple[list[str], list[str]]:
    """Return (numeric_cols, categorical_cols) present in X."""
    num = [c for c in C.NUMERIC_COLS if c in X.columns]
    cat = [c for c in C.CATEGORICAL_COLS if c in X.columns]
    return num, cat
