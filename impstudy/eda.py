"""Exploratory data analysis: data quality, missingness structure, class balance.

Run:  python -m impstudy.eda
Outputs: results/eda/*.csv, results/eda/eda_report.md, figures/eda_*.png
"""
from __future__ import annotations

import logging
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency

from . import config as C
from .data import column_types, load_adult
from .missingness import complete_case_retention, expected_complete_fraction

log = logging.getLogger(__name__)


# ---------- tables ----------
def missing_summary(X: pd.DataFrame) -> pd.DataFrame:
    s = pd.DataFrame({"n_missing": X.isna().sum(), "pct_missing": X.isna().mean() * 100})
    return s.sort_values("n_missing", ascending=False)


def missing_patterns(X: pd.DataFrame) -> pd.DataFrame:
    """Which *combinations* of columns are missing together."""
    pat = X.isna().value_counts().rename("n_rows").reset_index()
    cols = [c for c in X.columns]
    pat["pattern"] = pat[cols].apply(
        lambda r: "complete" if not r.any() else " + ".join(c for c in cols if r[c]), axis=1)
    out = pat[["pattern", "n_rows"]].groupby("pattern", as_index=False)["n_rows"].sum()
    out["pct_rows"] = out["n_rows"] / len(X) * 100
    return out.sort_values("n_rows", ascending=False).reset_index(drop=True)


def missingness_vs_target(X: pd.DataFrame, y: pd.Series) -> pd.DataFrame:
    """Is the *original* missingness related to the outcome?
    Chi-square test of (is_missing x income). A small p-value is evidence AGAINST MCAR
    for that column and is worth discussing: your injected MCAR is not the same
    mechanism as the one that produced the original '?' values."""
    rows = []
    for col in X.columns[X.isna().any()]:
        miss = X[col].isna()
        table = pd.crosstab(miss, y)
        chi2, p, _, _ = chi2_contingency(table)
        rows.append({"column": col, "n_missing": int(miss.sum()),
                     "pos_rate_missing": y[miss].mean(), "pos_rate_observed": y[~miss].mean(),
                     "chi2": chi2, "p_value": p})
    return pd.DataFrame(rows)


def missingness_correlation(X: pd.DataFrame) -> pd.DataFrame:
    """Phi coefficient between missing-indicators of columns that have any NaN."""
    cols = X.columns[X.isna().any()]
    return X[cols].isna().astype(float).corr()


def numeric_summary(X: pd.DataFrame) -> pd.DataFrame:
    num, _ = column_types(X)
    d = X[num].describe().T
    d["skew"] = X[num].skew()
    d["pct_zero"] = (X[num] == 0).mean() * 100
    return d


def categorical_summary(X: pd.DataFrame) -> pd.DataFrame:
    _, cat = column_types(X)
    rows = []
    for c in cat:
        vc = X[c].value_counts(normalize=True)
        rows.append({"column": c, "n_levels": X[c].nunique(), "top_level": vc.index[0],
                     "top_share_pct": vc.iloc[0] * 100,
                     "n_levels_below_1pct": int((vc < 0.01).sum())})
    return pd.DataFrame(rows)


# ---------- figures ----------
def _save(fig, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def fig_missing_bar(X, path):
    s = missing_summary(X)["pct_missing"]
    fig, ax = plt.subplots(figsize=(7, 4))
    s.plot.barh(ax=ax)
    ax.invert_yaxis(); ax.set_xlabel("% missing"); ax.set_title("Original missingness per column")
    _save(fig, path)


def fig_indicator_corr(X, path):
    corr = missingness_correlation(X)
    if corr.empty:
        return
    fig, ax = plt.subplots(figsize=(5, 4.5))
    im = ax.imshow(corr.to_numpy(), vmin=-1, vmax=1, cmap="coolwarm")
    ax.set_xticks(range(len(corr))); ax.set_xticklabels(corr.columns, rotation=45, ha="right")
    ax.set_yticks(range(len(corr))); ax.set_yticklabels(corr.columns)
    for i in range(len(corr)):
        for j in range(len(corr)):
            ax.text(j, i, f"{corr.iat[i, j]:.2f}", ha="center", va="center", fontsize=8)
    fig.colorbar(im, ax=ax, label="phi"); ax.set_title("Co-occurrence of missingness")
    _save(fig, path)


def fig_class_balance(y, path):
    fig, ax = plt.subplots(figsize=(4, 3.5))
    vc = y.value_counts().sort_index()
    ax.bar(["<=50K", ">50K"], vc.to_numpy())
    for i, v in enumerate(vc):
        ax.text(i, v, f"{v / len(y) * 100:.1f}%", ha="center", va="bottom")
    ax.set_ylabel("count"); ax.set_title("Class balance")
    _save(fig, path)


def fig_numeric_hist(X, y, path):
    num, _ = column_types(X)
    fig, axes = plt.subplots(1, len(num), figsize=(3.2 * len(num), 3))
    for ax, c in zip(np.atleast_1d(axes), num):
        ax.hist([X.loc[y == 0, c].dropna(), X.loc[y == 1, c].dropna()], bins=30,
                label=["<=50K", ">50K"], stacked=True)
        ax.set_title(c); ax.set_yscale("log")
    np.atleast_1d(axes)[0].legend()
    _save(fig, path)


def fig_retention_curve(n_pred_cols: int, observed_retention: float, path):
    """Why the column choice for injection matters (design decision for step 3)."""
    rates = np.linspace(0, 0.5, 101)
    fig, ax = plt.subplots(figsize=(6, 4))
    for k in sorted({3, 5, n_pred_cols}):
        ax.plot(rates * 100, [expected_complete_fraction(r, k) * 100 for r in rates],
                label=f"inject into {k} columns")
    for r in C.MISSING_RATES[1:]:
        ax.axvline(r * 100, ls=":", c="grey")
    ax.set_xlabel("injected missingness rate (%)"); ax.set_ylabel("rows kept by complete-case (%)")
    ax.set_title(f"Expected complete-case retention (original data: {observed_retention * 100:.1f}%)")
    ax.legend()
    _save(fig, path)


# ---------- orchestration ----------
def run_eda(X: pd.DataFrame, y: pd.Series, out_dir: Path = C.EDA_DIR, fig_dir: Path = C.FIG_DIR) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    tables = {
        "missing_summary": missing_summary(X),
        "missing_patterns": missing_patterns(X),
        "missingness_vs_target": missingness_vs_target(X, y),
        "numeric_summary": numeric_summary(X),
        "categorical_summary": categorical_summary(X),
    }
    for name, df in tables.items():
        df.to_csv(out_dir / f"{name}.csv")

    n_dup = int(X.assign(_y=y).duplicated().sum())
    retention = complete_case_retention(X)
    pos_rate = float(y.mean())

    fig_missing_bar(X, fig_dir / "eda_missing_bar.png")
    fig_indicator_corr(X, fig_dir / "eda_missing_corr.png")
    fig_class_balance(y, fig_dir / "eda_class_balance.png")
    fig_numeric_hist(X, y, fig_dir / "eda_numeric_hist.png")
    fig_retention_curve(X.shape[1], retention, fig_dir / "eda_retention_curve.png")

    lines = [
        "# EDA report", "",
        f"- Rows: {len(X):,}  |  predictors: {X.shape[1]}",
        f"- Positive class (>50K): {pos_rate * 100:.1f}%  (majority-class accuracy would be {max(pos_rate, 1 - pos_rate) * 100:.1f}%)",
        f"- Exact duplicate rows (features + label): {n_dup:,}",
        f"- Complete-case retention of the ORIGINAL data: {retention * 100:.1f}%", "",
        "## Original missingness", tables["missing_summary"].query("n_missing > 0").to_markdown(floatfmt=".2f"), "",
        "## Missingness patterns", tables["missing_patterns"].to_markdown(index=False, floatfmt=".2f"), "",
        "## Is the original missingness related to income?",
        tables["missingness_vs_target"].to_markdown(index=False, floatfmt=".4g"), "",
        "## Expected complete-case retention after injection (independent cells)",
        "| rate | " + " | ".join(f"{k} cols" for k in (3, 5, X.shape[1])) + " |",
        "|---|" + "---|" * 3,
    ]
    for r in C.MISSING_RATES[1:]:
        lines.append(f"| {r:.0%} | " + " | ".join(f"{expected_complete_fraction(r, k) * 100:.2f}%" for k in (3, 5, X.shape[1])) + " |")
    (out_dir / "eda_report.md").write_text("\n".join(lines), encoding="utf-8")
    log.info("EDA written to %s and %s", out_dir, fig_dir)
    return tables


def main():
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    X, y = load_adult()
    run_eda(X, y)


if __name__ == "__main__":
    main()
