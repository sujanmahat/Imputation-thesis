"""Statistical analysis and figures for results/results.csv.

Run:  python -m impstudy.analysis [--results results/results.csv]
Outputs: results/analysis/*.csv, results/analysis/analysis_report.md, figures/res_*.png

Statistical design (cite in the thesis):
* Per-configuration summaries: mean and 95% t-interval over seeds (failed runs excluded, counted).
* Method vs method (RQ2): methods inside one (arm, rate, model, seed) unit share the same data,
  so they are PAIRED by seed -> Wilcoxon signed-rank, plus a Friedman omnibus test.
* Effect of missingness (RQ1) and model interaction (RQ3): experiment.py draws the split from the
  seed only, so every condition of a seed shares the same train/test sets. Changes versus the 0%
  baseline are therefore PAIRED by seed (Wilcoxon signed-rank, t-interval of the per-seed change).
  This removes the split-to-split variance that dominates the between-seed error bars.
* Holm correction within each metric family. With 20 seeds almost any difference is "significant";
  judge practical relevance from the effect size (mean difference and its CI), not the p-value.
"""
from __future__ import annotations

import argparse
import itertools
import logging
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from . import config as C
from .pipelines import METHODS, MODELS

log = logging.getLogger(__name__)

METRICS = ("f1", "roc_auc", "balanced_accuracy")
KEYS = ["arm", "rate", "seed", "method", "model"]
# Optional diagnostics (present only in results produced with the extended fit_and_score).
EXTRA_METRICS = ("avg_precision", "log_loss", "brier", "mean_pred_prob", "test_pos_rate",
                 "pred_pos_rate", "precision", "recall", "f1_oracle")
RESULTS_CSV = C.RESULTS_DIR / "results.csv"
OUT_DIR = C.RESULTS_DIR / "analysis"
COLORS = {"complete_case": "#d95f02", "simple": "#1b9e77", "knn": "#7570b3"}
ARM_ORDER = ["none", *C.INJECTION_ARMS]


# ---------------------------------------------------------------- statistics helpers
def ci95(x) -> tuple[float, float]:
    x = np.asarray(x, float)
    x = x[~np.isnan(x)]
    if len(x) < 2:
        return np.nan, np.nan
    h = stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))
    return x.mean() - h, x.mean() + h


def welch_diff(a, b) -> tuple[float, float, float]:
    """Mean(a) - mean(b) with a Welch 95% confidence interval."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    a, b = a[~np.isnan(a)], b[~np.isnan(b)]
    if len(a) < 2 or len(b) < 2:
        return np.nan, np.nan, np.nan
    va, vb = a.var(ddof=1) / len(a), b.var(ddof=1) / len(b)
    d, se = a.mean() - b.mean(), np.sqrt(va + vb)
    if se == 0:
        return d, d, d
    df = (va + vb) ** 2 / (va ** 2 / (len(a) - 1) + vb ** 2 / (len(b) - 1))
    h = stats.t.ppf(0.975, df) * se
    return d, d - h, d + h


def safe_wilcoxon(diff) -> float:
    diff = np.asarray(diff, float)
    diff = diff[~np.isnan(diff)]
    if len(diff) < 5:
        return np.nan
    if np.all(diff == 0):
        return 1.0
    try:
        return float(stats.wilcoxon(diff).pvalue)
    except ValueError:
        return np.nan


def safe_mwu(a, b) -> float:
    a, b = np.asarray(a, float), np.asarray(b, float)
    a, b = a[~np.isnan(a)], b[~np.isnan(b)]
    if len(a) < 5 or len(b) < 5:
        return np.nan
    if np.ptp(np.concatenate([a, b])) == 0:
        return 1.0
    return float(stats.mannwhitneyu(a, b, alternative="two-sided").pvalue)


def holm(p) -> np.ndarray:
    """Holm step-down adjusted p-values; NaNs are ignored and stay NaN."""
    p = np.asarray(p, float)
    out = np.full_like(p, np.nan)
    ok = ~np.isnan(p)
    if not ok.any():
        return out
    order = np.argsort(p[ok])
    ps = p[ok][order]
    m = len(ps)
    adj = np.minimum(np.maximum.accumulate((m - np.arange(m)) * ps), 1.0)
    tmp = np.empty(m)
    tmp[order] = adj
    out[ok] = tmp
    return out


def _holm_by_metric(df: pd.DataFrame, col: str = "p_value") -> pd.DataFrame:
    df = df.copy()
    df["p_holm"] = df.groupby("metric")[col].transform(lambda s: pd.Series(holm(s.to_numpy()), index=s.index))
    return df


# ---------------------------------------------------------------- loading / integrity
def load_results(path: Path = RESULTS_CSV) -> pd.DataFrame:
    df = pd.read_csv(path)
    df["rate"] = df["rate"].round(4)
    df["ok"] = df["ok"].astype(bool)
    return df


def conditions() -> list[tuple[str, float]]:
    return [("none", 0.0)] + [(a, round(r, 4)) for a in C.INJECTION_ARMS for r in C.MISSING_RATES if r > 0]


def validate(df: pd.DataFrame) -> dict:
    dup = int(df.duplicated(KEYS).sum())
    if dup:
        raise ValueError(f"{dup} duplicated (arm, rate, seed, method, model) rows in results")
    seeds = sorted(df["seed"].unique().tolist())
    expected = {(a, r, int(s), m, mo) for a, r in conditions() for s in seeds for m in METHODS for mo in MODELS}
    got = {(a, float(r), int(s), m, mo) for a, r, s, m, mo in df[KEYS].itertuples(index=False, name=None)}
    missing, extra = sorted(expected - got), sorted(got - expected)
    info = {
        "n_rows": len(df), "n_seeds": len(seeds), "n_expected_rows": len(expected),
        "missing_rows": len(missing), "unexpected_rows": len(extra),
        "n_train_total_values": sorted(df["n_train_total"].unique().tolist()),
        "n_failed_runs": int((~df["ok"]).sum()),
    }
    if missing or extra:
        log.warning("Results grid is incomplete or has extra rows: %d missing, %d unexpected",
                    len(missing), len(extra))
    return info


# ---------------------------------------------------------------- analysis tables
def summarise(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (arm, rate, method, model), d in df.groupby(["arm", "rate", "method", "model"]):
        ok = d[d["ok"]]
        row = dict(arm=arm, rate=rate, method=method, model=model, n_runs=len(d), n_ok=len(ok),
                   pct_ok=100 * len(ok) / len(d))
        for m in METRICS:
            lo, hi = ci95(ok[m])
            row.update({f"{m}_mean": ok[m].mean() if len(ok) else np.nan,
                        f"{m}_sd": ok[m].std(ddof=1) if len(ok) > 1 else np.nan,
                        f"{m}_ci_lo": lo, f"{m}_ci_hi": hi})
        for m in EXTRA_METRICS:
            if m in d.columns:
                row[m] = float(ok[m].mean()) if len(ok) else np.nan
        row["retention"] = float((d["n_train_rows"] / d["n_train_total"]).mean())
        row["pos_rate_train"] = float(d["pos_rate_train"].mean())
        row["t_preprocess"] = float(d["t_preprocess"].mean())
        row["t_fit"] = float(d["t_fit"].mean()) if d["t_fit"].notna().any() else np.nan
        row["t_total"] = row["t_preprocess"] + (0.0 if np.isnan(row["t_fit"]) else row["t_fit"])
        row["numeric_nrmse"] = float(d["numeric_nrmse"].mean()) if d["numeric_nrmse"].notna().any() else np.nan
        row["categorical_accuracy"] = (float(d["categorical_accuracy"].mean())
                                       if d["categorical_accuracy"].notna().any() else np.nan)
        rows.append(row)
    out = pd.DataFrame(rows)
    out["arm"] = pd.Categorical(out["arm"], ARM_ORDER, ordered=True)
    return out.sort_values(["arm", "rate", "model", "method"]).reset_index(drop=True)


def pairwise_method_tests(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """RQ2: paired comparisons of the three strategies within each (arm, rate, model)."""
    pw, fr = [], []
    for (arm, rate, model), d in df.groupby(["arm", "rate", "model"]):
        for metric in METRICS:
            wide = d.pivot(index="seed", columns="method", values=metric)
            for a, b in itertools.combinations(METHODS, 2):
                pair = wide[[a, b]].dropna()
                diff = (pair[a] - pair[b]).to_numpy()
                lo, hi = ci95(diff)
                pw.append(dict(arm=arm, rate=rate, model=model, metric=metric, method_a=a, method_b=b,
                               n_pairs=len(diff), mean_diff=diff.mean() if len(diff) else np.nan,
                               ci_lo=lo, ci_hi=hi, p_value=safe_wilcoxon(diff)))
            full = wide[list(METHODS)].dropna()
            chi = p = np.nan
            if len(full) >= 5:
                try:
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore", RuntimeWarning)
                        chi, p = stats.friedmanchisquare(*[full[m] for m in METHODS])
                except ValueError:
                    pass
            fr.append(dict(arm=arm, rate=rate, model=model, metric=metric, n_complete_units=len(full),
                           chi2=chi, p_value=p))
    return _holm_by_metric(pd.DataFrame(pw)), _holm_by_metric(pd.DataFrame(fr))


def _paired_change(d: pd.DataFrame, b: pd.DataFrame, metric: str) -> pd.Series:
    """Per-seed change of `metric`: condition rows `d` minus baseline rows `b` (same method and model)."""
    x = d[d["ok"]].set_index("seed")[metric]
    y = b[b["ok"]].set_index("seed")[metric]
    return (x - y).dropna()


def degradation_tests(df: pd.DataFrame) -> pd.DataFrame:
    """RQ1: change of each metric relative to the 0% baseline, paired by seed."""
    base = df[df["arm"] == "none"]
    rows = []
    for (arm, rate, method, model), d in df[df["arm"] != "none"].groupby(["arm", "rate", "method", "model"]):
        b = base[(base["method"] == method) & (base["model"] == model)]
        for metric in METRICS:
            delta = _paired_change(d, b, metric)
            lo, hi = ci95(delta)
            rows.append(dict(arm=arm, rate=rate, method=method, model=model, metric=metric,
                             n_pairs=len(delta), mean_change=delta.mean() if len(delta) else np.nan,
                             ci_lo=lo, ci_hi=hi, p_value=safe_wilcoxon(delta)))
    return _holm_by_metric(pd.DataFrame(rows))


def interaction_tests(df: pd.DataFrame) -> pd.DataFrame:
    """RQ3: is the change vs baseline different for Logistic Regression and Random Forest? (paired by seed)"""
    base = df[df["arm"] == "none"]
    rows = []
    for (arm, rate, method), d in df[df["arm"] != "none"].groupby(["arm", "rate", "method"]):
        for metric in METRICS:
            delta = {m: _paired_change(d[d["model"] == m], base[(base["method"] == method) & (base["model"] == m)], metric)
                     for m in MODELS}
            contrast = (delta[MODELS[0]] - delta[MODELS[1]]).dropna()
            lo, hi = ci95(contrast)
            rows.append(dict(arm=arm, rate=rate, method=method, metric=metric,
                             contrast=f"change({MODELS[0]}) - change({MODELS[1]})", n_pairs=len(contrast),
                             mean_diff=contrast.mean() if len(contrast) else np.nan, ci_lo=lo, ci_hi=hi,
                             p_value=safe_wilcoxon(contrast)))
    return _holm_by_metric(pd.DataFrame(rows))


# ---------------------------------------------------------------- figures
def _save(fig, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def _curve(summary: pd.DataFrame, arm: str, method: str, model: str) -> pd.DataFrame:
    sel = (summary["method"] == method) & (summary["model"] == model)
    d = pd.concat([summary[sel & (summary["arm"] == "none")], summary[sel & (summary["arm"] == arm)]])
    return d.sort_values("rate")


def _grid(n_rows, n_cols):
    return plt.subplots(n_rows, n_cols, figsize=(5.2 * n_cols, 3.8 * n_rows), sharey=True, squeeze=False)


def fig_performance(summary: pd.DataFrame, metric: str, path: Path):
    fig, axes = _grid(len(C.INJECTION_ARMS), len(MODELS))
    for i, arm in enumerate(C.INJECTION_ARMS):
        for j, model in enumerate(MODELS):
            ax = axes[i][j]
            for method in METHODS:
                d = _curve(summary, arm, method, model)
                y, lo, hi = d[f"{metric}_mean"].to_numpy(), d[f"{metric}_ci_lo"].to_numpy(), d[f"{metric}_ci_hi"].to_numpy()
                ax.errorbar(d["rate"] * 100, y, yerr=[y - lo, hi - y], marker="o", capsize=3,
                            label=method.replace("_", " "), color=COLORS[method])
                for _, r in d[d["n_ok"] == 0].iterrows():
                    ax.annotate("complete-case\nfailed (0 runs)", xy=(r["rate"] * 100, 0.03),
                                xycoords=("data", "axes fraction"), color=COLORS[method],
                                ha="center", va="bottom", fontsize=7)
            ax.set_title(f"{model} | inject into: {arm.replace('_', ' ')}", fontsize=9)
            ax.set_xlabel("injected missingness (%)"); ax.set_ylabel(metric)
            ax.set_xticks([r * 100 for r in C.MISSING_RATES])
    axes[0][0].legend(fontsize=8)
    _save(fig, path)


def fig_change(deg: pd.DataFrame, metric: str, path: Path):
    """Paired change vs the 0% baseline: shared split noise cancels, so these CIs are much tighter
    than the error bars of the raw-score figures."""
    fig, axes = _grid(len(C.INJECTION_ARMS), len(MODELS))
    for i, arm in enumerate(C.INJECTION_ARMS):
        for j, model in enumerate(MODELS):
            ax = axes[i][j]
            for method in METHODS:
                d = deg[(deg["arm"] == arm) & (deg["model"] == model) & (deg["method"] == method)
                        & (deg["metric"] == metric)].sort_values("rate")
                x = np.r_[0.0, d["rate"].to_numpy() * 100]
                y = np.r_[0.0, d["mean_change"].to_numpy()]
                lo = np.r_[0.0, d["ci_lo"].to_numpy()]
                hi = np.r_[0.0, d["ci_hi"].to_numpy()]
                ax.errorbar(x, y, yerr=[y - lo, hi - y], marker="o", capsize=3,
                            label=method.replace("_", " "), color=COLORS[method])
                for _, r in d[d["n_pairs"] == 0].iterrows():
                    ax.annotate("complete-case\nfailed (0 runs)", xy=(r["rate"] * 100, 0.03),
                                xycoords=("data", "axes fraction"), color=COLORS[method],
                                ha="center", va="bottom", fontsize=7)
            ax.axhline(0, color="grey", lw=0.8)
            ax.set_title(f"{model} | inject into: {arm.replace('_', ' ')}", fontsize=9)
            ax.set_xlabel("injected missingness (%)"); ax.set_ylabel(f"change in {metric}\n(paired by seed)")
            ax.set_xticks([r * 100 for r in C.MISSING_RATES])
    axes[0][0].legend(fontsize=8)
    _save(fig, path)


def fig_retention(summary: pd.DataFrame, path: Path):
    n_num = len([c for c in C.NUMERIC_COLS if c not in C.DROP_COLS])
    k = {"all_columns": len(C.CATEGORICAL_COLS) + n_num, "numeric_only": n_num}
    cc = summary[(summary["method"] == "complete_case") & (summary["model"] == MODELS[0])]
    base = float(cc[cc["arm"] == "none"]["retention"].iloc[0])
    fig, ax = plt.subplots(figsize=(6, 4))
    grid = np.linspace(0, 0.45, 100)
    for arm in C.INJECTION_ARMS:
        d = pd.concat([cc[cc["arm"] == "none"], cc[cc["arm"] == arm]]).sort_values("rate")
        line, = ax.plot(d["rate"] * 100, d["retention"] * 100, "o-", label=f"observed: {arm.replace('_', ' ')}")
        ax.plot(grid * 100, base * (1 - grid) ** k[arm] * 100, "--", color=line.get_color(), alpha=0.6,
                label=f"expected: baseline x (1-r)^{k[arm]}")
    ax.set_yscale("log"); ax.set_xlabel("injected missingness (%)")
    ax.set_ylabel("training rows kept by complete-case (%)")
    ax.legend(fontsize=7); ax.set_title("Data retention of complete-case analysis")
    _save(fig, path)


def fig_runtime(summary: pd.DataFrame, path: Path):
    fig, axes = plt.subplots(1, len(C.INJECTION_ARMS), figsize=(5.2 * len(C.INJECTION_ARMS), 3.8), sharey=True)
    for ax, arm in zip(np.atleast_1d(axes), C.INJECTION_ARMS):
        for method in METHODS:
            d = _curve(summary, arm, method, MODELS[0])
            ax.plot(d["rate"] * 100, d["t_preprocess"], "o-", color=COLORS[method], label=method.replace("_", " "))
        ax.set_yscale("log"); ax.set_title(f"inject into: {arm.replace('_', ' ')}", fontsize=9)
        ax.set_xlabel("injected missingness (%)"); ax.set_ylabel("preprocessing / imputation time (s)")
    np.atleast_1d(axes)[0].legend(fontsize=8)
    _save(fig, path)


def fig_imputation_error(summary: pd.DataFrame, path: Path):
    fig, axes = plt.subplots(1, len(C.INJECTION_ARMS), figsize=(5.2 * len(C.INJECTION_ARMS), 3.8), sharey=True)
    for ax, arm in zip(np.atleast_1d(axes), C.INJECTION_ARMS):
        for method in ("simple", "knn"):
            d = summary[(summary["arm"] == arm) & (summary["method"] == method)
                        & (summary["model"] == MODELS[0])].sort_values("rate")
            ax.plot(d["rate"] * 100, d["numeric_nrmse"], "o-", color=COLORS[method], label=method)
        ax.set_title(f"inject into: {arm.replace('_', ' ')}", fontsize=9)
        ax.set_xlabel("injected missingness (%)"); ax.set_ylabel("numeric NRMSE (lower = better)")
    np.atleast_1d(axes)[0].legend(fontsize=8)
    _save(fig, path)


def fig_tradeoff(summary: pd.DataFrame, path: Path, metric: str = "roc_auc"):
    fig, axes = _grid(len(C.INJECTION_ARMS), len(MODELS))
    marks = {0.0: "o", 0.1: "s", 0.2: "^", 0.4: "D"}
    for i, arm in enumerate(C.INJECTION_ARMS):
        for j, model in enumerate(MODELS):
            ax = axes[i][j]
            for method in METHODS:
                d = _curve(summary, arm, method, model)
                for _, r in d[d["n_ok"] > 0].iterrows():
                    ax.scatter(r["t_total"], r[f"{metric}_mean"], color=COLORS[method],
                               marker=marks.get(r["rate"], "o"), s=18 + 120 * r["retention"], alpha=0.8)
            ax.set_xscale("log"); ax.set_title(f"{model} | inject into: {arm.replace('_', ' ')}", fontsize=9)
            ax.set_xlabel("total runtime per run (s, log)"); ax.set_ylabel(metric)
    handles = [plt.Line2D([], [], marker="o", ls="", color=c, label=m.replace("_", " ")) for m, c in COLORS.items()]
    handles += [plt.Line2D([], [], marker=mk, ls="", color="grey", label=f"{int(r * 100)}%") for r, mk in marks.items()]
    axes[0][0].legend(handles=handles, fontsize=7, ncol=2)
    fig.suptitle("Trade-off: performance vs. runtime (marker size = share of training rows kept)", fontsize=10)
    _save(fig, path)


# ---------------------------------------------------------------- report
def _order(p: pd.DataFrame) -> pd.DataFrame:
    present = [a for a in ARM_ORDER if a in p.index.get_level_values(0)]
    return p.reindex(present, level=0)


def _pivot_text(summary: pd.DataFrame, metric: str) -> pd.DataFrame:
    s = summary.copy()
    s["arm"] = s["arm"].astype(str)
    s["txt"] = s.apply(lambda r: "failed" if r["n_ok"] == 0 else
                       f"{r[f'{metric}_mean']:.3f} [{r[f'{metric}_ci_lo']:.3f}, {r[f'{metric}_ci_hi']:.3f}]"
                       + ("" if r["n_ok"] == r["n_runs"] else f" ({int(r['n_ok'])}/{int(r['n_runs'])})"), axis=1)
    return _order(s.pivot(index=["arm", "rate"], columns=["model", "method"], values="txt"))


def write_report(info, summary, pw, fr, deg, inter, note, out_dir: Path):
    sig = lambda t: int((t["p_holm"] < 0.05).sum())
    n = lambda t: int(t["p_holm"].notna().sum())
    s = summary[summary["model"] == MODELS[0]].copy()
    s["arm"] = s["arm"].astype(str)
    ret = _order(s.pivot(index=["arm", "rate"], columns="method", values="retention")) * 100
    rt = _order(s.pivot(index=["arm", "rate"], columns="method", values="t_preprocess"))
    lines = ["# Analysis report", "", "## Data integrity",
             f"- Rows: {info['n_rows']} (expected {info['n_expected_rows']}); seeds: {info['n_seeds']}",
             f"- Missing rows: {info['missing_rows']}; unexpected rows: {info['unexpected_rows']}",
             f"- Training-set sizes present (n_train_total): {info['n_train_total_values']}",
             f"- Failed runs (too little data after complete-case): {info['n_failed_runs']}", ""]
    for metric in METRICS:
        lines += [f"## {metric}: mean [95% CI] over seeds", _pivot_text(summary, metric).to_markdown(), ""]
    lines += ["## Share of training rows kept (%)", ret.round(2).to_markdown(), "",
              "## Mean preprocessing/imputation time (s)", rt.round(3).to_markdown(), "",
              "## Significance overview (Holm-adjusted p < 0.05)",
              f"- Method vs method (paired Wilcoxon): {sig(pw)} of {n(pw)} tests",
              f"- Friedman omnibus: {sig(fr)} of {n(fr)} tests",
              f"- Change vs 0% baseline: {sig(deg)} of {n(deg)} tests",
              f"- Model interaction: {sig(inter)} of {n(inter)} tests", "",
              "With 20 seeds, tiny differences can be significant. Read the effect sizes "
              "(mean_diff, mean_change and their CIs) in the CSV files.", note, "",
              "## Files", "summary.csv, pairwise_method_tests.csv, friedman_tests.csv, change_vs_baseline.csv, "
              "model_interaction.csv, tradeoff.csv; figures in figures/res_*.png"]
    (out_dir / "analysis_report.md").write_text("\n".join(lines), encoding="utf-8")


def run_analysis(df: pd.DataFrame, out_dir: Path = OUT_DIR, fig_dir: Path = C.FIG_DIR) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    info = validate(df)
    summary = summarise(df)
    pw, fr = pairwise_method_tests(df)
    deg, inter = degradation_tests(df), interaction_tests(df)

    summary.to_csv(out_dir / "summary.csv", index=False)
    pw.to_csv(out_dir / "pairwise_method_tests.csv", index=False)
    fr.to_csv(out_dir / "friedman_tests.csv", index=False)
    deg.to_csv(out_dir / "change_vs_baseline.csv", index=False)
    inter.to_csv(out_dir / "model_interaction.csv", index=False)
    summary[["arm", "rate", "method", "model", "retention", "pct_ok", "roc_auc_mean", "f1_mean",
             "balanced_accuracy_mean", "t_preprocess", "t_fit", "t_total"]].to_csv(out_dir / "tradeoff.csv", index=False)
    extras = [m for m in EXTRA_METRICS if m in summary.columns]
    if extras:   # threshold / calibration diagnostics, one row per (arm, rate, method, model)
        summary[["arm", "rate", "method", "model", "roc_auc_mean", "f1_mean", *extras]].to_csv(
            out_dir / "extra_metrics.csv", index=False)

    for m in METRICS:
        fig_performance(summary, m, fig_dir / f"res_performance_{m}.png")
    for m in METRICS:
        fig_change(deg, m, fig_dir / f"res_change_{m}.png")
    fig_retention(summary, fig_dir / "res_retention.png")
    fig_runtime(summary, fig_dir / "res_runtime.png")
    fig_imputation_error(summary, fig_dir / "res_imputation_error.png")
    fig_tradeoff(summary, fig_dir / "res_tradeoff.png")

    note = ("Note: changes vs baseline and the model-interaction contrasts are paired by seed "
            "(all conditions of a seed share one split). Error bars in the raw-score figures include "
            "split-to-split variance shared by all methods, so judge differences with the paired tables "
            "and the res_change_* figures.")
    write_report(info, summary, pw, fr, deg, inter, note, out_dir)
    log.info("Analysis written to %s and %s", out_dir, fig_dir)
    return dict(info=info, summary=summary, pairwise=pw, friedman=fr, change=deg, interaction=inter)


def resolve_fig_dir(out: Path, fig_dir: Path | None) -> Path:
    """Figures go to figures/ only for the default analysis folder; any other --out keeps its own
    figures in <out>/figures, so analysing a second results set can never overwrite the main figures."""
    if fig_dir is not None:
        return Path(fig_dir)
    return C.FIG_DIR if Path(out) == OUT_DIR else Path(out) / "figures"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", type=Path, default=RESULTS_CSV)
    ap.add_argument("--out", type=Path, default=OUT_DIR)
    ap.add_argument("--fig-dir", type=Path, default=None, help="default: figures/ for the default --out, else <out>/figures")
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    run_analysis(load_results(a.results), a.out, resolve_fig_dir(a.out, a.fig_dir))
    print(f"Full report: {a.out / 'analysis_report.md'}")


if __name__ == "__main__":
    main()
