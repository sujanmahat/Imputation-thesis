import numpy as np
import pandas as pd
import pytest

from impstudy import config as C
from impstudy.analysis import OUT_DIR, resolve_fig_dir, ci95, conditions, holm, run_analysis, safe_mwu, safe_wilcoxon, validate, welch_diff
from impstudy.pipelines import METHODS, MODELS


def fake_results(n_seeds=20, seed=0) -> pd.DataFrame:
    """Same schema as results/results.csv; KNN is made worse than simple on purpose."""
    rng = np.random.default_rng(seed)
    shared = rng.normal(0, 0.003, n_seeds)             # split noise shared by ALL conditions of a seed
    rows = []
    for arm, rate in conditions():
        k = {"all_columns": 13, "numeric_only": 5}.get(arm, 0)
        for s in range(n_seeds):
            noise = shared[s] + rng.normal(0, 0.0005)
            for method in METHODS:
                n_cc = 35454 if arm == "none" else int(39074 * 0.907 * (1 - rate) ** k)
                n_rows = n_cc if method == "complete_case" else 39074
                ok = n_rows >= C.MIN_TRAIN_ROWS
                for model in MODELS:
                    base = 0.904 if model == "logreg" else 0.890
                    pen = 0.06 * rate if method == "knn" else 0.0
                    rows.append(dict(
                        arm=arm, rate=rate, seed=s, method=method, model=model, ok=ok, n_train_rows=n_rows,
                        n_train_total=39074, pos_rate_train=0.239, missing_frac=rate,
                        t_preprocess=(100 * rate + 1 if method == "knn" else 0.1),
                        f1=0.66 - pen + noise if ok else np.nan,
                        roc_auc=base - pen + noise + rng.normal(0, 0.001) if ok else np.nan,
                        balanced_accuracy=0.76 - pen + noise if ok else np.nan,
                        t_fit=(1.0 if ok else np.nan),
                        numeric_nrmse=(np.nan if method == "complete_case" else 0.5 + pen),
                        categorical_accuracy=(np.nan if method == "complete_case" else 0.6)))
    return pd.DataFrame(rows)


def test_holm_known_values():
    np.testing.assert_allclose(holm([0.01, 0.04, 0.03]), [0.03, 0.06, 0.06])
    out = holm([0.5, np.nan, 0.01])
    assert np.isnan(out[1]) and out[2] == pytest.approx(0.02)


def test_safe_tests_edge_cases():
    assert safe_wilcoxon(np.zeros(20)) == 1.0
    assert np.isnan(safe_wilcoxon([1.0, 2.0]))
    assert safe_mwu(np.ones(10), np.ones(10)) == 1.0
    d, lo, hi = welch_diff(np.arange(20.0), np.arange(20.0) + 5)
    assert d == pytest.approx(-5) and lo < d < hi
    assert np.isnan(ci95([1.0])[0])


def test_validate_detects_duplicates_and_missing_rows():
    df = fake_results()
    assert validate(df)["missing_rows"] == 0
    with pytest.raises(ValueError):
        validate(pd.concat([df, df.iloc[:1]]))
    assert validate(df.iloc[:-6])["missing_rows"] == 6


def test_full_analysis_runs_and_finds_planted_effect(tmp_path):
    res = run_analysis(fake_results(), tmp_path / "an", tmp_path / "fig")
    s = res["summary"]
    assert len(s) == len(conditions()) * len(METHODS) * len(MODELS)
    cc = s[(s["arm"] == "all_columns") & (s["rate"] == 0.4) & (s["method"] == "complete_case")]
    assert (cc["n_ok"] == 0).all()
    pw = res["pairwise"]
    t = pw[(pw["arm"] == "numeric_only") & (pw["rate"] == 0.4) & (pw["metric"] == "roc_auc")
           & (pw["method_a"] == "simple") & (pw["method_b"] == "knn") & (pw["model"] == "logreg")].iloc[0]
    assert t["mean_diff"] > 0.02 and t["p_holm"] < 0.05
    cc_pair = pw[(pw["arm"] == "all_columns") & (pw["rate"] == 0.4) & (pw["method_a"] == "complete_case")]
    assert cc_pair["p_value"].isna().all()               # not estimable, but no crash
    assert res["change"]["p_holm"].notna().any() and res["interaction"]["p_holm"].notna().any()
    for f in ["summary.csv", "pairwise_method_tests.csv", "analysis_report.md", "tradeoff.csv"]:
        assert (tmp_path / "an" / f).exists()
    assert len(list((tmp_path / "fig").glob("res_*.png"))) == 10
    report = (tmp_path / "an" / "analysis_report.md").read_text()
    assert "failed" in report and "roc_auc" in report


def test_paired_change_is_tighter_and_finds_planted_effect(tmp_path):
    res = run_analysis(fake_results(), tmp_path / "an", tmp_path / "fig")
    ch = res["change"]
    pick = lambda method: ch[(ch["arm"] == "numeric_only") & (ch["rate"] == 0.4) & (ch["metric"] == "roc_auc")
                             & (ch["model"] == "logreg") & (ch["method"] == method)].iloc[0]
    knn, simple = pick("knn"), pick("simple")
    assert knn["mean_change"] == pytest.approx(-0.024, abs=0.002) and knn["p_holm"] < 0.05
    assert abs(simple["mean_change"]) < 0.002
    s = res["summary"]
    row = s[(s["arm"] == "numeric_only") & (s["rate"] == 0.4) & (s["method"] == "knn") & (s["model"] == "logreg")].iloc[0]
    assert (knn["ci_hi"] - knn["ci_lo"]) < 0.7 * (row["roc_auc_ci_hi"] - row["roc_auc_ci_lo"])
    inter = res["interaction"]
    assert {"n_pairs", "mean_diff", "p_holm"} <= set(inter.columns)


def test_extra_metrics_are_optional_and_carried_through(tmp_path):
    plain = run_analysis(fake_results(), tmp_path / "a", tmp_path / "fa")["summary"]
    assert "recall" not in plain.columns and not (tmp_path / "a" / "extra_metrics.csv").exists()
    df = fake_results()
    df["recall"], df["f1_oracle"], df["mean_pred_prob"] = 0.6, 0.69, 0.25
    s = run_analysis(df, tmp_path / "b", tmp_path / "fb")["summary"]
    assert np.allclose(s["recall"].dropna(), 0.6)
    assert (tmp_path / "b" / "extra_metrics.csv").exists()


def test_figures_of_a_second_analysis_never_overwrite_the_main_ones():
    from pathlib import Path
    assert resolve_fig_dir(OUT_DIR, None) == C.FIG_DIR
    assert resolve_fig_dir(Path("results_v2/analysis"), None) == Path("results_v2/analysis/figures")
    assert resolve_fig_dir(Path("results_v2/analysis"), Path("elsewhere")) == Path("elsewhere")
