import numpy as np
import pandas as pd

from impstudy import config as C
from impstudy.data import clean_adult
from impstudy.experiment import pending_units, run_experiment, unit_list, unit_path
from impstudy.synthetic import make_raw_adult


def test_unit_list_baseline_once_and_seed_major_order():
    u = unit_list((0.0, 0.2), ("all_columns", "numeric_only"), 2)
    assert u[:3] == [("none", 0.0, 0), ("all_columns", 0.2, 0), ("numeric_only", 0.2, 0)]
    assert len(u) == 6


def test_run_is_complete_paired_and_resumable(tmp_path):
    X, y = clean_adult(make_raw_adult(1500, seed=3))
    arms = ("all_columns", "numeric_only")
    df = run_experiment(X, y, n_seeds=2, rates=(0.0, 0.2), arms=arms, out_dir=tmp_path, n_jobs=1)
    assert len(df) == (2 + 2 * 2) * 3 * 2                      # units x methods x models
    assert set(df["method"]) == {"complete_case", "simple", "knn"}
    assert df.loc[df.rate == 0, "arm"].eq("none").all()
    # imputing methods use every training row; complete-case uses fewer once data is missing
    miss = df[(df.rate == 0.2) & (df.arm == "all_columns")]
    assert (miss[miss.method == "simple"].n_train_rows == miss[miss.method == "simple"].n_train_total).all()
    assert (miss[miss.method == "complete_case"].n_train_rows.to_numpy() < miss[miss.method == "simple"].n_train_rows.to_numpy()).all()
    # paired: same seed -> same injected data -> same realised missingness for all methods/models
    assert miss.groupby("seed")["missing_frac"].nunique().eq(1).all()
    assert np.isfinite(df.loc[df.method == "simple", "roc_auc"]).all()
    # resumable
    assert pending_units(unit_list((0.0, 0.2), arms, 2), tmp_path) == []
    mtime = unit_path(("none", 0.0, 0), tmp_path).stat().st_mtime_ns
    run_experiment(X, y, n_seeds=2, rates=(0.0, 0.2), arms=arms, out_dir=tmp_path, n_jobs=1)
    assert unit_path(("none", 0.0, 0), tmp_path).stat().st_mtime_ns == mtime
