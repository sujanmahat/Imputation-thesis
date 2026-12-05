import numpy as np
import pandas as pd
import pytest

from impstudy import config as C
from impstudy.data import clean_adult
from impstudy.missingness import inject_mcar, expected_complete_fraction
from impstudy.synthetic import make_raw_adult


@pytest.fixture(scope="module")
def Xy():
    return clean_adult(make_raw_adult())


def test_clean_target_is_binary_and_dots_removed(Xy):
    X, y = Xy
    assert set(y.unique()) <= {0, 1}
    assert len(X) == len(y)


def test_clean_question_marks_become_nan_and_fnlwgt_dropped(Xy):
    X, _ = Xy
    assert "fnlwgt" not in X.columns
    assert X["workclass"].isna().any()
    assert not (X["workclass"] == "?").any()
    assert not X["workclass"].dropna().str.startswith(" ").any()
    assert X["age"].dtype == float


def test_clean_rejects_bad_schema():
    with pytest.raises(ValueError):
        clean_adult(make_raw_adult().drop(columns=["age"]))


@pytest.mark.parametrize("rate", [0.1, 0.2, 0.4])
def test_injection_hits_exact_rate_on_observed_cells(Xy, rate):
    X, _ = Xy
    n_obs_before = X.notna().to_numpy().sum()
    Xm, hidden = inject_mcar(X, rate, seed=1)
    assert hidden.to_numpy().sum() == round(rate * n_obs_before)
    assert Xm.isna().to_numpy().sum() == X.isna().to_numpy().sum() + hidden.to_numpy().sum()


def test_injection_never_hides_already_missing_or_changes_other_cells(Xy):
    X, _ = Xy
    Xm, hidden = inject_mcar(X, 0.2, seed=3)
    assert not (hidden & X.isna()).to_numpy().any()
    keep = ~hidden & X.notna()
    pd.testing.assert_frame_equal(Xm.where(keep), X.where(keep))


def test_injection_reproducible_and_seed_dependent(Xy):
    X, _ = Xy
    a, _ = inject_mcar(X, 0.2, seed=5)
    b, _ = inject_mcar(X, 0.2, seed=5)
    c, _ = inject_mcar(X, 0.2, seed=6)
    pd.testing.assert_frame_equal(a, b)
    assert not a.isna().equals(c.isna())


def test_injection_respects_column_subset(Xy):
    X, _ = Xy
    Xm, hidden = inject_mcar(X, 0.3, seed=0, columns=["age", "hours_per_week"])
    assert hidden.sum().drop(["age", "hours_per_week"]).sum() == 0


def test_injection_does_not_mutate_input_and_validates_rate(Xy):
    X, _ = Xy
    before = X.copy()
    inject_mcar(X, 0.2, seed=0)
    pd.testing.assert_frame_equal(X, before)
    with pytest.raises(ValueError):
        inject_mcar(X, 1.0, seed=0)


def test_mcar_is_uniform_across_columns(Xy):
    X, _ = Xy
    _, hidden = inject_mcar(X, 0.4, seed=0)
    frac = hidden.sum() / X.notna().sum()
    assert np.allclose(frac, 0.4, atol=0.05)


def test_expected_complete_fraction():
    assert expected_complete_fraction(0.4, 13) == pytest.approx(0.6 ** 13)
