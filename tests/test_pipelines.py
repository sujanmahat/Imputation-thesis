import numpy as np
import pandas as pd
import pytest

from impstudy import config as C
from impstudy.data import clean_adult
from impstudy.missingness import inject_mcar, injection_columns
from impstudy.pipelines import METHODS, MODELS, fit_and_score, imputation_error, prepare
from impstudy.splits import derive_seed, make_split
from impstudy.synthetic import make_raw_adult


@pytest.fixture(scope="module")
def data():
    X, y = clean_adult(make_raw_adult(3000, seed=1))
    return make_split(X, y, seed=0)


def test_split_clean_test_disjoint_stratified(data):
    Xtr, Xte, ytr, yte = data
    assert not Xte.isna().any().any()
    assert Xtr.isna().any().any()                      # incomplete rows stay in train
    assert len(Xte) == round(C.TEST_SIZE * (len(Xtr) + len(Xte)))
    assert abs(yte.mean() - (pd.concat([ytr, yte]).mean())) < 0.02


def test_derive_seed_reproducible_and_distinct():
    assert derive_seed(1, 2, 3) == derive_seed(1, 2, 3)
    assert derive_seed(1, 2, 3) != derive_seed(1, 2, 4)


@pytest.mark.parametrize("method", METHODS)
def test_prepare_outputs_finite(data, method):
    Xtr, Xte, ytr, yte = data
    Xm, _ = inject_mcar(Xtr, 0.2, seed=1, columns=injection_columns("numeric_only", Xtr))
    p = prepare(method, Xm, ytr, Xte)
    assert p.ok
    assert np.isfinite(p.X_train).all() and np.isfinite(p.X_test).all()
    assert p.X_train.shape[1] == p.X_test.shape[1]
    assert len(p.X_train) == len(p.y_train) == p.n_train_rows


def test_complete_case_retention_matches_count(data):
    Xtr, Xte, ytr, _ = data
    Xm, _ = inject_mcar(Xtr, 0.2, seed=1, columns=injection_columns("numeric_only", Xtr))
    p = prepare("complete_case", Xm, ytr, Xte)
    assert p.n_train_rows == int(Xm.notna().all(axis=1).sum())


def test_no_leakage_test_data_does_not_affect_train_features(data):
    Xtr, Xte, ytr, _ = data
    Xm, _ = inject_mcar(Xtr, 0.2, seed=1)
    a = prepare("knn", Xm, ytr, Xte)
    shifted = Xte.copy()
    shifted["age"] = shifted["age"] + 50
    b = prepare("knn", Xm, ytr, shifted)
    np.testing.assert_allclose(a.X_train, b.X_train)


def test_insufficient_data_is_recorded_not_crashed(data):
    Xtr, Xte, ytr, yte = data
    Xm, _ = inject_mcar(Xtr, 0.95, seed=0)             # almost no complete rows
    p = prepare("complete_case", Xm, ytr, Xte)
    assert not p.ok
    s = fit_and_score("logreg", p, yte, 0)
    assert np.isnan(s["f1"])


@pytest.mark.parametrize("model", MODELS)
def test_fit_and_score_ranges(data, model):
    Xtr, Xte, ytr, yte = data
    Xm, _ = inject_mcar(Xtr, 0.1, seed=2)
    s = fit_and_score(model, prepare("simple", Xm, ytr, Xte), yte, 0)
    for k in ("f1", "roc_auc", "balanced_accuracy"):
        assert 0.0 <= s[k] <= 1.0
    assert s["roc_auc"] > 0.6                          # synthetic signal exists
    assert s["t_fit"] > 0


def _manual_nrmse(method, Xm, Xtrue, hidden):
    """Independent re-implementation, used to verify the scaler-inversion shortcut."""
    from sklearn.impute import KNNImputer, SimpleImputer
    from sklearn.preprocessing import StandardScaler
    from impstudy.data import column_types
    num, _ = column_types(Xm)
    if method == "knn":
        sc = StandardScaler().fit(Xm[num])
        imp = sc.inverse_transform(KNNImputer(n_neighbors=C.KNN_K).fit_transform(sc.transform(Xm[num])))
    else:
        imp = SimpleImputer(strategy="median").fit_transform(Xm[num])
    t, m = Xtrue[num].to_numpy(float), hidden[num].to_numpy()
    return np.mean([np.sqrt(np.mean((imp[m[:, j], j] - t[m[:, j], j]) ** 2)) / np.nanstd(t[:, j])
                    for j in range(len(num)) if m[:, j].any()])


@pytest.mark.parametrize("method", ["simple", "knn"])
def test_imputation_error_matches_independent_computation(data, method):
    Xtr, Xte, ytr, _ = data
    Xm, hidden = inject_mcar(Xtr, 0.3, seed=4)
    prep = prepare(method, Xm, ytr, Xte)
    e = imputation_error(method, prep, Xm, Xtr, hidden)
    assert e["numeric_nrmse"] == pytest.approx(_manual_nrmse(method, Xm, Xtr, hidden))
    assert 0 <= e["categorical_accuracy"] <= 1


def test_imputation_error_complete_case_is_nan(data):
    Xtr, Xte, ytr, _ = data
    Xm, hidden = inject_mcar(Xtr, 0.1, seed=4)
    prep = prepare("complete_case", Xm, ytr, Xte)
    assert np.isnan(imputation_error("complete_case", prep, Xm, Xtr, hidden)["numeric_nrmse"])
