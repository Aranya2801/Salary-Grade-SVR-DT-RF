import numpy as np
import pandas as pd
import pytest

from salarygrade.data import DATA_XLSX, growth_per_grade, load_data, missing_grades, xy
from salarygrade.evaluation import (
    forward_chain,
    jackknife_plus,
    loo_predict,
    rmsle,
    summarise,
)
from salarygrade.models import MODEL_NAMES, build_model, grid_for
from salarygrade.predict import predict


@pytest.fixture(scope="module")
def data():
    df = load_data()
    X, y = xy(df)
    return df, X, y


# --- data ---------------------------------------------------------------

def test_dataset_shape(data):
    df, X, y = data
    assert len(df) == 12
    assert X.shape == (12, 1)
    assert (np.diff(X[:, 0]) > 0).all(), "should be sorted by grade"


def test_csv_matches_excel():
    a = load_data()
    b = load_data(DATA_XLSX)
    pd.testing.assert_frame_equal(a, b, check_dtype=False)


def test_grade_11_is_missing(data):
    assert missing_grades(data[0]) == [11]


def test_growth_counts_the_gap_as_two_steps(data):
    g = growth_per_grade(data[0])
    # 1.0M -> 1.8M over two grades is ~34% per grade, not 80%
    assert g["10->12"] == pytest.approx(np.sqrt(1.8) - 1, rel=1e-6)


def test_rejects_non_positive_salary(tmp_path):
    p = tmp_path / "bad.csv"
    pd.DataFrame({"position": ["a"], "grade": [1], "salary": [0]}).to_csv(p, index=False)
    with pytest.raises(ValueError):
        load_data(p)


# --- metrics ------------------------------------------------------------

def test_rmsle_perfect_is_zero():
    y = np.array([10.0, 100.0, 1000.0])
    assert rmsle(y, y) == 0


def test_rmsle_is_symmetric_in_ratio():
    y = np.array([100.0])
    assert rmsle(y, y * 2) == pytest.approx(rmsle(y, y / 2))


def test_rmsle_handles_negative_predictions():
    assert np.isfinite(rmsle(np.array([10.0]), np.array([-5.0])))


def test_summary_keys():
    s = summarise(np.array([1.0, 2.0]), np.array([1.0, 2.0]))
    assert set(s) == {"rmsle", "median_ape", "max_ape", "rmse_usd"}


# --- models -------------------------------------------------------------

@pytest.mark.parametrize("name", MODEL_NAMES)
@pytest.mark.parametrize("target", ["raw", "log"])
def test_every_model_fits_and_predicts(data, name, target):
    _, X, y = data
    p = build_model(name, target).fit(X, y).predict(X)
    assert p.shape == y.shape and np.isfinite(p).all()


def test_unknown_model():
    with pytest.raises(KeyError):
        build_model("xgboost")


def test_unscaled_svr_is_flat(data):
    """Regression test for the original bug: default SVR on raw salary
    predicts (almost) the same value for every grade."""
    _, X, y = data
    p = build_model("svr_unscaled").fit(X, y).predict(X)
    assert np.ptp(p) / np.ptp(y) < 1e-3


def test_scaled_svr_is_not_flat(data):
    _, X, y = data
    p = build_model("svr", "log").fit(X, y).predict(X)
    assert np.ptp(p) / np.ptp(y) > 0.5


def test_log_target_recovers_exact_exponential():
    X = np.arange(1, 11, dtype=float).reshape(-1, 1)
    y = 1000 * 1.5 ** X[:, 0]
    p = build_model("linear", "log").fit(X, y).predict([[12.0]])
    assert p[0] == pytest.approx(1000 * 1.5 ** 12, rel=1e-6)


def test_trees_cannot_extrapolate(data):
    _, X, y = data
    for name in ("dt", "rf"):
        p = build_model(name, "log").fit(X, y).predict([[20.0]])
        assert p[0] <= y.max() + 1e-6


def test_grid_param_names_are_valid():
    for name in ("svr", "dt", "rf"):
        for target in ("raw", "log"):
            m = build_model(name, target)
            valid = m.get_params().keys()
            for k in grid_for(name, target):
                assert k in valid, (name, target, k)


# --- evaluation ---------------------------------------------------------

def test_loo_is_out_of_fold(data):
    """A depth-unlimited tree memorises the training set, so if LOO leaked
    the held-out row the error would be exactly 0."""
    _, X, y = data
    p = loo_predict("dt", "raw", X, y)
    assert not np.allclose(p, y)


def test_loglinear_beats_trees_under_loo(data):
    _, X, y = data
    lin = rmsle(y, loo_predict("linear", "log", X, y))
    dt = rmsle(y, loo_predict("dt", "log", X, y))
    assert lin < dt


def test_forward_chain_rows(data):
    _, X, y = data
    rows = forward_chain("linear", "log", X, y, start=6)
    assert len(rows) == len(y) - 6
    assert rows[0]["target_grade"] == 7


def test_jackknife_plus_brackets_prediction(data):
    _, X, y = data
    mid = build_model("linear", "log").fit(X, y).predict([[11.0]])[0]
    lo, hi = jackknife_plus("linear", "log", X, y, [[11.0]], alpha=0.2)
    assert lo[0] < mid < hi[0]


def test_jackknife_plus_wider_at_higher_level(data):
    _, X, y = data
    lo8, hi8 = jackknife_plus("linear", "log", X, y, [[11.0]], alpha=0.2)
    lo9, hi9 = jackknife_plus("linear", "log", X, y, [[11.0]], alpha=0.1)
    assert hi9[0] / lo9[0] >= hi8[0] / lo8[0]


def test_jackknife_plus_rejects_tiny_alpha(data):
    _, X, y = data
    with pytest.raises(ValueError):
        jackknife_plus("linear", "log", X, y, [[11.0]], alpha=0.01)


def test_predict_api():
    out = predict([11], interval=0.8)
    assert out[0]["lo"] < out[0]["salary"] < out[0]["hi"]
