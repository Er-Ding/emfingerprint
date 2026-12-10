import numpy as np
import pytest

from emfingerprint import (
    MinMaxScaler,
    Pipeline,
    SimpleImputer,
    StandardScaler,
    VarianceSelector,
    WKNNLocator,
)


def test_imputer_constant_mean_median():
    X = np.array([[1.0, np.nan], [3.0, 4.0], [np.nan, 8.0], [5.0, np.nan]])
    out = SimpleImputer(fill_value=-100).fit_transform(X)
    assert out[0, 1] == -100 and out[2, 0] == -100 and not np.isnan(out).any()
    out = SimpleImputer("mean").fit_transform(X)
    assert out[2, 0] == pytest.approx(3.0) and out[0, 1] == pytest.approx(6.0)
    out = SimpleImputer("median").fit_transform(X)
    assert out[2, 0] == pytest.approx(3.0)


def test_imputer_all_missing_column_uses_fill_value():
    X = np.array([[1.0, np.nan], [2.0, np.nan]])
    out = SimpleImputer("mean", fill_value=-90).fit_transform(X)
    assert (out[:, 1] == -90).all()


def test_imputer_bad_strategy_and_unfitted():
    with pytest.raises(ValueError):
        SimpleImputer("mode")
    with pytest.raises(RuntimeError):
        SimpleImputer().transform(np.zeros((1, 1)))


def test_standard_scaler():
    rng = np.random.default_rng(0)
    X = rng.normal(5, 3, size=(200, 3))
    X[:, 2] = 1.0  # constant column
    Z = StandardScaler().fit_transform(X)
    np.testing.assert_allclose(Z.mean(axis=0), 0, atol=1e-12)
    np.testing.assert_allclose(Z.std(axis=0)[:2], 1, atol=1e-12)
    assert np.isfinite(Z).all()


def test_minmax_scaler_uses_training_range():
    sc = MinMaxScaler().fit(np.array([[0.0], [10.0]]))
    np.testing.assert_allclose(sc.transform(np.array([[5.0], [20.0]])), [[0.5], [2.0]])


def test_variance_selector():
    rng = np.random.default_rng(1)
    X = np.column_stack([rng.normal(0, 5, 100), np.full(100, 3.0), rng.normal(0, 1, 100),
                         rng.normal(0, 3, 100)])
    sel = VarianceSelector().fit(X)
    assert list(sel.get_support(indices=True)) == [0, 2, 3]
    sel = VarianceSelector(k=2).fit(X)
    assert list(sel.get_support(indices=True)) == [0, 3]
    assert sel.transform(X).shape == (100, 2)
    with pytest.raises(ValueError):
        VarianceSelector(threshold=1e9).fit(X)
    with pytest.raises(ValueError):
        sel.transform(X[:, :2])


def test_pipeline_fit_predict():
    X = np.array([[0.0, np.nan], [10.0, 10.0], [20.0, 20.0]])
    P = np.array([[0.0, 0.0], [1.0, 1.0], [2.0, 2.0]])
    model = Pipeline([SimpleImputer(fill_value=0.0), StandardScaler()], WKNNLocator(k=1))
    pred = model.fit(X, P).predict(np.array([[19.0, np.nan]]))
    assert pred.shape == (1, 2)
    assert np.isfinite(pred).all()
