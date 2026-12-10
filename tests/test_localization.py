import numpy as np
import pytest

from emfingerprint import (
    GaussianLocator,
    KNNLocator,
    Locator,
    SimpleImputer,
    Pipeline,
    WKNNLocator,
    position_errors,
)

ALGOS = [KNNLocator, WKNNLocator, GaussianLocator]


def _toy():
    X = np.array([[0.0], [10.0], [20.0], [30.0]])
    P = np.array([[0.0, 0.0], [1.0, 0.0], [2.0, 0.0], [3.0, 0.0]])
    return X, P


@pytest.mark.parametrize("cls", ALGOS)
def test_protocol_and_shapes(cls):
    X, P = _toy()
    loc = cls().fit(X, P)
    assert isinstance(loc, Locator)
    assert loc.predict(np.array([[5.0], [25.0]])).shape == (2, 2)
    assert loc.predict(np.array([5.0])).shape == (1, 2)


@pytest.mark.parametrize("cls", ALGOS)
def test_exact_match_recovers_position(cls):
    X, P = _toy()
    loc = cls(k=1) if cls is KNNLocator else cls()
    pred = loc.fit(X, P).predict(X)
    np.testing.assert_allclose(pred, P, atol=0.05)


@pytest.mark.parametrize("cls", ALGOS)
def test_rejects_nan_and_unfitted_and_bad_shape(cls):
    X, P = _toy()
    with pytest.raises(RuntimeError):
        cls().predict(X)
    with pytest.raises(ValueError):
        cls().fit(np.array([[np.nan]]), np.zeros((1, 2)))
    loc = cls().fit(X, P)
    with pytest.raises(ValueError):
        loc.predict(np.array([[np.nan]]))
    with pytest.raises(ValueError):
        loc.predict(np.zeros((1, 3)))
    with pytest.raises(ValueError):
        cls().fit(X, P[:2])


def test_knn_centroid_vs_wknn_weighting():
    X, P = _toy()
    q = np.array([[2.0]])  # much closer to sample 0 than sample 1
    knn = KNNLocator(k=2).fit(X, P).predict(q)
    wknn = WKNNLocator(k=2).fit(X, P).predict(q)
    np.testing.assert_allclose(knn, [[0.5, 0.0]])
    assert wknn[0, 0] < knn[0, 0]  # pulled towards the nearest neighbour


def test_knn_k_clipped_and_validation():
    X, P = _toy()
    pred = KNNLocator(k=100).fit(X, P).predict(np.array([[0.0]]))
    np.testing.assert_allclose(pred, [[1.5, 0.0]])
    with pytest.raises(ValueError):
        KNNLocator(k=0)
    with pytest.raises(ValueError):
        GaussianLocator(estimate="x")


def test_manhattan_and_minkowski():
    X = np.array([[0.0, 0.0], [3.0, 3.0]])
    P = np.array([[0.0, 0.0], [1.0, 1.0]])
    for p in (1.0, 3.0):
        pred = KNNLocator(k=1, p=p).fit(X, P).predict(np.array([[2.5, 2.5]]))
        np.testing.assert_allclose(pred, [[1.0, 1.0]])


def test_gaussian_uses_sample_variance_and_proba():
    rng = np.random.default_rng(0)
    P = np.repeat(np.array([[0.0, 0.0], [5.0, 0.0]]), 50, axis=0)
    X = np.concatenate([rng.normal(-50, 1, (50, 1)), rng.normal(-60, 1, (50, 1))])
    g = GaussianLocator(estimate="map").fit(X, P)
    np.testing.assert_allclose(g.predict(np.array([[-50.2], [-59.7]])), [[0, 0], [5, 0]])
    proba = g.predict_proba(np.array([[-50.0]]))
    assert proba.sum() == pytest.approx(1.0) and proba[0].argmax() == 0
    soft = GaussianLocator(estimate="mean").fit(X, P).predict(np.array([[-55.0]]))
    assert 0.0 <= soft[0, 0] <= 5.0


def test_reasonable_accuracy_on_synthetic(dataset):
    scale = max(dataset.config.width, dataset.config.height)
    for cls in ALGOS:
        model = Pipeline([SimpleImputer(fill_value=-100)], cls())
        model.fit(dataset.train.features, dataset.train.positions)
        pred = model.predict(dataset.test.features)
        err = position_errors(dataset.test.positions, pred)
        assert err.mean() < 0.15 * scale, cls.__name__


def test_wknn_much_better_than_random_guess(dataset):
    model = Pipeline([SimpleImputer(fill_value=-100)], WKNNLocator(k=5))
    model.fit(dataset.train.features, dataset.train.positions)
    err = position_errors(dataset.test.positions, model.predict(dataset.test.features))
    # Guessing the area centre gives roughly 20 m mean error here.
    centre = np.array([[dataset.config.width / 2, dataset.config.height / 2]])
    baseline = position_errors(dataset.test.positions, np.repeat(centre, len(err), axis=0))
    assert err.mean() < 0.3 * baseline.mean()
