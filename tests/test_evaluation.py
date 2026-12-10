import numpy as np
import pytest

from emfingerprint import (
    FingerprintDatabase,
    KNNLocator,
    compare_models,
    compare_models_loo,
    default_models,
    error_cdf,
    evaluate_split,
    format_results_table,
    leave_one_out,
    position_errors,
    summarize_errors,
)


def test_position_errors():
    t = np.array([[0.0, 0.0], [0.0, 0.0]])
    p = np.array([[3.0, 4.0], [0.0, 1.0]])
    np.testing.assert_allclose(position_errors(t, p), [5.0, 1.0])
    with pytest.raises(ValueError):
        position_errors(t, p[:1])


def test_summarize_errors_values():
    e = np.arange(1, 101, dtype=float)
    s = summarize_errors(e)
    assert s["n"] == 100
    assert s["mean"] == pytest.approx(50.5)
    assert s["median"] == pytest.approx(50.5)
    assert s["rmse"] == pytest.approx(np.sqrt(np.mean(e**2)))
    assert s["p75"] == pytest.approx(np.quantile(e, 0.75))
    assert s["p90"] == pytest.approx(np.quantile(e, 0.9))
    assert s["max"] == 100
    assert "p95" in summarize_errors(e, (0.95,))
    with pytest.raises(ValueError):
        summarize_errors(np.array([]))
    with pytest.raises(ValueError):
        summarize_errors(e, (1.5,))


def test_error_cdf():
    x, p = error_cdf(np.array([3.0, 1.0, 2.0, 4.0]))
    np.testing.assert_array_equal(x, [1, 2, 3, 4])
    np.testing.assert_allclose(p, [0.25, 0.5, 0.75, 1.0])


def test_evaluate_split_perfect_on_training_data():
    rng = np.random.default_rng(0)
    db = FingerprintDatabase.from_arrays(rng.normal(size=(30, 3)), rng.uniform(0, 10, (30, 2)))
    res = evaluate_split(KNNLocator(k=1), db, db, "nn")
    assert res.summary["mean"] == pytest.approx(0.0, abs=1e-9)
    x, p = res.cdf()
    assert p[-1] == 1.0


def test_leave_one_out_by_position_is_not_optimistic(dataset):
    db = dataset.train
    model = default_models()["WKNN"]
    by_pos = leave_one_out(model, db, "w", by_position=True)
    by_sample = leave_one_out(model, db.subset(np.arange(0, len(db), 7)), "w", by_position=False)
    assert len(by_pos.errors) == len(db)
    # Held-out grid points are never zero-error when whole locations are removed.
    assert by_pos.errors.min() > 0
    assert by_pos.summary["mean"] < 0.2 * dataset.config.width
    assert len(by_sample.errors) == len(np.arange(0, len(db), 7))


def test_leave_one_out_does_not_mutate_prototype():
    rng = np.random.default_rng(0)
    db = FingerprintDatabase.from_arrays(rng.normal(size=(10, 2)), rng.uniform(0, 5, (10, 2)))
    proto = KNNLocator(k=1)
    leave_one_out(proto, db)
    with pytest.raises(RuntimeError):
        proto.predict(db.features)
    one = FingerprintDatabase.from_arrays(np.zeros((2, 2)), np.zeros((2, 2)))
    with pytest.raises(ValueError):
        leave_one_out(proto, one)


def test_compare_models_and_table(dataset):
    results = compare_models(default_models(), dataset.train, dataset.test)
    assert list(results) == ["kNN", "WKNN", "Gaussian"]
    for r in results.values():
        assert r.summary["mean"] < 0.15 * dataset.config.width
        assert r.summary["median"] <= r.summary["p75"] <= r.summary["p90"] <= r.summary["max"]
    table = format_results_table(results)
    assert "WKNN" in table and "rmse(m)" in table and "p90(m)" in table
    assert format_results_table({}) == "(no results)"


def test_compare_loo(dataset):
    small = dataset.train.subset(np.arange(0, len(dataset.train), 3))
    results = compare_models_loo(default_models(), small)
    assert set(results) == {"kNN", "WKNN", "Gaussian"}
