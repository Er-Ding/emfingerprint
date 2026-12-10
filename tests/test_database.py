import numpy as np
import pytest

from emfingerprint import FingerprintDatabase, read_csv, write_csv


def test_from_arrays_defaults_names():
    db = FingerprintDatabase.from_arrays(np.zeros((3, 2)), np.zeros((3, 2)))
    assert db.feature_names == ["f1", "f2"]
    assert len(db) == 3 and db.n_features == 2 and db.has_positions


def test_validation_errors():
    with pytest.raises(ValueError):
        FingerprintDatabase(np.zeros(3))
    with pytest.raises(ValueError):
        FingerprintDatabase(np.zeros((3, 2)), np.zeros((2, 2)))
    with pytest.raises(ValueError):
        FingerprintDatabase(np.zeros((3, 2)), feature_names=["a"])
    with pytest.raises(ValueError):
        FingerprintDatabase(np.zeros((3, 2)), feature_names=["a", "a"])


def test_csv_roundtrip_with_missing(tmp_path):
    feats = np.array([[-40.5, np.nan], [-50.25, -70.0]])
    pos = np.array([[0.0, 1.5], [2.0, 3.0]])
    db = FingerprintDatabase.from_arrays(feats, pos, ["a", "b"])
    path = tmp_path / "db.csv"
    write_csv(db, path)
    assert path.read_text().splitlines()[0] == "x,y,a,b"
    back = read_csv(path)
    assert back.feature_names == ["a", "b"]
    np.testing.assert_allclose(back.positions, pos)
    np.testing.assert_allclose(back.features, feats)


def test_csv_without_positions(tmp_path):
    path = tmp_path / "q.csv"
    path.write_text("ap1,ap2\n-40,NA\n-50,-60\n")
    db = read_csv(path)
    assert not db.has_positions
    assert np.isnan(db.features[0, 1])
    with pytest.raises(ValueError):
        db.require_positions()


def test_csv_errors(tmp_path):
    p = tmp_path / "bad.csv"
    p.write_text("x,a\n1,2\n")
    with pytest.raises(ValueError, match="both"):
        read_csv(p)
    p.write_text("x,y,a\n1,2,abc\n")
    with pytest.raises(ValueError, match="cannot parse"):
        read_csv(p)
    p.write_text("x,y,a\n1,2\n")
    with pytest.raises(ValueError, match="cells"):
        read_csv(p)
    p.write_text("x,y,a\n,2,3\n")
    with pytest.raises(ValueError, match="missing"):
        read_csv(p)
    p.write_text("")
    with pytest.raises(ValueError, match="empty"):
        read_csv(p)


def test_subset_select_and_split():
    rng = np.random.default_rng(0)
    db = FingerprintDatabase.from_arrays(rng.normal(size=(20, 4)), rng.normal(size=(20, 2)),
                                         ["a", "b", "c", "d"])
    sub = db.select_features(["c", 0])
    assert sub.feature_names == ["c", "a"]
    np.testing.assert_array_equal(sub.features[:, 0], db.features[:, 2])
    assert len(db.subset([0, 3, 5])) == 3
    with pytest.raises(KeyError):
        db.feature_index("zzz")
    train, test = db.train_test_split(0.25, seed=1)
    assert len(train) + len(test) == 20 and len(test) == 5
    train2, _ = db.train_test_split(0.25, seed=1)
    np.testing.assert_array_equal(train.features, train2.features)
