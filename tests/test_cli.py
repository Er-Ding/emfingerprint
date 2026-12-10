import numpy as np
import pytest

from emfingerprint import FingerprintDatabase
from emfingerprint.cli import main


def test_demo_prints_table(capsys):
    assert main(["demo", "--seed", "1"]) == 0
    out = capsys.readouterr().out
    for name in ("kNN", "WKNN", "Gaussian", "mean(m)", "rmse(m)", "p75(m)", "p90(m)"):
        assert name in out


def test_generate_then_evaluate_and_locate(tmp_path, capsys):
    db, q = tmp_path / "db.csv", tmp_path / "q.csv"
    assert main(["generate", "--db", str(db), "--queries-out", str(q), "--queries", "30",
                 "--seed", "2"]) == 0
    assert db.exists() and q.exists()
    capsys.readouterr()
    assert main(["evaluate", "--db", str(db), "--queries", str(q), "--algorithms", "wknn,knn"]) == 0
    out = capsys.readouterr().out
    assert "WKNN" in out and "Gaussian" not in out and "30" in out

    pred = tmp_path / "pred.csv"
    assert main(["locate", "--db", str(db), "--queries", str(q), "--output", str(pred)]) == 0
    est = np.loadtxt(pred, delimiter=",", skiprows=1)
    truth = FingerprintDatabase.from_csv(q).positions
    assert est.shape == truth.shape
    assert np.linalg.norm(est - truth, axis=1).mean() < 5.0


def test_evaluate_loo(tmp_path, capsys):
    db = tmp_path / "db.csv"
    main(["generate", "--db", str(db), "--queries-out", str(tmp_path / "q.csv"),
          "--width", "20", "--height", "10", "--spacing", "5", "--queries", "5"])
    capsys.readouterr()
    assert main(["evaluate", "--db", str(db), "--loo", "--algorithms", "knn"]) == 0
    assert "Leave-one-location-out" in capsys.readouterr().out


def test_cli_errors(tmp_path, capsys):
    assert main(["evaluate", "--db", str(tmp_path / "missing.csv"), "--loo"]) == 1
    assert "error" in capsys.readouterr().err
    db = tmp_path / "db.csv"
    main(["generate", "--db", str(db), "--queries-out", str(tmp_path / "q.csv")])
    with pytest.raises(SystemExit):
        main(["evaluate", "--db", str(db)])
    with pytest.raises(SystemExit):
        main(["evaluate", "--db", str(db), "--loo", "--algorithms", "bogus"])
    with pytest.raises(SystemExit):
        main([])


def test_demo_output_dir(tmp_path, capsys):
    assert main(["demo", "--output-dir", str(tmp_path)]) == 0
    assert (tmp_path / "db.csv").exists() and (tmp_path / "queries.csv").exists()
    try:
        import matplotlib  # noqa: F401
    except ImportError:
        return
    assert (tmp_path / "radio_map.png").stat().st_size > 1000
    assert (tmp_path / "error_cdf.png").stat().st_size > 1000
