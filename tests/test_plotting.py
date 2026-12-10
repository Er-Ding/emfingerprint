import numpy as np
import pytest

pytest.importorskip("matplotlib")

from emfingerprint import default_models, compare_models  # noqa: E402
from emfingerprint.plotting import idw_grid, plot_error_cdf, plot_radio_map  # noqa: E402


def test_idw_reproduces_samples_and_ignores_nan():
    pos = np.array([[0.0, 0.0], [10.0, 0.0], [5.0, 5.0]])
    val = np.array([1.0, 3.0, np.nan])
    xs, ys, grid = idw_grid(pos, val, (0, 10), (0, 10), resolution=11)
    assert grid.shape == (11, 11)
    assert grid[0, 0] == pytest.approx(1.0, abs=1e-6)
    assert grid[0, 10] == pytest.approx(3.0, abs=1e-6)
    assert np.isfinite(grid).all()
    with pytest.raises(ValueError):
        idw_grid(pos, np.full(3, np.nan), (0, 1), (0, 1))


def test_plots_saved(tmp_path, dataset):
    p1 = tmp_path / "map.png"
    fig = plot_radio_map(dataset.train, "ap_1", p1, dataset.ap_positions)
    assert p1.stat().st_size > 1000 and fig is not None
    results = compare_models(default_models(), dataset.train, dataset.test)
    p2 = tmp_path / "cdf.png"
    plot_error_cdf(results, p2)
    assert p2.stat().st_size > 1000
    plot_error_cdf({"raw": np.array([1.0, 2.0, 3.0])})
