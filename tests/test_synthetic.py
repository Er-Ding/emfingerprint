import numpy as np
import pytest

from emfingerprint import SyntheticConfig, generate_dataset


def test_reproducible_and_seed_sensitive():
    a = generate_dataset(seed=3)
    b = generate_dataset(seed=3)
    c = generate_dataset(seed=4)
    np.testing.assert_array_equal(a.train.features, b.train.features)
    np.testing.assert_array_equal(a.test.positions, b.test.positions)
    assert not np.array_equal(
        np.nan_to_num(a.train.features), np.nan_to_num(c.train.features)
    )


def test_shapes_and_ranges():
    cfg = SyntheticConfig(width=20, height=10, n_aps=5, grid_spacing=5, samples_per_point=2,
                          n_queries=17, seed=1)
    d = generate_dataset(cfg)
    assert d.train.n_features == 5 and d.train.feature_names[0] == "ap_1"
    assert len(d.train.unique_positions()) == 5 * 3  # x: 0,5,10,15,20  y: 0,5,10
    assert len(d.train) == 15 * 2
    assert len(d.test) == 17
    P = d.test.positions
    assert (P[:, 0] >= 0).all() and (P[:, 0] <= 20).all()
    assert (P[:, 1] >= 0).all() and (P[:, 1] <= 10).all()
    assert d.ap_positions.shape == (5, 2)


def test_signal_decreases_with_distance_and_sensitivity():
    d = generate_dataset(n_aps=1, shadow_sigma_db=0.0, noise_sigma_db=0.0,
                         sensitivity_dbm=None, width=100, height=10, seed=2)
    P = d.train.positions
    dist = np.linalg.norm(P - d.ap_positions[0], axis=1)
    order = np.argsort(dist)
    rssi = d.train.features[order, 0]
    assert (np.diff(rssi) <= 1e-9).all()
    cut = generate_dataset(n_aps=3, sensitivity_dbm=-70.0, seed=2)
    assert np.isnan(cut.train.features).any()
    assert np.nanmin(cut.train.features) >= -70.0


def test_shadowing_is_spatially_smooth():
    from emfingerprint.synthetic import RadioEnvironment

    cfg = SyntheticConfig(n_aps=1, path_loss_exponent=0.0, shadow_sigma_db=4.0,
                          shadow_corr_length=8.0)
    env = RadioEnvironment(cfg, np.random.default_rng(0))
    pts = np.random.default_rng(1).uniform(0, 40, size=(2000, 2))
    near = env.mean_rssi(pts + 0.2) - env.mean_rssi(pts)
    far = env.mean_rssi(pts[::-1]) - env.mean_rssi(pts)
    assert near.std() < 0.2 * far.std()


def test_invalid_config():
    with pytest.raises(ValueError):
        generate_dataset(n_aps=0)
    with pytest.raises(ValueError):
        generate_dataset(grid_spacing=-1)
