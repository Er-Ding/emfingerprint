"""Synthetic radio-fingerprint generator.

Signal strength of access point ``a`` at position ``p`` follows a log-distance
path-loss model with spatially correlated shadow fading and per-measurement
noise::

    RSSI_a(p) = P0 - 10 * n * log10(max(|p - ap_a|, d0) / d0) + S_a(p) + e

``S_a`` is a smooth zero-mean Gaussian random field (standard deviation
``shadow_sigma_db``, correlation length ``shadow_corr_length`` metres)
generated with random Fourier features, so nearby positions see similar
shadowing, as in real buildings. ``e`` is independent noise of standard
deviation ``noise_sigma_db`` drawn for every measurement. Readings below
``sensitivity_dbm`` are reported as missing (``NaN``).

Everything is driven by a seed, so datasets are exactly reproducible.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .database import FingerprintDatabase

_N_FOURIER = 64


@dataclass(frozen=True)
class SyntheticConfig:
    """Parameters of the synthetic environment (lengths in metres, levels in dB/dBm)."""

    width: float = 50.0
    height: float = 30.0
    n_aps: int = 8
    grid_spacing: float = 2.5
    samples_per_point: int = 3
    n_queries: int = 200
    tx_power_dbm: float = -30.0  # RSSI at the reference distance d0
    path_loss_exponent: float = 3.0
    reference_distance: float = 1.0
    shadow_sigma_db: float = 4.0
    shadow_corr_length: float = 8.0
    noise_sigma_db: float = 2.0
    sensitivity_dbm: float | None = -95.0
    seed: int | None = 0

    def validate(self) -> None:
        """Raise ``ValueError`` for impossible parameter values."""
        if self.width <= 0 or self.height <= 0:
            raise ValueError("width and height must be positive")
        if self.n_aps < 1:
            raise ValueError("n_aps must be >= 1")
        if self.grid_spacing <= 0:
            raise ValueError("grid_spacing must be positive")
        if self.samples_per_point < 1 or self.n_queries < 1:
            raise ValueError("samples_per_point and n_queries must be >= 1")
        if self.shadow_corr_length <= 0:
            raise ValueError("shadow_corr_length must be positive")
        if self.shadow_sigma_db < 0 or self.noise_sigma_db < 0:
            raise ValueError("sigma values must be non-negative")


class RadioEnvironment:
    """A fixed set of access points plus shadow-fading fields.

    Use :func:`generate_dataset` for the common case; this class is exposed for
    sampling additional measurements from the same environment.
    """

    def __init__(self, config: SyntheticConfig, rng: np.random.Generator):
        config.validate()
        self.config = config
        margin_x, margin_y = 0.05 * config.width, 0.05 * config.height
        self.ap_positions = np.column_stack(
            [
                rng.uniform(margin_x, config.width - margin_x, config.n_aps),
                rng.uniform(margin_y, config.height - margin_y, config.n_aps),
            ]
        )
        self._omega = rng.normal(
            0.0, 1.0 / config.shadow_corr_length, size=(config.n_aps, _N_FOURIER, 2)
        )
        self._phase = rng.uniform(0.0, 2 * np.pi, size=(config.n_aps, _N_FOURIER))

    @property
    def feature_names(self) -> list[str]:
        """Names ``ap_1 ... ap_N`` of the generated features."""
        return [f"ap_{i + 1}" for i in range(self.config.n_aps)]

    def mean_rssi(self, positions: np.ndarray) -> np.ndarray:
        """Noise-free RSSI (path loss + shadowing) at ``positions``, shape ``(n, n_aps)``."""
        c = self.config
        P = np.asarray(positions, dtype=float).reshape(-1, 2)
        d = np.linalg.norm(P[:, None, :] - self.ap_positions[None, :, :], axis=2)
        d = np.maximum(d, c.reference_distance)
        path = c.tx_power_dbm - 10.0 * c.path_loss_exponent * np.log10(d / c.reference_distance)
        arg = np.einsum("nd,akd->nak", P, self._omega) + self._phase[None]
        shadow = c.shadow_sigma_db * np.sqrt(2.0 / _N_FOURIER) * np.cos(arg).sum(axis=2)
        return path + shadow

    def measure(
        self, positions: np.ndarray, rng: np.random.Generator, n_samples: int = 1
    ) -> FingerprintDatabase:
        """Draw ``n_samples`` noisy measurements at each position."""
        c = self.config
        P = np.repeat(np.asarray(positions, dtype=float).reshape(-1, 2), n_samples, axis=0)
        rssi = self.mean_rssi(P) + rng.normal(0.0, c.noise_sigma_db, size=(len(P), c.n_aps))
        if c.sensitivity_dbm is not None:
            rssi = np.where(rssi < c.sensitivity_dbm, np.nan, rssi)
        return FingerprintDatabase(rssi, P, self.feature_names)


@dataclass
class SyntheticDataset:
    """Output of :func:`generate_dataset`.

    Attributes:
        train: Reference-point database on a regular grid.
        test: Query measurements at random positions (with ground truth).
        ap_positions: Access point coordinates, shape ``(n_aps, 2)``.
        config: The configuration used.
    """

    train: FingerprintDatabase
    test: FingerprintDatabase
    ap_positions: np.ndarray
    config: SyntheticConfig


def grid_points(width: float, height: float, spacing: float) -> np.ndarray:
    """Regular grid of reference points covering ``[0, width] x [0, height]``."""
    xs = np.arange(0.0, width + 1e-9, spacing)
    ys = np.arange(0.0, height + 1e-9, spacing)
    gx, gy = np.meshgrid(xs, ys)
    return np.column_stack([gx.ravel(), gy.ravel()])


def generate_dataset(config: SyntheticConfig | None = None, **overrides: float) -> SyntheticDataset:
    """Generate reproducible training and test fingerprints.

    Args:
        config: Environment parameters; defaults to :class:`SyntheticConfig`.
        **overrides: Individual :class:`SyntheticConfig` fields to override,
            e.g. ``generate_dataset(seed=3, n_aps=12)``.
    """
    if config is None:
        config = SyntheticConfig(**overrides)  # type: ignore[arg-type]
    elif overrides:
        config = SyntheticConfig(**{**config.__dict__, **overrides})  # type: ignore[arg-type]
    seeds = np.random.SeedSequence(config.seed).spawn(3)
    env = RadioEnvironment(config, np.random.default_rng(seeds[0]))
    train = env.measure(
        grid_points(config.width, config.height, config.grid_spacing),
        np.random.default_rng(seeds[1]),
        config.samples_per_point,
    )
    rng_q = np.random.default_rng(seeds[2])
    queries = np.column_stack(
        [
            rng_q.uniform(0.0, config.width, config.n_queries),
            rng_q.uniform(0.0, config.height, config.n_queries),
        ]
    )
    test = env.measure(queries, rng_q, 1)
    return SyntheticDataset(train, test, env.ap_positions.copy(), config)
