"""Fingerprint-matching localization algorithms.

Every locator implements the same interface::

    locator.fit(features, positions)   # features: (n, m), positions: (n, 2)
    locator.predict(features)          # -> (q, 2) estimated positions

Locators do not accept ``NaN``; run a :class:`~emfingerprint.preprocessing.SimpleImputer`
first (or wrap both in a :class:`~emfingerprint.preprocessing.Pipeline`).
"""

from __future__ import annotations

from typing import Protocol, runtime_checkable

import numpy as np


@runtime_checkable
class Locator(Protocol):
    """Protocol shared by all localization algorithms."""

    def fit(self, features: np.ndarray, positions: np.ndarray) -> "Locator": ...

    def predict(self, features: np.ndarray) -> np.ndarray: ...


def _validate_fit(features: np.ndarray, positions: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    X = np.asarray(features, dtype=float)
    P = np.asarray(positions, dtype=float)
    if X.ndim != 2:
        raise ValueError("features must be 2-D (n_samples, n_features)")
    if P.shape != (X.shape[0], 2):
        raise ValueError(f"positions must have shape ({X.shape[0]}, 2), got {P.shape}")
    if X.shape[0] == 0:
        raise ValueError("cannot fit on an empty database")
    if np.isnan(X).any():
        raise ValueError("features contain NaN; impute missing values first")
    return X, P


def _validate_predict(features: np.ndarray, n_features: int) -> np.ndarray:
    X = np.asarray(features, dtype=float)
    if X.ndim == 1:
        X = X[None, :]
    if X.ndim != 2 or X.shape[1] != n_features:
        raise ValueError(f"expected features of shape (q, {n_features}), got {X.shape}")
    if np.isnan(X).any():
        raise ValueError("features contain NaN; impute missing values first")
    return X


class KNNLocator:
    """k-nearest-neighbour fingerprint matching (unweighted centroid).

    The position estimate is the mean position of the ``k`` reference
    fingerprints closest to the query in feature space.

    Args:
        k: Number of neighbours (clipped to the database size).
        p: Order of the Minkowski distance (2 = Euclidean, 1 = Manhattan).
    """

    weighted = False

    def __init__(self, k: int = 3, p: float = 2.0):
        if k < 1:
            raise ValueError("k must be >= 1")
        if p < 1:
            raise ValueError("p must be >= 1")
        self.k = int(k)
        self.p = float(p)
        self._X: np.ndarray | None = None
        self._P: np.ndarray | None = None

    def fit(self, features: np.ndarray, positions: np.ndarray) -> "KNNLocator":
        """Store the reference fingerprints."""
        self._X, self._P = _validate_fit(features, positions)
        return self

    def _weights(self, dist: np.ndarray) -> np.ndarray:
        return np.ones_like(dist)

    def predict(self, features: np.ndarray) -> np.ndarray:
        """Estimate positions for the query fingerprints."""
        if self._X is None or self._P is None:
            raise RuntimeError(f"{type(self).__name__} is not fitted")
        Q = _validate_predict(features, self._X.shape[1])
        k = min(self.k, self._X.shape[0])
        out = np.empty((Q.shape[0], 2))
        for start in range(0, Q.shape[0], 512):
            chunk = Q[start : start + 512]
            diff = np.abs(chunk[:, None, :] - self._X[None, :, :])
            if self.p == 2.0:
                dist = np.sqrt((diff**2).sum(axis=2))
            elif self.p == 1.0:
                dist = diff.sum(axis=2)
            else:
                dist = (diff**self.p).sum(axis=2) ** (1.0 / self.p)
            idx = np.argpartition(dist, k - 1, axis=1)[:, :k]
            d_k = np.take_along_axis(dist, idx, axis=1)
            w = self._weights(d_k)
            w = w / w.sum(axis=1, keepdims=True)
            out[start : start + 512] = np.einsum("qk,qkd->qd", w, self._P[idx])
        return out


class WKNNLocator(KNNLocator):
    """Weighted kNN: neighbours are weighted by ``1 / (distance + eps) ** power``.

    Args:
        k: Number of neighbours.
        p: Order of the Minkowski feature distance.
        power: Exponent of the inverse-distance weight.
        eps: Small constant avoiding division by zero for exact matches.
    """

    weighted = True

    def __init__(self, k: int = 5, p: float = 2.0, power: float = 1.0, eps: float = 1e-6):
        super().__init__(k=k, p=p)
        self.power = float(power)
        self.eps = float(eps)

    def _weights(self, dist: np.ndarray) -> np.ndarray:
        return 1.0 / (dist + self.eps) ** self.power


class GaussianLocator:
    """Probabilistic fingerprinting with independent Gaussian likelihoods.

    Measurements are grouped by reference position. For every position and
    feature a Gaussian is estimated from the training samples. For a query
    ``z`` the log-likelihood of each reference position is summed over
    features, converted to a posterior (uniform prior), and the position
    estimate is either the posterior mean or the most probable position.

    When a position has only one sample (no variance information) the
    standard deviation falls back to ``sigma`` (or, if ``sigma`` is ``None``,
    to the pooled standard deviation of multi-sample positions, or 4.0 if
    there are none). Estimated variances are shrunk towards that fallback with
    weight ``prior_weight`` and floored at ``min_std``.

    Args:
        estimate: ``"mean"`` (posterior mean) or ``"map"`` (best position).
        sigma: Fallback standard deviation (same unit as the features).
        min_std: Lower bound for any standard deviation.
        prior_weight: Pseudo-sample count of the shrinkage prior.
    """

    DEFAULT_SIGMA = 4.0

    def __init__(
        self,
        estimate: str = "mean",
        sigma: float | None = None,
        min_std: float = 1.0,
        prior_weight: float = 2.0,
    ):
        if estimate not in {"mean", "map"}:
            raise ValueError("estimate must be 'mean' or 'map'")
        if min_std <= 0 or prior_weight <= 0:
            raise ValueError("min_std and prior_weight must be positive")
        self.estimate = estimate
        self.sigma = sigma
        self.min_std = float(min_std)
        self.prior_weight = float(prior_weight)
        self.positions_: np.ndarray | None = None
        self.means_: np.ndarray | None = None
        self.variances_: np.ndarray | None = None

    def fit(self, features: np.ndarray, positions: np.ndarray) -> "GaussianLocator":
        """Estimate per-position Gaussian parameters."""
        X, P = _validate_fit(features, positions)
        locs, inverse = np.unique(P, axis=0, return_inverse=True)
        inverse = inverse.reshape(-1)
        n_loc, n_feat = len(locs), X.shape[1]
        counts = np.bincount(inverse, minlength=n_loc).astype(float)
        sums = np.zeros((n_loc, n_feat))
        np.add.at(sums, inverse, X)
        means = sums / counts[:, None]
        sq = np.zeros((n_loc, n_feat))
        np.add.at(sq, inverse, (X - means[inverse]) ** 2)
        if self.sigma is not None:
            fallback = float(self.sigma)
        elif (counts > 1).any():
            dof = (counts - 1).sum()
            fallback = max(float(np.sqrt(sq.sum() / (dof * n_feat))), self.min_std)
        else:
            fallback = self.DEFAULT_SIGMA
        var = (sq + self.prior_weight * fallback**2) / (
            counts[:, None] - 1.0 + self.prior_weight
        )
        self.positions_ = locs
        self.means_ = means
        self.variances_ = np.maximum(var, self.min_std**2)
        return self

    def log_likelihood(self, features: np.ndarray) -> np.ndarray:
        """Log-likelihood of each query under each reference position.

        Returns an array of shape ``(q, n_positions)``.
        """
        if self.means_ is None or self.variances_ is None:
            raise RuntimeError("GaussianLocator is not fitted")
        Q = _validate_predict(features, self.means_.shape[1])
        log_norm = np.log(2 * np.pi * self.variances_).sum(axis=1)
        out = np.empty((Q.shape[0], self.means_.shape[0]))
        for start in range(0, Q.shape[0], 128):
            chunk = Q[start : start + 128]
            sq = (chunk[:, None, :] - self.means_[None, :, :]) ** 2 / self.variances_[None]
            out[start : start + 128] = -0.5 * (sq.sum(axis=2) + log_norm[None, :])
        return out

    def predict_proba(self, features: np.ndarray) -> np.ndarray:
        """Posterior probability of each reference position (uniform prior)."""
        ll = self.log_likelihood(features)
        ll -= ll.max(axis=1, keepdims=True)
        p = np.exp(ll)
        return p / p.sum(axis=1, keepdims=True)

    def predict(self, features: np.ndarray) -> np.ndarray:
        """Estimate positions for the query fingerprints."""
        proba = self.predict_proba(features)
        assert self.positions_ is not None
        if self.estimate == "map":
            return self.positions_[np.argmax(proba, axis=1)]
        return proba @ self.positions_
