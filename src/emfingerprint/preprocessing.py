"""Feature preprocessing: imputation, scaling, feature selection, pipelines.

All transformers follow a small scikit-learn-like protocol: ``fit(X)`` returns
``self``, ``transform(X)`` returns a new array, and ``fit_transform(X)`` does
both. ``X`` is an array of shape ``(n_samples, n_features)``.
"""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np

DEFAULT_FILL_DBM = -100.0


def _as_2d(X: Any) -> np.ndarray:
    arr = np.asarray(X, dtype=float)
    if arr.ndim != 2:
        raise ValueError("expected a 2-D array (n_samples, n_features)")
    return arr


class _Transformer:
    """Base class providing ``fit_transform``."""

    def fit(self, X: np.ndarray) -> "_Transformer":  # pragma: no cover - interface
        raise NotImplementedError

    def transform(self, X: np.ndarray) -> np.ndarray:  # pragma: no cover - interface
        raise NotImplementedError

    def fit_transform(self, X: np.ndarray) -> np.ndarray:
        """Fit to ``X`` and return the transformed array."""
        return self.fit(X).transform(X)

    def _check_fitted(self, X: np.ndarray, n_expected: int) -> None:
        if X.shape[1] != n_expected:
            raise ValueError(
                f"expected {n_expected} features, got {X.shape[1]}"
            )


class SimpleImputer(_Transformer):
    """Replace missing values (``NaN``) in each feature column.

    Args:
        strategy: ``"constant"`` (use ``fill_value``, e.g. the receiver noise
            floor for an undetected access point), ``"mean"`` or ``"median"``
            (per-column statistic learned in ``fit``).
        fill_value: Constant used by the ``"constant"`` strategy, and the
            fallback for columns that are entirely missing during ``fit``.
    """

    def __init__(self, strategy: str = "constant", fill_value: float = DEFAULT_FILL_DBM):
        if strategy not in {"constant", "mean", "median"}:
            raise ValueError("strategy must be 'constant', 'mean' or 'median'")
        self.strategy = strategy
        self.fill_value = float(fill_value)
        self.statistics_: np.ndarray | None = None

    def fit(self, X: np.ndarray) -> "SimpleImputer":
        X = _as_2d(X)
        if self.strategy == "constant":
            stats = np.full(X.shape[1], self.fill_value)
        else:
            func = np.nanmean if self.strategy == "mean" else np.nanmedian
            stats = np.full(X.shape[1], self.fill_value)
            for j in range(X.shape[1]):
                col = X[:, j]
                if not np.all(np.isnan(col)):
                    stats[j] = func(col)
        self.statistics_ = stats
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        if self.statistics_ is None:
            raise RuntimeError("SimpleImputer is not fitted")
        X = _as_2d(X)
        self._check_fitted(X, len(self.statistics_))
        return np.where(np.isnan(X), self.statistics_[None, :], X)


class StandardScaler(_Transformer):
    """Standardize each feature to zero mean and unit variance.

    Constant features are left centred but not scaled (their scale is 1).
    """

    def __init__(self) -> None:
        self.mean_: np.ndarray | None = None
        self.scale_: np.ndarray | None = None

    def fit(self, X: np.ndarray) -> "StandardScaler":
        X = _as_2d(X)
        self.mean_ = np.nanmean(X, axis=0)
        scale = np.nanstd(X, axis=0)
        self.scale_ = np.where(scale > 0, scale, 1.0)
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        if self.mean_ is None or self.scale_ is None:
            raise RuntimeError("StandardScaler is not fitted")
        X = _as_2d(X)
        self._check_fitted(X, len(self.mean_))
        return (X - self.mean_) / self.scale_


class MinMaxScaler(_Transformer):
    """Scale each feature linearly to the range ``[0, 1]`` (training range)."""

    def __init__(self) -> None:
        self.min_: np.ndarray | None = None
        self.range_: np.ndarray | None = None

    def fit(self, X: np.ndarray) -> "MinMaxScaler":
        X = _as_2d(X)
        self.min_ = np.nanmin(X, axis=0)
        rng = np.nanmax(X, axis=0) - self.min_
        self.range_ = np.where(rng > 0, rng, 1.0)
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        if self.min_ is None or self.range_ is None:
            raise RuntimeError("MinMaxScaler is not fitted")
        X = _as_2d(X)
        self._check_fitted(X, len(self.min_))
        return (X - self.min_) / self.range_


class VarianceSelector(_Transformer):
    """Keep the features with the largest variance.

    Args:
        threshold: Drop features whose variance is ``<= threshold``.
        k: If given, additionally keep only the ``k`` highest-variance features
            (original column order is preserved).
    """

    def __init__(self, threshold: float = 0.0, k: int | None = None):
        if k is not None and k < 1:
            raise ValueError("k must be >= 1")
        self.threshold = float(threshold)
        self.k = k
        self.variances_: np.ndarray | None = None
        self.support_: np.ndarray | None = None

    def fit(self, X: np.ndarray) -> "VarianceSelector":
        X = _as_2d(X)
        var = np.nanvar(X, axis=0)
        support = var > self.threshold
        if self.k is not None and support.sum() > self.k:
            candidates = np.flatnonzero(support)
            order = candidates[np.argsort(-var[candidates], kind="stable")]
            support = np.zeros_like(support)
            support[order[: self.k]] = True
        if not support.any():
            raise ValueError("no feature satisfies the variance criterion")
        self.variances_ = var
        self.support_ = support
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        if self.support_ is None:
            raise RuntimeError("VarianceSelector is not fitted")
        X = _as_2d(X)
        self._check_fitted(X, len(self.support_))
        return X[:, self.support_]

    def get_support(self, indices: bool = False) -> np.ndarray:
        """Boolean mask (or integer indices) of the selected features."""
        if self.support_ is None:
            raise RuntimeError("VarianceSelector is not fitted")
        return np.flatnonzero(self.support_) if indices else self.support_.copy()


class Pipeline:
    """Chain transformers in front of a locator.

    The pipeline exposes the same ``fit(X, positions)`` / ``predict(X)``
    interface as the locators in :mod:`emfingerprint.localization`.

    Example:
        >>> from emfingerprint import Pipeline, SimpleImputer, WKNNLocator
        >>> model = Pipeline([SimpleImputer(fill_value=-100)], WKNNLocator(k=4))
    """

    def __init__(self, steps: Sequence[_Transformer], locator: Any):
        self.steps = list(steps)
        self.locator = locator

    def fit(self, X: np.ndarray, positions: np.ndarray) -> "Pipeline":
        """Fit all transformers in order, then the locator."""
        Z = _as_2d(X)
        for step in self.steps:
            Z = step.fit_transform(Z)
        self.locator.fit(Z, positions)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Transform ``X`` and return predicted ``(n, 2)`` positions."""
        Z = _as_2d(X)
        for step in self.steps:
            Z = step.transform(Z)
        return self.locator.predict(Z)
