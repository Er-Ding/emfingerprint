"""Localization error metrics and benchmarking utilities."""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from typing import Mapping

import numpy as np

from .database import FingerprintDatabase
from .localization import GaussianLocator, KNNLocator, Locator, WKNNLocator
from .preprocessing import Pipeline, SimpleImputer

DEFAULT_QUANTILES = (0.75, 0.9)


def position_errors(true_positions: np.ndarray, predicted: np.ndarray) -> np.ndarray:
    """Euclidean distance between true and predicted positions, shape ``(n,)``."""
    t = np.asarray(true_positions, dtype=float)
    p = np.asarray(predicted, dtype=float)
    if t.shape != p.shape or t.ndim != 2:
        raise ValueError(f"shape mismatch: {t.shape} vs {p.shape}")
    return np.linalg.norm(t - p, axis=1)


def summarize_errors(
    errors: np.ndarray, quantiles: tuple[float, ...] = DEFAULT_QUANTILES
) -> dict[str, float]:
    """Summary statistics of an error vector.

    Returns a dict with ``n``, ``mean``, ``median``, ``rmse``, ``max`` and one
    ``p<NN>`` entry per requested quantile (e.g. ``p75``, ``p90``).
    """
    e = np.asarray(errors, dtype=float)
    if e.ndim != 1 or e.size == 0:
        raise ValueError("errors must be a non-empty 1-D array")
    out: dict[str, float] = {
        "n": float(e.size),
        "mean": float(e.mean()),
        "median": float(np.median(e)),
        "rmse": float(np.sqrt(np.mean(e**2))),
    }
    for q in quantiles:
        if not 0.0 <= q <= 1.0:
            raise ValueError("quantiles must be in [0, 1]")
        out[f"p{int(round(q * 100))}"] = float(np.quantile(e, q))
    out["max"] = float(e.max())
    return out


def error_cdf(errors: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Empirical CDF of the errors.

    Returns ``(x, p)`` where ``x`` is the sorted errors and ``p[i]`` is the
    fraction of samples with error ``<= x[i]``.
    """
    e = np.sort(np.asarray(errors, dtype=float).ravel())
    if e.size == 0:
        raise ValueError("errors must not be empty")
    return e, np.arange(1, e.size + 1) / e.size


@dataclass
class EvaluationResult:
    """Errors and summary statistics of one algorithm."""

    name: str
    errors: np.ndarray
    summary: dict[str, float] = field(default_factory=dict)

    def cdf(self) -> tuple[np.ndarray, np.ndarray]:
        """Empirical error CDF ``(x, p)``."""
        return error_cdf(self.errors)


def evaluate_split(
    model: Locator,
    train: FingerprintDatabase,
    test: FingerprintDatabase,
    name: str = "model",
    quantiles: tuple[float, ...] = DEFAULT_QUANTILES,
) -> EvaluationResult:
    """Fit ``model`` on ``train`` and evaluate it on ``test``.

    ``model`` is fitted in place. ``test`` must contain ground-truth positions.
    """
    model.fit(train.features, train.require_positions())
    pred = model.predict(test.features)
    errors = position_errors(test.require_positions(), pred)
    return EvaluationResult(name, errors, summarize_errors(errors, quantiles))


def leave_one_out(
    model: Locator,
    db: FingerprintDatabase,
    name: str = "model",
    by_position: bool = True,
    quantiles: tuple[float, ...] = DEFAULT_QUANTILES,
) -> EvaluationResult:
    """Leave-one-out cross-validation.

    Args:
        model: Unfitted prototype; a fresh deep copy is fitted for each fold.
        db: Database with positions.
        by_position: If ``True`` (default) all samples measured at the same
            position are held out together (leave-one-*location*-out), which
            avoids optimistic results when positions have repeated samples.
            If ``False`` a single sample is held out.
    """
    P = db.require_positions()
    if by_position:
        _, group = np.unique(P, axis=0, return_inverse=True)
        group = group.reshape(-1)
    else:
        group = np.arange(len(db))
    if len(np.unique(group)) < 2:
        raise ValueError("need at least two positions/samples for leave-one-out")
    errors = np.empty(len(db))
    for g in np.unique(group):
        held = group == g
        m = copy.deepcopy(model)
        m.fit(db.features[~held], P[~held])
        errors[held] = position_errors(P[held], m.predict(db.features[held]))
    return EvaluationResult(name, errors, summarize_errors(errors, quantiles))


def default_models(
    k: int = 5, fill_value: float = -100.0, sigma: float | None = None
) -> dict[str, Pipeline]:
    """The standard benchmark set: kNN, WKNN and Gaussian likelihood.

    Each model is a pipeline that first fills missing values with
    ``fill_value``.
    """
    return {
        "kNN": Pipeline([SimpleImputer(fill_value=fill_value)], KNNLocator(k=k)),
        "WKNN": Pipeline([SimpleImputer(fill_value=fill_value)], WKNNLocator(k=k)),
        "Gaussian": Pipeline(
            [SimpleImputer(fill_value=fill_value)], GaussianLocator(sigma=sigma)
        ),
    }


def compare_models(
    models: Mapping[str, Locator],
    train: FingerprintDatabase,
    test: FingerprintDatabase,
    quantiles: tuple[float, ...] = DEFAULT_QUANTILES,
) -> dict[str, EvaluationResult]:
    """Evaluate several models on the same train/test split."""
    return {
        name: evaluate_split(model, train, test, name, quantiles)
        for name, model in models.items()
    }


def compare_models_loo(
    models: Mapping[str, Locator],
    db: FingerprintDatabase,
    by_position: bool = True,
    quantiles: tuple[float, ...] = DEFAULT_QUANTILES,
) -> dict[str, EvaluationResult]:
    """Leave-one-out evaluation of several models on the same database."""
    return {
        name: leave_one_out(model, db, name, by_position, quantiles)
        for name, model in models.items()
    }


def format_results_table(results: Mapping[str, EvaluationResult], unit: str = "m") -> str:
    """Render results as a fixed-width text table (errors in ``unit``)."""
    if not results:
        return "(no results)"
    keys = [k for k in next(iter(results.values())).summary if k != "n"]
    header = ["Algorithm", "N"] + [f"{k}({unit})" if k != "n" else k for k in keys]
    rows = [header]
    for name, res in results.items():
        rows.append(
            [name, str(int(res.summary["n"]))] + [f"{res.summary[k]:.3f}" for k in keys]
        )
    widths = [max(len(r[i]) for r in rows) for i in range(len(header))]
    lines = []
    for i, r in enumerate(rows):
        lines.append("  ".join(c.ljust(widths[0]) if j == 0 else c.rjust(widths[j]) for j, c in enumerate(r)))
        if i == 0:
            lines.append("  ".join("-" * w for w in widths))
    return "\n".join(lines)
