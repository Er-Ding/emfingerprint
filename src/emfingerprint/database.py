"""Fingerprint database container and CSV input/output.

A fingerprint database stores, for each measurement, a 2-D position (``x``,
``y``) and a vector of features (RSSI of several access points, CSI amplitude
of several subcarriers, ...). Missing measurements are represented by ``NaN``.

CSV layout::

    x,y,ap_1,ap_2,ap_3
    0.0,0.0,-45.2,-70.1,
    2.5,0.0,-47.9,-68.3,-88.0

The ``x`` and ``y`` columns are optional for *query* files (measurements whose
position is unknown). Every other column is treated as a feature. Empty cells,
``nan``, ``NA`` and ``null`` are read as missing values.
"""

from __future__ import annotations

import csv
import os
from dataclasses import dataclass, field
from typing import Iterable, Sequence

import numpy as np

PathLike = str | os.PathLike

_MISSING_TOKENS = {"", "nan", "na", "n/a", "null", "none"}


@dataclass
class FingerprintDatabase:
    """A set of radio measurements, optionally with known positions.

    Attributes:
        features: Array of shape ``(n_samples, n_features)``; ``NaN`` marks a
            missing measurement.
        positions: Array of shape ``(n_samples, 2)`` with ``x, y`` coordinates,
            or ``None`` if the positions are unknown (e.g. query data).
        feature_names: One name per feature column.
    """

    features: np.ndarray
    positions: np.ndarray | None = None
    feature_names: list[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.features = np.asarray(self.features, dtype=float)
        if self.features.ndim != 2:
            raise ValueError("features must be a 2-D array (n_samples, n_features)")
        n, m = self.features.shape
        if self.positions is not None:
            self.positions = np.asarray(self.positions, dtype=float)
            if self.positions.shape != (n, 2):
                raise ValueError(
                    f"positions must have shape ({n}, 2), got {self.positions.shape}"
                )
        if not self.feature_names:
            self.feature_names = [f"f{i + 1}" for i in range(m)]
        else:
            self.feature_names = [str(name) for name in self.feature_names]
        if len(self.feature_names) != m:
            raise ValueError(
                f"expected {m} feature names, got {len(self.feature_names)}"
            )
        if len(set(self.feature_names)) != m:
            raise ValueError("feature names must be unique")

    # ------------------------------------------------------------------ basics
    def __len__(self) -> int:
        return self.features.shape[0]

    @property
    def n_features(self) -> int:
        """Number of feature columns."""
        return self.features.shape[1]

    @property
    def has_positions(self) -> bool:
        """Whether ground-truth positions are available."""
        return self.positions is not None

    def require_positions(self) -> np.ndarray:
        """Return the positions array or raise if the database has none."""
        if self.positions is None:
            raise ValueError("this database has no positions")
        return self.positions

    @classmethod
    def from_arrays(
        cls,
        features: np.ndarray,
        positions: np.ndarray | None = None,
        feature_names: Sequence[str] | None = None,
    ) -> "FingerprintDatabase":
        """Build a database from numpy arrays."""
        return cls(
            features=np.asarray(features, dtype=float),
            positions=None if positions is None else np.asarray(positions, dtype=float),
            feature_names=list(feature_names) if feature_names is not None else [],
        )

    def copy(self) -> "FingerprintDatabase":
        """Return a deep copy."""
        return FingerprintDatabase(
            self.features.copy(),
            None if self.positions is None else self.positions.copy(),
            list(self.feature_names),
        )

    # --------------------------------------------------------------- selection
    def subset(self, indices: Iterable[int] | np.ndarray) -> "FingerprintDatabase":
        """Return a new database with only the given sample indices (or mask)."""
        idx = np.asarray(list(indices) if not isinstance(indices, np.ndarray) else indices)
        return FingerprintDatabase(
            self.features[idx],
            None if self.positions is None else self.positions[idx],
            list(self.feature_names),
        )

    def select_features(self, columns: Iterable[int | str]) -> "FingerprintDatabase":
        """Return a new database restricted to the given feature columns.

        Columns may be given by name or by integer index.
        """
        idx = [self.feature_index(c) for c in columns]
        return FingerprintDatabase(
            self.features[:, idx],
            None if self.positions is None else self.positions.copy(),
            [self.feature_names[i] for i in idx],
        )

    def feature_index(self, feature: int | str) -> int:
        """Resolve a feature name or index to a column index."""
        if isinstance(feature, str):
            try:
                return self.feature_names.index(feature)
            except ValueError:
                raise KeyError(f"unknown feature {feature!r}") from None
        i = int(feature)
        if not -self.n_features <= i < self.n_features:
            raise IndexError(f"feature index {i} out of range")
        return i % self.n_features

    def unique_positions(self) -> np.ndarray:
        """Distinct measurement positions (reference points)."""
        return np.unique(self.require_positions(), axis=0)

    def train_test_split(
        self, test_fraction: float = 0.2, seed: int | None = None
    ) -> tuple["FingerprintDatabase", "FingerprintDatabase"]:
        """Randomly split the samples into a training and a test database."""
        if not 0.0 < test_fraction < 1.0:
            raise ValueError("test_fraction must be in (0, 1)")
        n = len(self)
        n_test = min(max(1, int(round(n * test_fraction))), n - 1)
        perm = np.random.default_rng(seed).permutation(n)
        return self.subset(np.sort(perm[n_test:])), self.subset(np.sort(perm[:n_test]))

    # --------------------------------------------------------------------- csv
    def to_csv(self, path: PathLike) -> None:
        """Write the database to a CSV file (see module docstring for layout)."""
        with open(path, "w", newline="", encoding="utf-8") as fh:
            writer = csv.writer(fh)
            header = (["x", "y"] if self.has_positions else []) + self.feature_names
            writer.writerow(header)
            for i in range(len(self)):
                row: list[str] = []
                if self.positions is not None:
                    row += [_fmt(v) for v in self.positions[i]]
                row += [_fmt(v) for v in self.features[i]]
                writer.writerow(row)

    @classmethod
    def from_csv(cls, path: PathLike) -> "FingerprintDatabase":
        """Read a database from a CSV file with a header row.

        Columns named ``x`` and ``y`` (case-insensitive) hold positions; if
        absent the returned database has ``positions=None``.
        """
        with open(path, newline="", encoding="utf-8-sig") as fh:
            reader = csv.reader(fh)
            try:
                header = [h.strip() for h in next(reader)]
            except StopIteration:
                raise ValueError(f"{path}: empty CSV file") from None
            rows = [r for r in reader if any(cell.strip() for cell in r)]
        lower = [h.lower() for h in header]
        has_xy = "x" in lower and "y" in lower
        if ("x" in lower) != ("y" in lower):
            raise ValueError(f"{path}: need both 'x' and 'y' columns, or neither")
        xi = lower.index("x") if has_xy else -1
        yi = lower.index("y") if has_xy else -1
        feat_cols = [i for i in range(len(header)) if i not in (xi, yi)]
        if not feat_cols:
            raise ValueError(f"{path}: no feature columns found")
        data = np.full((len(rows), len(header)), np.nan)
        for r, row in enumerate(rows):
            if len(row) != len(header):
                raise ValueError(
                    f"{path}: row {r + 2} has {len(row)} cells, expected {len(header)}"
                )
            for c, cell in enumerate(row):
                data[r, c] = _parse(cell, path, r + 2)
        positions = data[:, [xi, yi]] if has_xy else None
        if positions is not None and np.isnan(positions).any():
            raise ValueError(f"{path}: x/y columns must not contain missing values")
        return cls(data[:, feat_cols], positions, [header[i] for i in feat_cols])


def read_csv(path: PathLike) -> FingerprintDatabase:
    """Read a fingerprint database from CSV. Alias of ``FingerprintDatabase.from_csv``."""
    return FingerprintDatabase.from_csv(path)


def write_csv(db: FingerprintDatabase, path: PathLike) -> None:
    """Write a fingerprint database to CSV. Alias of ``FingerprintDatabase.to_csv``."""
    db.to_csv(path)


def _fmt(value: float) -> str:
    return "" if np.isnan(value) else format(float(value), ".10g")


def _parse(cell: str, path: PathLike, line: int) -> float:
    text = cell.strip()
    if text.lower() in _MISSING_TOKENS:
        return float("nan")
    try:
        return float(text)
    except ValueError:
        raise ValueError(f"{path}: line {line}: cannot parse {cell!r} as a number") from None
