"""Optional visualization helpers (requires ``matplotlib``).

Install with ``pip install emfingerprint[plot]``. The functions build
``matplotlib.figure.Figure`` objects directly (no global pyplot state), so they
work headless; pass ``path`` to save an image.
"""

from __future__ import annotations

from typing import Mapping

import numpy as np

from .database import FingerprintDatabase, PathLike
from .evaluation import error_cdf


def _figure(figsize: tuple[float, float]):
    try:
        from matplotlib.figure import Figure
    except ImportError as exc:  # pragma: no cover - depends on environment
        raise ImportError(
            "matplotlib is required for plotting: pip install emfingerprint[plot]"
        ) from exc
    return Figure(figsize=figsize, layout="constrained")


def idw_grid(
    positions: np.ndarray,
    values: np.ndarray,
    xlim: tuple[float, float],
    ylim: tuple[float, float],
    resolution: int = 100,
    power: float = 2.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Interpolate scattered values on a regular grid (inverse-distance weighting).
    Repeated measurements at one position are averaged.

    Returns ``(xs, ys, grid)`` with ``grid`` of shape ``(resolution, resolution)``
    indexed ``[y, x]``. Samples whose value is ``NaN`` are ignored.
    """
    pos = np.asarray(positions, dtype=float)
    val = np.asarray(values, dtype=float)
    ok = ~np.isnan(val)
    if not ok.any():
        raise ValueError("no finite values to interpolate")
    pos, val = pos[ok], val[ok]
    # Average repeated measurements at the same position.
    pos, inv = np.unique(pos, axis=0, return_inverse=True)
    inv = inv.reshape(-1)
    val = np.bincount(inv, weights=val) / np.bincount(inv)
    xs = np.linspace(xlim[0], xlim[1], resolution)
    ys = np.linspace(ylim[0], ylim[1], resolution)
    gx, gy = np.meshgrid(xs, ys)
    pts = np.column_stack([gx.ravel(), gy.ravel()])
    out = np.empty(len(pts))
    for s in range(0, len(pts), 2048):
        chunk = pts[s : s + 2048]
        d = np.linalg.norm(chunk[:, None, :] - pos[None, :, :], axis=2)
        w = 1.0 / np.maximum(d, 1e-9) ** power
        out[s : s + 2048] = (w * val[None, :]).sum(axis=1) / w.sum(axis=1)
    return xs, ys, out.reshape(resolution, resolution)


def plot_radio_map(
    db: FingerprintDatabase,
    feature: int | str = 0,
    path: PathLike | None = None,
    ap_positions: np.ndarray | None = None,
    resolution: int = 120,
    unit: str = "dBm",
):
    """Heat map of one feature over the surveyed area.

    Args:
        db: Database with positions.
        feature: Feature name or column index to display.
        path: If given, the figure is saved there (format from the extension).
        ap_positions: Optional access point coordinates to overlay.
        resolution: Grid resolution of the interpolated map.
        unit: Colour-bar label.

    Returns:
        The ``matplotlib.figure.Figure``.
    """
    P = db.require_positions()
    j = db.feature_index(feature)
    xs, ys, grid = idw_grid(
        P,
        db.features[:, j],
        (P[:, 0].min(), P[:, 0].max()),
        (P[:, 1].min(), P[:, 1].max()),
        resolution,
    )
    fig = _figure((7, 5))
    ax = fig.add_subplot(111)
    mesh = ax.pcolormesh(xs, ys, grid, shading="auto", cmap="viridis")
    fig.colorbar(mesh, ax=ax, label=f"{db.feature_names[j]} ({unit})")
    ax.scatter(P[:, 0], P[:, 1], s=4, c="white", alpha=0.5, linewidths=0, label="samples")
    if ap_positions is not None:
        ap = np.asarray(ap_positions)
        ax.scatter(ap[:, 0], ap[:, 1], marker="^", s=70, c="red", edgecolors="k", label="APs")
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    ax.set_title(f"Radio map: {db.feature_names[j]}")
    ax.set_aspect("equal")
    ax.legend(loc="upper right", fontsize=8)
    if path is not None:
        fig.savefig(path, dpi=150)
    return fig


def plot_error_cdf(
    errors: Mapping[str, np.ndarray],
    path: PathLike | None = None,
    unit: str = "m",
):
    """Plot localization error CDF curves, one per algorithm.

    Args:
        errors: Mapping from algorithm name to its error vector (or to any
            object with an ``errors`` attribute, such as ``EvaluationResult``).
        path: If given, the figure is saved there.
        unit: Distance unit for the x-axis label.
    """
    fig = _figure((6, 4))
    ax = fig.add_subplot(111)
    for name, e in errors.items():
        x, p = error_cdf(getattr(e, "errors", e))
        ax.step(x, p, where="post", label=name)
    ax.set_xlabel(f"Localization error ({unit})")
    ax.set_ylabel("CDF")
    ax.set_ylim(0, 1.01)
    ax.set_xlim(left=0)
    ax.grid(alpha=0.3)
    ax.legend(loc="lower right")
    ax.set_title("Localization error CDF")
    if path is not None:
        fig.savefig(path, dpi=150)
    return fig
