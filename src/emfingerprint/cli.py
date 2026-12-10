"""Command-line interface: ``emfingerprint {demo,generate,evaluate,locate}``."""

from __future__ import annotations

import argparse
import os
import sys
from typing import Sequence

import numpy as np

from . import __version__
from .database import FingerprintDatabase
from .evaluation import (
    compare_models,
    compare_models_loo,
    default_models,
    format_results_table,
)
from .synthetic import SyntheticConfig, generate_dataset

ALGORITHMS = ("knn", "wknn", "gaussian")
_NAMES = {"knn": "kNN", "wknn": "WKNN", "gaussian": "Gaussian"}


def _select_models(args: argparse.Namespace):
    models = default_models(k=args.k, fill_value=args.fill_value)
    wanted = [a.strip().lower() for a in args.algorithms.split(",") if a.strip()]
    unknown = [a for a in wanted if a not in ALGORITHMS]
    if unknown:
        raise SystemExit(f"error: unknown algorithm(s) {unknown}; choose from {list(ALGORITHMS)}")
    return {_NAMES[a]: models[_NAMES[a]] for a in wanted}


def _add_model_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--algorithms", default=",".join(ALGORITHMS),
                   help="comma-separated subset of knn,wknn,gaussian (default: all)")
    p.add_argument("-k", type=int, default=5, help="neighbours for kNN/WKNN (default: 5)")
    p.add_argument("--fill-value", type=float, default=-100.0,
                   help="value substituted for missing measurements (default: -100)")


def _cmd_demo(args: argparse.Namespace) -> int:
    cfg = SyntheticConfig(
        width=args.width, height=args.height, n_aps=args.aps,
        grid_spacing=args.spacing, seed=args.seed,
    )
    data = generate_dataset(cfg)
    print(
        f"Synthetic scenario: {cfg.width:g} x {cfg.height:g} m, {cfg.n_aps} APs, "
        f"{len(data.train)} training fingerprints "
        f"({len(data.train.unique_positions())} reference points), "
        f"{len(data.test)} test queries, seed={cfg.seed}"
    )
    results = compare_models(_select_models(args), data.train, data.test)
    print()
    print(format_results_table(results))
    if args.output_dir:
        os.makedirs(args.output_dir, exist_ok=True)
        data.train.to_csv(os.path.join(args.output_dir, "db.csv"))
        data.test.to_csv(os.path.join(args.output_dir, "queries.csv"))
        print(f"\nWrote db.csv and queries.csv to {args.output_dir}")
        _try_plots(args.output_dir, data, results)
    return 0


def _try_plots(out_dir: str, data, results) -> None:
    try:
        from .plotting import plot_error_cdf, plot_radio_map
    except ImportError:  # pragma: no cover
        print("matplotlib not installed; skipping plots")
        return
    try:
        plot_radio_map(data.train, 0, os.path.join(out_dir, "radio_map.png"), data.ap_positions)
        plot_error_cdf(results, os.path.join(out_dir, "error_cdf.png"))
    except ImportError:
        print("matplotlib not installed; skipping plots")
        return
    print(f"Wrote radio_map.png and error_cdf.png to {out_dir}")


def _cmd_generate(args: argparse.Namespace) -> int:
    cfg = SyntheticConfig(
        width=args.width, height=args.height, n_aps=args.aps, grid_spacing=args.spacing,
        samples_per_point=args.samples_per_point, n_queries=args.queries, seed=args.seed,
    )
    data = generate_dataset(cfg)
    data.train.to_csv(args.db)
    data.test.to_csv(args.queries_out)
    print(f"Wrote {len(data.train)} fingerprints to {args.db} and "
          f"{len(data.test)} queries to {args.queries_out}")
    return 0


def _cmd_evaluate(args: argparse.Namespace) -> int:
    db = FingerprintDatabase.from_csv(args.db)
    models = _select_models(args)
    if args.queries:
        queries = FingerprintDatabase.from_csv(args.queries)
        if not queries.has_positions:
            raise SystemExit("error: the queries file needs x and y columns to evaluate errors")
        if queries.feature_names != db.feature_names:
            raise SystemExit("error: query feature columns do not match the database")
        results = compare_models(models, db, queries)
        print(f"Evaluated {len(queries)} queries against {len(db)} reference fingerprints")
    elif args.loo:
        results = compare_models_loo(models, db)
        print(f"Leave-one-location-out evaluation on {len(db)} fingerprints")
    else:
        raise SystemExit("error: provide --queries FILE or --loo")
    print()
    print(format_results_table(results, unit=args.unit))
    if args.cdf_plot:
        from .plotting import plot_error_cdf

        plot_error_cdf(results, args.cdf_plot, unit=args.unit)
        print(f"\nWrote error CDF to {args.cdf_plot}")
    return 0


def _cmd_locate(args: argparse.Namespace) -> int:
    db = FingerprintDatabase.from_csv(args.db)
    queries = FingerprintDatabase.from_csv(args.queries)
    if queries.feature_names != db.feature_names:
        raise SystemExit("error: query feature columns do not match the database")
    name = _NAMES[args.algorithm]
    model = default_models(k=args.k, fill_value=args.fill_value)[name]
    model.fit(db.features, db.require_positions())
    pred = model.predict(queries.features)
    out = sys.stdout if args.output in (None, "-") else open(args.output, "w", encoding="utf-8")
    try:
        out.write("x,y\n")
        for x, y in pred:
            out.write(f"{x:.4f},{y:.4f}\n")
    finally:
        if out is not sys.stdout:
            out.close()
    if out is not sys.stdout:
        print(f"Wrote {len(pred)} position estimates to {args.output}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    """Create the argument parser."""
    parser = argparse.ArgumentParser(
        prog="emfingerprint",
        description="Process, visualize and benchmark radio fingerprinting data.",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    def area_args(p: argparse.ArgumentParser) -> None:
        p.add_argument("--seed", type=int, default=0, help="random seed (default: 0)")
        p.add_argument("--width", type=float, default=50.0, help="area width in m")
        p.add_argument("--height", type=float, default=30.0, help="area height in m")
        p.add_argument("--aps", type=int, default=8, help="number of access points")
        p.add_argument("--spacing", type=float, default=2.5, help="reference grid spacing in m")

    p = sub.add_parser("demo", help="generate synthetic data and compare the algorithms")
    area_args(p)
    _add_model_args(p)
    p.add_argument("--output-dir", help="also save db.csv, queries.csv and plots here")
    p.set_defaults(func=_cmd_demo)

    p = sub.add_parser("generate", help="write a synthetic database and query set to CSV")
    area_args(p)
    p.add_argument("--db", default="db.csv", help="output database CSV")
    p.add_argument("--queries-out", default="queries.csv", help="output query CSV")
    p.add_argument("--samples-per-point", type=int, default=3)
    p.add_argument("--queries", type=int, default=200, help="number of query points")
    p.set_defaults(func=_cmd_generate)

    p = sub.add_parser("evaluate", help="evaluate algorithms on CSV data")
    p.add_argument("--db", required=True, help="fingerprint database CSV (x,y,features...)")
    p.add_argument("--queries", help="query CSV with ground-truth x,y")
    p.add_argument("--loo", action="store_true",
                   help="leave-one-location-out on the database instead of --queries")
    p.add_argument("--cdf-plot", help="save error CDF figure (needs matplotlib)")
    p.add_argument("--unit", default="m", help="distance unit label (default: m)")
    _add_model_args(p)
    p.set_defaults(func=_cmd_evaluate)

    p = sub.add_parser("locate", help="estimate positions for query fingerprints")
    p.add_argument("--db", required=True)
    p.add_argument("--queries", required=True)
    p.add_argument("--algorithm", choices=ALGORITHMS, default="wknn")
    p.add_argument("--output", help="output CSV (default: stdout)")
    p.add_argument("-k", type=int, default=5)
    p.add_argument("--fill-value", type=float, default=-100.0)
    p.set_defaults(func=_cmd_locate)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Entry point for the ``emfingerprint`` command."""
    args = build_parser().parse_args(argv)
    try:
        return int(args.func(args))
    except (OSError, ValueError, ImportError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
