"""emfingerprint: tools for radio (RSSI / CSI-amplitude) fingerprinting data."""

from .database import FingerprintDatabase, read_csv, write_csv
from .evaluation import (
    EvaluationResult,
    compare_models,
    compare_models_loo,
    default_models,
    error_cdf,
    evaluate_split,
    format_results_table,
    leave_one_out,
    position_errors,
    summarize_errors,
)
from .localization import GaussianLocator, KNNLocator, Locator, WKNNLocator
from .preprocessing import (
    MinMaxScaler,
    Pipeline,
    SimpleImputer,
    StandardScaler,
    VarianceSelector,
)
from .synthetic import RadioEnvironment, SyntheticConfig, SyntheticDataset, generate_dataset

__version__ = "0.1.0"

__all__ = [
    "FingerprintDatabase",
    "read_csv",
    "write_csv",
    "SimpleImputer",
    "StandardScaler",
    "MinMaxScaler",
    "VarianceSelector",
    "Pipeline",
    "Locator",
    "KNNLocator",
    "WKNNLocator",
    "GaussianLocator",
    "position_errors",
    "summarize_errors",
    "error_cdf",
    "EvaluationResult",
    "evaluate_split",
    "leave_one_out",
    "compare_models",
    "compare_models_loo",
    "default_models",
    "format_results_table",
    "SyntheticConfig",
    "SyntheticDataset",
    "RadioEnvironment",
    "generate_dataset",
    "__version__",
]
