# emfingerprint

A small, dependency-light Python library for **radio (electromagnetic) fingerprint
localization**: load, preprocess, visualize and benchmark RSSI / CSI-amplitude
fingerprint databases, and compare classic fingerprint-matching algorithms
under one consistent interface.

> 中文简介：`emfingerprint` 是一个用于电磁指纹（RSSI / CSI 幅度）定位数据的处理、可视化与算法评测的轻量级 Python 工具库，内置合成数据生成器，便于复现实验。

![Radio map of one synthetic access point](docs/radio_map.png)

## Why

Fingerprint-based indoor localization papers and projects tend to re-implement
the same plumbing: reading survey data, filling in undetected access points,
running kNN / WKNN / probabilistic baselines, and computing error statistics.
`emfingerprint` provides these building blocks, plus a reproducible synthetic
data generator so that methods can be tested and demonstrated without any
measurement campaign.

## Installation

```bash
pip install .            # core: requires only numpy
pip install ".[plot]"    # adds matplotlib for plotting
pip install -e ".[dev]"  # development: pytest + matplotlib
```

Python 3.10 or newer is required.

## Quick start

```python
from emfingerprint import (
    generate_dataset, default_models, compare_models, format_results_table,
)

data = generate_dataset(seed=0)             # synthetic train / test fingerprints
results = compare_models(default_models(k=5), data.train, data.test)
print(format_results_table(results))
```

Using your own data and a single algorithm:

```python
from emfingerprint import (
    FingerprintDatabase, Pipeline, SimpleImputer, WKNNLocator,
    evaluate_split,
)

db = FingerprintDatabase.from_csv("db.csv")
train, test = db.train_test_split(test_fraction=0.2, seed=1)

model = Pipeline([SimpleImputer(fill_value=-100)], WKNNLocator(k=5))
result = evaluate_split(model, train, test, name="WKNN")
print(result.summary)       # n, mean, median, rmse, p75, p90, max

model.fit(train.features, train.positions)
xy = model.predict(test.features)   # (n, 2) position estimates
```

Plots (needs matplotlib):

```python
from emfingerprint.plotting import plot_radio_map, plot_error_cdf

plot_radio_map(data.train, "ap_1", "radio_map.png", ap_positions=data.ap_positions)
plot_error_cdf(results, "error_cdf.png")
```

![Localization error CDF](docs/error_cdf.png)

## Data format

A fingerprint database is a CSV file with a header row. Columns `x` and `y`
(metres, or any consistent unit) give the position; every other column is a
feature, e.g. the RSSI of one access point or the amplitude of one CSI
subcarrier. Empty cells, `nan`, `NA` and `null` denote missing measurements.

```csv
x,y,ap_1,ap_2,ap_3
0.0,0.0,-45.2,-70.1,
2.5,0.0,-47.9,-68.3,-88.0
```

Query files use the same layout. The `x`/`y` columns are optional when you only
want position estimates, and required for computing errors. The feature
columns of the queries must match the database. Databases can also be built
from arrays with `FingerprintDatabase.from_arrays(features, positions, feature_names)`.

## API overview

| Module | Contents |
| --- | --- |
| `emfingerprint.database` | `FingerprintDatabase` (`from_csv`, `to_csv`, `from_arrays`, `subset`, `select_features`, `train_test_split`), `read_csv`, `write_csv` |
| `emfingerprint.preprocessing` | `SimpleImputer` (constant / mean / median), `StandardScaler`, `MinMaxScaler`, `VarianceSelector`, `Pipeline` |
| `emfingerprint.localization` | `KNNLocator`, `WKNNLocator`, `GaussianLocator` (all with `fit(features, positions)` / `predict(features)`) |
| `emfingerprint.evaluation` | `position_errors`, `summarize_errors`, `error_cdf`, `evaluate_split`, `leave_one_out`, `compare_models`, `compare_models_loo`, `default_models`, `format_results_table` |
| `emfingerprint.synthetic` | `SyntheticConfig`, `generate_dataset`, `RadioEnvironment` |
| `emfingerprint.plotting` | `plot_radio_map`, `plot_error_cdf`, `idw_grid` (optional matplotlib) |

Algorithms:

- **kNN** – mean position of the `k` nearest reference fingerprints (Minkowski distance, default Euclidean).
- **WKNN** – like kNN, with `1 / distance^power` neighbour weights.
- **Gaussian** – independent per-feature Gaussian likelihood for each reference position (variances estimated from repeated samples, with shrinkage to a fallback sigma when there is a single sample); the estimate is the posterior mean or the MAP position.

Locators do not accept `NaN`; fill missing values first, for example with
`SimpleImputer(fill_value=-100)` for undetected access points.

Evaluation reports the mean, median, RMSE, 75th / 90th percentile and maximum
error, and the empirical error CDF. `leave_one_out` holds out whole
reference positions by default, so repeated samples at one position do not
leak into the training set.

### Synthetic data

`generate_dataset` places access points at random in a rectangle, surveys a
regular grid of reference points (several samples each) and draws random query
points. Signal strength follows a log-distance path-loss model with spatially
correlated shadow fading and per-measurement noise; readings below a
sensitivity threshold are reported as missing. All randomness derives from
`seed`, so results are reproducible.

## Command line

```bash
emfingerprint demo [--seed 0] [--aps 8] [--output-dir DIR]
emfingerprint generate --db db.csv --queries-out queries.csv
emfingerprint evaluate --db db.csv --queries queries.csv [--algorithms knn,wknn,gaussian] [-k 5] [--cdf-plot cdf.png]
emfingerprint evaluate --db db.csv --loo
emfingerprint locate --db db.csv --queries queries.csv --algorithm wknn --output estimates.csv
```

`demo` generates a synthetic scenario and prints an error table for all
algorithms; with `--output-dir` it also saves the CSV files and (if matplotlib is
installed) the figures. `python -m emfingerprint` works as well.

Example output of `emfingerprint demo`:

```text
Algorithm    N  mean(m)  median(m)  rmse(m)  p75(m)  p90(m)  max(m)
---------  ---  -------  ---------  -------  ------  ------  ------
kNN        200    1.608      1.321    2.415   1.966   2.651  21.077
WKNN       200    1.601      1.313    2.417   1.971   2.624  21.315
Gaussian   200    1.650      1.362    2.269   2.000   2.789  15.537
```

(Synthetic data; numbers say nothing about real-world performance.)

## Development

```bash
pip install -e ".[dev]"
python -m pytest
```

## License

MIT – see [LICENSE](LICENSE).
