"""Central configuration and data-contract constants."""
from __future__ import annotations

from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = REPO_ROOT / "datathon-competition" / "datathon-2026-round-1"
WORK_DIR = REPO_ROOT / "work"
OUTPUTS_TABLES = REPO_ROOT / "outputs" / "tables"
FIGURES_DIR = DATA_DIR

# Chronological split boundaries (strict physical separation)
DEV_START = "2012-07-04"
DEV_END = "2021-12-31"
TEST_START = "2022-01-01"
TEST_END = "2022-12-31"
FORECAST_START = "2023-01-01"
FORECAST_END = "2024-07-01"
FORECAST_HORIZON_DAYS = 548

# Isolated split artifacts inside gitignored work/
DEV_GOLD_PATH = WORK_DIR / "gold_dev.csv"
LOCKED_TEST_GOLD_PATH = WORK_DIR / "gold_test_locked.csv"

# Governance & report artifacts
DATA_MANIFEST_PATH = OUTPUTS_TABLES / "data_manifest.json"
FROZEN_PROTOCOL_PATH = OUTPUTS_TABLES / "frozen_protocol.json"
TEST_RESULTS_PATH = OUTPUTS_TABLES / "test_results.json"
CV_COMPARISON_PATH = OUTPUTS_TABLES / "cv_model_comparison.csv"
CV_FOLD_DETAILS_PATH = OUTPUTS_TABLES / "cv_fold_details.csv"
PART2_METRICS_PATH = OUTPUTS_TABLES / "part2_metrics.json"
BENCHMARK_SCALING_PATH = OUTPUTS_TABLES / "benchmark_scaling.csv"

RANDOM_STATE = 42

# Expanding-window annual walk-forward CV folds strictly inside DEV
CV_FOLDS: list[dict[str, str | int]] = [
    {"fold": 1, "train_end": "2017-12-31", "val_start": "2018-01-01", "val_end": "2018-12-31"},
    {"fold": 2, "train_end": "2018-12-31", "val_start": "2019-01-01", "val_end": "2019-12-31"},
    {"fold": 3, "train_end": "2019-12-31", "val_start": "2020-01-01", "val_end": "2020-12-31"},
    {"fold": 4, "train_end": "2020-12-31", "val_start": "2021-01-01", "val_end": "2021-12-31"},
]

# Post-shift folds reflect the permanent ~40% revenue regime drop starting Jan 2019
POST_SHIFT_FOLDS: list[int] = [3, 4]

# Canonical 14 input CSV datasets
CANONICAL_CSV_FILES: list[str] = [
    "customers.csv",
    "geography.csv",
    "inventory.csv",
    "order_items.csv",
    "orders.csv",
    "payments.csv",
    "products.csv",
    "promotions.csv",
    "returns.csv",
    "reviews.csv",
    "sales.csv",
    "sample_submission.csv",
    "shipments.csv",
    "web_traffic.csv",
]

# Forbidden columns (short lags < 548d horizon and raw target columns)
FORBIDDEN_FEATURES: frozenset[str] = frozenset({
    "Revenue",
    "COGS",
    "rev_lag_1d",
    "rev_lag_7d",
    "rev_lag_14d",
    "rev_lag_28d",
    "rev_roll_7d",
    "rev_roll_30d",
    "rev_roll_90d",
    "cogs_lag_1d",
    "cogs_lag_7d",
    "cogs_lag_14d",
    "cogs_lag_28d",
    "cogs_roll_7d",
    "cogs_roll_30d",
    "cogs_roll_90d",
})

# Minimum lookback in days required for any target lag/rolling feature
MIN_SAFE_LAG_DAYS = 730
