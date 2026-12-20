#!/usr/bin/env bash
set -euo pipefail

# Cross-platform reproducible pipeline runner (Linux/macOS).
# Default: runs DEV-only stages and verification suite (does NOT touch Locked TEST).
# Pass --with-test to also execute the single-pass locked holdout evaluation.

WITH_TEST=0
if [[ "${1:-}" == "--with-test" ]]; then
  WITH_TEST=1
fi

export MPLCONFIGDIR="${MPLCONFIGDIR:-/tmp/matplotlib}"
PYTHON_BIN=".venv/bin/python"
if [[ ! -x "${PYTHON_BIN}" ]]; then
  PYTHON_BIN="python3"
fi

echo "[1/5] Preparing chronological DEV / Locked TEST splits & SHA-256 manifest..."
"${PYTHON_BIN}" -m src.prepare_splits

echo "[2/5] Running DEV-only 5-part EDA..."
"${PYTHON_BIN}" -m src.eda_dev

echo "[3/5] Running clean Part 2 analytics (non-cancelled, empirical OLS)..."
"${PYTHON_BIN}" -m src.part2_analytics

echo "[4/5] Running anti-leakage & consistency unit tests..."
"${PYTHON_BIN}" -m unittest discover -s tests -v

echo "[5/5] Running DEV walk-forward CV, SHAP & pre-registration protocol generation..."
"${PYTHON_BIN}" -m src.dev_pipeline

if [[ "${WITH_TEST}" -eq 1 ]]; then
  echo "[OPTIONAL] Running single-pass locked holdout evaluation..."
  "${PYTHON_BIN}" -m src.eval_test_once --evaluate-test
else
  echo "Done (DEV-only). To run single-pass locked holdout evaluation, pass --with-test."
fi
