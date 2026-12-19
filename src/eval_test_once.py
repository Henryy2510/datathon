"""Single-pass Locked TEST evaluation & Kaggle 548-day forecast generator.

DO NOT EXECUTE until outputs/tables/frozen_protocol.json is committed in git
and explicit user sign-off is granted at Hard Stop Gate 3.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from src.config import (
    DATA_DIR,
    DEV_END,
    DEV_GOLD_PATH,
    FIGURES_DIR,
    FORECAST_HORIZON_DAYS,
    FROZEN_PROTOCOL_PATH,
    LOCKED_TEST_GOLD_PATH,
    OUTPUTS_TABLES,
    TEST_END,
    TEST_RESULTS_PATH,
    TEST_START,
)
from src.features import make_features
from src.models import build_model_registry, compute_recency_weights


def _canonical_sha256(payload: dict) -> str:
    stripped = {k: v for k, v in payload.items() if k != "protocol_sha256"}
    raw = json.dumps(stripped, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    mae = float(mean_absolute_error(y_true, y_pred))
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    r2 = float(r2_score(y_true, y_pred))
    denom = np.where(np.abs(y_true) > 1e-9, np.abs(y_true), np.nan)
    mape = float(np.nanmean(np.abs(y_true - y_pred) / denom) * 100.0)
    return {
        "MAE": round(mae, 2),
        "RMSE": round(rmse, 2),
        "MAPE": round(mape, 2),
        "R2": round(r2, 4),
    }


def _fit_and_predict(
    train_df: pd.DataFrame,
    pred_dates_df: pd.DataFrame,
    cutoff_date: str,
    protocol: dict,
) -> tuple[np.ndarray, np.ndarray]:
    feat_cols = protocol["feature_columns"]
    champion = protocol["champion_model"]
    hl_map = protocol["model_half_lives_years"]
    ens_candidates = protocol["ensemble_candidates"]
    ens_weights = protocol["ensemble_weights"]
    seed = int(protocol["seed"])

    tr_feat = make_features(train_df, train_df, history_cutoff_date=cutoff_date)
    te_feat = make_features(pred_dates_df[["Date"]].copy(), train_df, history_cutoff_date=cutoff_date)

    X_tr = tr_feat[feat_cols]
    X_te = te_feat[feat_cols]
    y_r = tr_feat["Revenue"].to_numpy(dtype=float)
    y_c = tr_feat["COGS"].to_numpy(dtype=float)
    registry = build_model_registry(seed)

    def _run_one(mname: str) -> tuple[np.ndarray, np.ndarray]:
        hl = hl_map[mname]
        mr = registry[mname]()
        mc = registry[mname]()
        if hl is not None:
            sw = compute_recency_weights(tr_feat["Date"], cutoff_date, hl)
            mr.fit(X_tr, y_r, sample_weight=sw)
            mc.fit(X_tr, y_c, sample_weight=sw)
        else:
            mr.fit(X_tr, y_r)
            mc.fit(X_tr, y_c)
        return np.clip(mr.predict(X_te), 0.0, None), np.clip(mc.predict(X_te), 0.0, None)

    if champion == "oof_convex_ensemble":
        pred_r = np.zeros(len(pred_dates_df), dtype=float)
        pred_c = np.zeros(len(pred_dates_df), dtype=float)
        for name in ens_candidates:
            wt = float(ens_weights.get(name, 0.0))
            if wt > 0.0:
                pr, pc = _run_one(name)
                pred_r += wt * pr
                pred_c += wt * pc
        return pred_r, pred_c

    return _run_one(champion)


def evaluate_once() -> None:
    OUTPUTS_TABLES.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    protocol = json.loads(FROZEN_PROTOCOL_PATH.read_text(encoding="utf-8"))
    expected_sha = _canonical_sha256(protocol)
    assert protocol["protocol_sha256"] == expected_sha, "frozen_protocol.json SHA-256 mismatch!"

    dev_df = pd.read_csv(DEV_GOLD_PATH, parse_dates=["Date"]).sort_values("Date").reset_index(drop=True)
    test_df = pd.read_csv(LOCKED_TEST_GOLD_PATH, parse_dates=["Date"]).sort_values("Date").reset_index(drop=True)
    assert dev_df["Date"].max() == pd.Timestamp(DEV_END)
    assert test_df["Date"].min() == pd.Timestamp(TEST_START)
    assert test_df["Date"].max() == pd.Timestamp(TEST_END)

    pred_r, pred_c = _fit_and_predict(dev_df, test_df, cutoff_date=DEV_END, protocol=protocol)
    y_r_true = test_df["Revenue"].to_numpy(dtype=float)
    y_c_true = test_df["COGS"].to_numpy(dtype=float)

    rev_m = _metrics(y_r_true, pred_r)
    cogs_m = _metrics(y_c_true, pred_c)

    results = {
        "evaluated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "protocol_sha256": protocol["protocol_sha256"],
        "champion_model": protocol["champion_model"],
        "split": {"train_end": DEV_END, "test_start": TEST_START, "test_end": TEST_END, "test_rows": len(test_df)},
        "revenue": rev_m,
        "cogs": cogs_m,
        "combined_MAE": round(rev_m["MAE"] + cogs_m["MAE"], 2),
    }
    TEST_RESULTS_PATH.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")

    fig, axes = plt.subplots(2, 1, figsize=(13, 6.5), sharex=True)
    axes[0].plot(test_df["Date"], y_r_true, lw=1.1, label="Actual Revenue")
    axes[0].plot(test_df["Date"], pred_r, lw=1.0, linestyle="--", label=f"Predicted ({protocol['champion_model']})")
    axes[0].set_title(f"Single-Pass Holdout 2022 — Revenue (MAE={rev_m['MAE']:,.0f}, R²={rev_m['R2']:.4f})")
    axes[0].set_ylabel("Revenue (VND)")
    axes[0].legend()

    axes[1].plot(test_df["Date"], y_c_true, lw=1.1, label="Actual COGS")
    axes[1].plot(test_df["Date"], pred_c, lw=1.0, linestyle="--", label=f"Predicted ({protocol['champion_model']})")
    axes[1].set_title(f"Single-Pass Holdout 2022 — COGS (MAE={cogs_m['MAE']:,.0f}, R²={cogs_m['R2']:.4f})")
    axes[1].set_ylabel("COGS (VND)")
    axes[1].legend()
    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "holdout_validation.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # Refit exact frozen pipeline on full 2012-2022 sales.csv for Kaggle submission (Date calendar ONLY)
    full_sales = pd.read_csv(DATA_DIR / "sales.csv", parse_dates=["Date"]).sort_values("Date").reset_index(drop=True)
    sample_dates = pd.read_csv(DATA_DIR / "sample_submission.csv", usecols=["Date"], parse_dates=["Date"])
    assert len(sample_dates) == FORECAST_HORIZON_DAYS
    sub_r, sub_c = _fit_and_predict(full_sales, sample_dates, cutoff_date=TEST_END, protocol=protocol)

    sub = pd.DataFrame({
        "Date": sample_dates["Date"].dt.strftime("%Y-%m-%d"),
        "Revenue": np.round(sub_r, 2),
        "COGS": np.round(sub_c, 2),
    })
    assert len(sub) == FORECAST_HORIZON_DAYS
    assert sub.isna().sum().sum() == 0
    assert (sub["Revenue"] > 0).all() and (sub["COGS"] > 0).all()

    out_sub = DATA_DIR / "submission.csv"
    sub.to_csv(out_sub, index=False, encoding="utf-8", lineterminator="\n")
    print(f"Saved single-pass holdout results -> {TEST_RESULTS_PATH}")
    print(json.dumps(results, indent=2))
    print(f"Saved Kaggle submission ({len(sub)} rows) -> {out_sub}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Single-pass locked holdout evaluation.")
    parser.add_argument(
        "--evaluate-test",
        action="store_true",
        required=True,
        help="Required explicit flag to unlock single-pass 2022 evaluation.",
    )
    args = parser.parse_args()
    if args.evaluate_test:
        evaluate_once()


if __name__ == "__main__":
    main()
