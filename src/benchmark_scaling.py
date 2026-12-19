"""Scaling benchmark for leak-free v2.0 feature + coupled multiplicative pipeline on DEV replicas."""
from __future__ import annotations

import csv
import os
import platform
import resource
import time

import pandas as pd

from src.config import BENCHMARK_SCALING_PATH, DEV_END, DEV_GOLD_PATH, OUTPUTS_TABLES, RANDOM_STATE
from src.features import FEATURE_COLUMNS, make_features
from src.models import build_forecast_registry


def _peak_rss_mb() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


def run_benchmark() -> None:
    OUTPUTS_TABLES.mkdir(parents=True, exist_ok=True)
    dev = pd.read_csv(DEV_GOLD_PATH, parse_dates=["Date"]).sort_values("Date").reset_index(drop=True)
    assert dev["Date"].max() <= pd.Timestamp(DEV_END)

    rows: list[dict] = []
    cpu_count = os.cpu_count() or 1
    env_label = f"{platform.system()} {platform.machine()}, {cpu_count} CPUs, warm OS cache"

    for scale in (1, 2, 4):
        if scale == 1:
            df_rep = dev.copy()
        else:
            parts = []
            for k in range(scale):
                p = dev.copy()
                if k > 0:
                    p["Date"] = p["Date"] - pd.Timedelta(days=k * (len(dev) + 10))
                parts.append(p)
            df_rep = pd.concat(parts, ignore_index=True).sort_values("Date").reset_index(drop=True)

        t0 = time.perf_counter()
        feats = make_features(df_rep, df_rep, history_cutoff_date=DEV_END)
        t_feat = time.perf_counter() - t0

        X = feats[FEATURE_COLUMNS]
        y_rev = feats["Revenue"].to_numpy(dtype=float)
        y_cogs = feats["COGS"].to_numpy(dtype=float)

        t1 = time.perf_counter()
        model = build_forecast_registry(RANDOM_STATE)["lgbm_mult_mae_coupled"]()
        model.fit(X, y_rev, y_cogs)
        t_fit = time.perf_counter() - t1

        rows.append({
            "scale_factor": f"{scale}x",
            "n_rows": len(df_rep),
            "n_features": len(FEATURE_COLUMNS),
            "feature_time_sec": round(t_feat, 4),
            "lgbm_coupled_fit_time_sec": round(t_fit, 4),
            "total_time_sec": round(t_feat + t_fit, 4),
            "peak_rss_mb": round(_peak_rss_mb(), 2),
            "environment": env_label,
        })
        print(f"[{scale}x] rows={len(df_rep):,} feat={t_feat:.3f}s fit={t_fit:.3f}s rss={_peak_rss_mb():.1f}MB")

    with BENCHMARK_SCALING_PATH.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Saved scaling benchmark -> {BENCHMARK_SCALING_PATH}")


if __name__ == "__main__":
    run_benchmark()
