"""Create physically separated DEV and Locked TEST splits plus SHA-256 manifest."""
from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from src.config import (
    CANONICAL_CSV_FILES,
    DATA_DIR,
    DATA_MANIFEST_PATH,
    DEV_END,
    DEV_GOLD_PATH,
    DEV_START,
    LOCKED_TEST_GOLD_PATH,
    OUTPUTS_TABLES,
    TEST_END,
    TEST_START,
    WORK_DIR,
)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def build_manifest() -> dict:
    files_info: list[dict] = []
    for fname in CANONICAL_CSV_FILES:
        fpath = DATA_DIR / fname
        if not fpath.exists():
            raise FileNotFoundError(f"Missing canonical CSV: {fpath}")
        with fpath.open("r", encoding="utf-8", errors="replace") as f:
            row_count = sum(1 for _ in f) - 1
        files_info.append({
            "file": fname,
            "size_bytes": fpath.stat().st_size,
            "row_count": row_count,
            "sha256": sha256_file(fpath),
        })
    return {
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "data_dir": str(DATA_DIR.relative_to(DATA_DIR.parent.parent)),
        "total_files": len(files_info),
        "files": files_info,
    }


def prepare_splits() -> None:
    WORK_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUTS_TABLES.mkdir(parents=True, exist_ok=True)

    sales = pd.read_csv(DATA_DIR / "sales.csv", parse_dates=["Date"])
    sales = sales.sort_values("Date").reset_index(drop=True)

    # Strict DQ assertions
    assert sales.isna().sum().sum() == 0, "sales.csv contains unexpected nulls"
    assert sales["Date"].is_unique, "sales.csv contains duplicate dates"
    day_diffs = sales["Date"].diff().dt.days.dropna()
    assert (day_diffs == 1).all(), "sales.csv has non-contiguous date gaps"
    assert sales["Date"].min() == pd.Timestamp(DEV_START), f"Unexpected start date: {sales['Date'].min()}"
    assert sales["Date"].max() == pd.Timestamp(TEST_END), f"Unexpected end date: {sales['Date'].max()}"

    dev_df = sales[sales["Date"] <= pd.Timestamp(DEV_END)].copy()
    test_df = sales[
        (sales["Date"] >= pd.Timestamp(TEST_START)) & (sales["Date"] <= pd.Timestamp(TEST_END))
    ].copy()

    assert len(dev_df) + len(test_df) == len(sales), "DEV + TEST row count mismatch"
    assert dev_df["Date"].max() == pd.Timestamp(DEV_END)
    assert test_df["Date"].min() == pd.Timestamp(TEST_START)
    assert test_df["Date"].max() == pd.Timestamp(TEST_END)

    dev_df.to_csv(DEV_GOLD_PATH, index=False, encoding="utf-8", lineterminator="\n")
    test_df.to_csv(LOCKED_TEST_GOLD_PATH, index=False, encoding="utf-8", lineterminator="\n")

    manifest = build_manifest()
    manifest["splits"] = {
        "dev": {
            "path": "work/gold_dev.csv",
            "rows": int(len(dev_df)),
            "start": str(dev_df["Date"].min().date()),
            "end": str(dev_df["Date"].max().date()),
            "sha256": sha256_file(DEV_GOLD_PATH),
        },
        "locked_test": {
            "path": "work/gold_test_locked.csv",
            "rows": int(len(test_df)),
            "start": str(test_df["Date"].min().date()),
            "end": str(test_df["Date"].max().date()),
            "sha256": sha256_file(LOCKED_TEST_GOLD_PATH),
        },
    }
    DATA_MANIFEST_PATH.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    print(f"Prepared DEV: {len(dev_df)} rows ({DEV_START} -> {DEV_END}) -> {DEV_GOLD_PATH}")
    print(f"Prepared LOCKED TEST: {len(test_df)} rows ({TEST_START} -> {TEST_END}) -> {LOCKED_TEST_GOLD_PATH}")
    print(f"Saved manifest ({len(manifest['files'])} CSVs) -> {DATA_MANIFEST_PATH}")


if __name__ == "__main__":
    prepare_splits()
