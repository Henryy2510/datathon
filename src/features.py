"""Leak-free, horizon-safe, scale-free feature engineering (min lookback >= 730 days)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import FORBIDDEN_FEATURES, MIN_SAFE_LAG_DAYS

CALENDAR_FEATURES: list[str] = [
    "year",
    "month",
    "day",
    "dayofweek",
    "quarter",
    "dayofyear",
    "weekofyear",
    "is_weekend",
    "is_month_start",
    "is_month_end",
    "is_odd_year",
]

FOURIER_FEATURES: list[str] = [
    "doy_sin_1",
    "doy_cos_1",
    "doy_sin_2",
    "doy_cos_2",
    "doy_sin_3",
    "doy_cos_3",
    "dow_sin_1",
    "dow_cos_1",
]

# Deterministic recurring promotion schedule extracted strictly from DEV promotions.csv (2013-2021)
PROMO_FEATURES: list[str] = [
    "is_spring_sale",
    "is_midyear_sale",
    "is_fall_launch",
    "is_yearend_sale",
    "is_biennial_rural_special",
    "is_biennial_urban_blowout",
    "active_promo_count",
]

# Strictly causal scale-free 2-year rolling ratio lags (lookback >= 730 days)
SAFE_LAG_FEATURES: list[str] = [
    "rev_lag_2y_roll28_ratio",
    "cogs_lag_2y_roll28_ratio",
]

# Full feature frame includes `year` for level anchoring / grouping inside LevelNormalizedRegressor
FEATURE_COLUMNS: list[str] = (
    CALENDAR_FEATURES + FOURIER_FEATURES + PROMO_FEATURES + SAFE_LAG_FEATURES
)

# Scale-free shape features fed into multiplicative ML models (excludes raw `year` so trees
# generalize across structural level shifts such as Jan 2019)
SHAPE_FEATURE_COLUMNS: list[str] = [c for c in FEATURE_COLUMNS if c != "year"]

assert set(FEATURE_COLUMNS).isdisjoint(FORBIDDEN_FEATURES), "Forbidden feature leaked into FEATURE_COLUMNS"


def _md_in_range(md: pd.Series, start_md: int, end_md: int) -> pd.Series:
    if start_md <= end_md:
        return (md >= start_md) & (md <= end_md)
    # Wraps across year boundary (e.g., Nov 18 -> Jan 02)
    return (md >= start_md) | (md <= end_md)


def build_calendar_promo_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create deterministic calendar, Fourier, and recurring promotion indicators."""
    out = df.copy()
    dt = pd.to_datetime(out["Date"])
    out["Date"] = dt

    out["year"] = dt.dt.year.astype(int)
    out["month"] = dt.dt.month.astype(int)
    out["day"] = dt.dt.day.astype(int)
    out["dayofweek"] = dt.dt.dayofweek.astype(int)
    out["quarter"] = dt.dt.quarter.astype(int)
    out["dayofyear"] = dt.dt.dayofyear.astype(int)
    out["weekofyear"] = dt.dt.isocalendar().week.astype(int)
    out["is_weekend"] = (out["dayofweek"] >= 5).astype(int)
    out["is_month_start"] = dt.dt.is_month_start.astype(int)
    out["is_month_end"] = dt.dt.is_month_end.astype(int)
    out["is_odd_year"] = (out["year"] % 2 == 1).astype(int)

    # Fourier harmonics
    for k in (1, 2, 3):
        angle = 2.0 * np.pi * k * out["dayofyear"] / 365.25
        out[f"doy_sin_{k}"] = np.sin(angle)
        out[f"doy_cos_{k}"] = np.cos(angle)
    dow_angle = 2.0 * np.pi * out["dayofweek"] / 7.0
    out["dow_sin_1"] = np.sin(dow_angle)
    out["dow_cos_1"] = np.cos(dow_angle)

    # Deterministic recurring promotion schedule from DEV promotions.csv (2013-2021)
    md = out["month"] * 100 + out["day"]
    out["is_spring_sale"] = _md_in_range(md, 318, 417).astype(int)
    out["is_midyear_sale"] = _md_in_range(md, 623, 722).astype(int)
    out["is_fall_launch"] = _md_in_range(md, 830, 1001).astype(int)
    out["is_yearend_sale"] = _md_in_range(md, 1118, 102).astype(int)
    out["is_biennial_rural_special"] = (
        (out["is_odd_year"] == 1) & _md_in_range(md, 130, 301)
    ).astype(int)
    out["is_biennial_urban_blowout"] = (
        (out["is_odd_year"] == 1) & _md_in_range(md, 730, 902)
    ).astype(int)

    out["active_promo_count"] = (
        out["is_spring_sale"]
        + out["is_midyear_sale"]
        + out["is_fall_launch"]
        + out["is_yearend_sale"]
        + out["is_biennial_rural_special"]
        + out["is_biennial_urban_blowout"]
    ).astype(int)
    return out


def _shift_date_years_safe(dt: pd.Series, years_back: int) -> pd.Series:
    """Shift dates backward by `years_back` calendar years, mapping Feb 29 -> Feb 28."""
    def _one(d: pd.Timestamp) -> pd.Timestamp:
        target_year = d.year - years_back
        if d.month == 2 and d.day == 29:
            return pd.Timestamp(year=target_year, month=2, day=28)
        return pd.Timestamp(year=target_year, month=d.month, day=d.day)

    return dt.map(_one)


def add_horizon_safe_lags(
    df: pd.DataFrame,
    history_df: pd.DataFrame,
    history_cutoff_date: str | pd.Timestamp,
) -> pd.DataFrame:
    """Attach strictly causal scale-free 2-year rolling ratio lags (lookback >= 730d).

    Missing lags are intentionally left as NaN so train-only SimpleImputer inside each
    model pipeline handles imputation without leakage.
    """
    cutoff = pd.Timestamp(history_cutoff_date)
    hist = history_df[["Date", "Revenue", "COGS"]].copy()
    hist["Date"] = pd.to_datetime(hist["Date"])
    hist = hist.sort_values("Date").reset_index(drop=True)

    assert len(hist) > 0, "history_df must be non-empty"
    assert hist["Date"].max() <= cutoff, (
        f"LEAKAGE DETECTED: history_df max_date={hist['Date'].max().date()} "
        f"exceeds history_cutoff_date={cutoff.date()}"
    )
    assert 2 * 365 >= MIN_SAFE_LAG_DAYS

    out = df.copy()
    out["Date"] = pd.to_datetime(out["Date"])

    r = hist.set_index("Date")["Revenue"]
    c = hist.set_index("Date")["COGS"]

    # Strictly causal trailing 365-day mean normalization -> scale-free ratio -> 28-day mean
    r_365 = r.rolling(window=365, min_periods=90).mean()
    c_365 = c.rolling(window=365, min_periods=90).mean()
    r_ratio_roll28 = (r / r_365).rolling(window=28, min_periods=7).mean()
    c_ratio_roll28 = (c / c_365).rolling(window=28, min_periods=7).mean()

    d_2y = _shift_date_years_safe(out["Date"], 2)
    out["rev_lag_2y_roll28_ratio"] = d_2y.map(r_ratio_roll28).astype(float)
    out["cogs_lag_2y_roll28_ratio"] = d_2y.map(c_ratio_roll28).astype(float)
    return out


def make_features(
    df: pd.DataFrame,
    history_df: pd.DataFrame,
    history_cutoff_date: str | pd.Timestamp,
) -> pd.DataFrame:
    """Build full leak-free feature matrix with strict cutoff validation."""
    out = build_calendar_promo_features(df)
    out = add_horizon_safe_lags(out, history_df, history_cutoff_date=history_cutoff_date)
    return out
