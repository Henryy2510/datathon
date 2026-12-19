"""Model registry, level-normalized multiplicative ML wrapper, baselines, and softmax ensemble."""
from __future__ import annotations

from typing import Callable

import catboost as cb
import lightgbm as lgb
import numpy as np
import pandas as pd
import xgboost as xgb
from scipy.optimize import minimize
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.features import SHAPE_FEATURE_COLUMNS


def compute_recency_weights(
    dates: pd.Series,
    train_end_date: str | pd.Timestamp,
    half_life_years: float | None,
) -> np.ndarray:
    """Exponential decay weights anchored strictly at fold train_end_date."""
    n = len(dates)
    if half_life_years is None:
        return np.ones(n, dtype=float)
    end_ts = pd.Timestamp(train_end_date)
    age_years = np.clip((end_ts - pd.to_datetime(dates)).dt.days.to_numpy(dtype=float) / 365.25, 0.0, None)
    w = np.power(0.5, age_years / float(half_life_years))
    return w / np.mean(w)


class LeakFreeSeasonalTrendRegressor(BaseEstimator, RegressorMixin):
    """Scale-free (month, day) seasonal profile times YoY trend fit strictly on training fold."""

    def __init__(self, use_damped_growth: bool = True, damping: float = 0.0, base_years: int = 1):
        self.use_damped_growth = use_damped_growth
        self.damping = damping
        self.base_years = base_years

    def fit(self, X: pd.DataFrame, y: pd.Series | np.ndarray, sample_weight: np.ndarray | None = None):
        df = pd.DataFrame({
            "year": np.asarray(X["year"], dtype=int),
            "month": np.asarray(X["month"], dtype=int),
            "day": np.asarray(X["day"], dtype=int),
            "y": np.asarray(y, dtype=float),
        })
        annual_mean = df.groupby("year")["y"].mean()
        counts = df.groupby("year")["y"].count()
        complete_years = annual_mean[counts >= 300]
        if len(complete_years) == 0:
            complete_years = annual_mean

        self.last_year_ = int(complete_years.index.max())
        tail_years = complete_years.sort_index().iloc[-self.base_years :]
        self.base_level_ = float(tail_years.mean())

        if len(complete_years) >= 2 and not self.use_damped_growth:
            yoy = complete_years.sort_index().pct_change().dropna()
            valid = (1.0 + yoy) > 0
            self.growth_ = float(np.prod(1.0 + yoy[valid]) ** (1.0 / valid.sum())) if valid.any() else 1.0
        elif len(complete_years) >= 2 and self.damping > 0:
            yoy = complete_years.sort_index().pct_change().dropna()
            valid = (1.0 + yoy) > 0
            raw_g = float(np.prod(1.0 + yoy[valid]) ** (1.0 / valid.sum())) if valid.any() else 1.0
            self.growth_ = 1.0 + self.damping * (raw_g - 1.0)
        else:
            self.growth_ = 1.0

        yr_means = df["year"].map(annual_mean)
        df["norm"] = np.where(yr_means > 0, df["y"] / yr_means, 1.0)
        self.seasonal_md_ = df.groupby(["month", "day"])["norm"].mean().to_dict()
        self.seasonal_m_ = df.groupby("month")["norm"].mean().to_dict()
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        years = np.asarray(X["year"], dtype=int)
        months = np.asarray(X["month"], dtype=int)
        days = np.asarray(X["day"], dtype=int)
        preds = np.empty(len(years), dtype=float)
        for i in range(len(years)):
            s = self.seasonal_md_.get((int(months[i]), int(days[i])))
            if s is None or not np.isfinite(s):
                s = self.seasonal_m_.get(int(months[i]), 1.0)
            ahead = years[i] - self.last_year_
            preds[i] = self.base_level_ * (self.growth_ ** ahead) * s
        return np.clip(preds, 0.0, None)


class LevelNormalizedRegressor(BaseEstimator, RegressorMixin):
    """Multiplicative wrapper: fits scale-free daily ratios (y / train_year_mean) on shape features.

    Decouples seasonal/calendar/promotion shape learning from permanent level shifts
    (such as the Jan 2019 -41.8% regime break), anchoring forecasts to the most recent
    complete training year mean strictly inside each fold.
    """

    def __init__(self, pipeline_factory: Callable[[], Pipeline], shape_columns: list[str]):
        self.pipeline_factory = pipeline_factory
        self.shape_columns = list(shape_columns)

    def fit(self, X: pd.DataFrame, y: pd.Series | np.ndarray, sample_weight: np.ndarray | None = None):
        years = pd.Series(np.asarray(X["year"], dtype=int))
        y_arr = np.asarray(y, dtype=float)
        tmp = pd.DataFrame({"year": years, "y": y_arr})
        yr_means = tmp.groupby("year")["y"].mean()
        yr_counts = tmp.groupby("year")["y"].count()
        complete_years = yr_means[yr_counts >= 300]
        if len(complete_years) == 0:
            complete_years = yr_means

        self.last_complete_year_ = int(complete_years.index.max())
        self.anchor_level_ = float(complete_years.loc[self.last_complete_year_])

        denom = years.map(yr_means).to_numpy(dtype=float)
        y_ratio = np.where(denom > 0, y_arr / denom, 1.0)

        X_num = X[self.shape_columns].to_numpy(dtype=float)
        self.pipe_ = self.pipeline_factory()
        if sample_weight is not None:
            self.pipe_.fit(X_num, y_ratio, model__sample_weight=sample_weight)
        else:
            self.pipe_.fit(X_num, y_ratio)
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        X_num = X[self.shape_columns].to_numpy(dtype=float)
        ratio_pred = self.pipe_.predict(X_num)
        return np.clip(ratio_pred * self.anchor_level_, 0.0, None)

    @property
    def named_steps(self):
        return self.pipe_.named_steps

    def transform_shape(self, X: pd.DataFrame) -> pd.DataFrame:
        X_num = X[self.shape_columns].to_numpy(dtype=float)
        X_imp = self.pipe_.named_steps["imputer"].transform(X_num)
        return pd.DataFrame(X_imp, columns=self.shape_columns)


def build_model_registry(random_state: int = 42) -> dict[str, Callable[[], BaseEstimator]]:
    """Return baseline and scale-free LevelNormalizedRegressor factories."""
    return {
        "seasonal_trend_baseline": lambda: LeakFreeSeasonalTrendRegressor(
            use_damped_growth=False, base_years=1
        ),
        "seasonal_flat_last_year": lambda: LeakFreeSeasonalTrendRegressor(
            use_damped_growth=True, damping=0.0, base_years=1
        ),
        "ridge_mult": lambda: LevelNormalizedRegressor(
            pipeline_factory=lambda: Pipeline([
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                ("model", Ridge(alpha=10.0)),
            ]),
            shape_columns=SHAPE_FEATURE_COLUMNS,
        ),
        "rf_mult": lambda: LevelNormalizedRegressor(
            pipeline_factory=lambda: Pipeline([
                ("imputer", SimpleImputer(strategy="median")),
                ("model", RandomForestRegressor(
                    n_estimators=400,
                    max_depth=10,
                    min_samples_leaf=5,
                    max_features="sqrt",
                    random_state=random_state,
                    n_jobs=-1,
                )),
            ]),
            shape_columns=SHAPE_FEATURE_COLUMNS,
        ),
        "lgbm_mult_mae": lambda: LevelNormalizedRegressor(
            pipeline_factory=lambda: Pipeline([
                ("imputer", SimpleImputer(strategy="median")),
                ("model", lgb.LGBMRegressor(
                    objective="regression_l1",
                    n_estimators=400,
                    learning_rate=0.02,
                    max_depth=5,
                    num_leaves=23,
                    min_child_samples=25,
                    subsample=0.8,
                    colsample_bytree=0.8,
                    reg_alpha=0.2,
                    reg_lambda=3.0,
                    random_state=random_state,
                    n_jobs=-1,
                    verbose=-1,
                )),
            ]),
            shape_columns=SHAPE_FEATURE_COLUMNS,
        ),
        "xgb_mult_mae": lambda: LevelNormalizedRegressor(
            pipeline_factory=lambda: Pipeline([
                ("imputer", SimpleImputer(strategy="median")),
                ("model", xgb.XGBRegressor(
                    objective="reg:absoluteerror",
                    n_estimators=400,
                    learning_rate=0.02,
                    max_depth=4,
                    min_child_weight=15,
                    subsample=0.8,
                    colsample_bytree=0.8,
                    reg_alpha=0.2,
                    reg_lambda=3.0,
                    random_state=random_state,
                    n_jobs=-1,
                )),
            ]),
            shape_columns=SHAPE_FEATURE_COLUMNS,
        ),
        "cb_mult_mae": lambda: LevelNormalizedRegressor(
            pipeline_factory=lambda: Pipeline([
                ("imputer", SimpleImputer(strategy="median")),
                ("model", cb.CatBoostRegressor(
                    loss_function="MAE",
                    iterations=600,
                    learning_rate=0.025,
                    depth=5,
                    l2_leaf_reg=6.0,
                    random_seed=random_state,
                    verbose=0,
                )),
            ]),
            shape_columns=SHAPE_FEATURE_COLUMNS,
        ),
    }


DEFAULT_MODEL_HALF_LIVES: dict[str, float | None] = {
    "seasonal_trend_baseline": None,
    "seasonal_flat_last_year": None,
    "ridge_mult": None,
    "rf_mult": None,
    "lgbm_mult_mae": None,
    "xgb_mult_mae": None,
    "cb_mult_mae": None,
}

ENSEMBLE_CANDIDATES: list[str] = [
    "seasonal_trend_baseline",
    "lgbm_mult_mae",
    "xgb_mult_mae",
    "cb_mult_mae",
    "rf_mult",
]


def _softmax(z: np.ndarray) -> np.ndarray:
    e = np.exp(z - np.max(z))
    return e / np.sum(e)


def fit_oof_convex_ensemble(
    oof_rev: dict[str, np.ndarray],
    oof_cogs: dict[str, np.ndarray],
    y_rev: np.ndarray,
    y_cogs: np.ndarray,
    candidate_names: list[str] | None = None,
) -> dict[str, float]:
    """Optimize simplex weights strictly on DEV OOF Combined MAE via softmax + Nelder-Mead."""
    names = candidate_names or list(oof_rev.keys())
    rev_mat = np.column_stack([oof_rev[n] for n in names])
    cogs_mat = np.column_stack([oof_cogs[n] for n in names])

    def objective(z: np.ndarray) -> float:
        w = _softmax(z)
        return float(
            mean_absolute_error(y_rev, rev_mat @ w) + mean_absolute_error(y_cogs, cogs_mat @ w)
        )

    res = minimize(objective, np.zeros(len(names)), method="Nelder-Mead", options={"maxiter": 2000})
    w_opt = _softmax(res.x if res.success else np.zeros(len(names)))
    return {name: round(float(wt), 6) for name, wt in zip(names, w_opt)}
