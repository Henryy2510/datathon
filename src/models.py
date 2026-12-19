"""Model registry, level-normalized multiplicative ML, coupled COGS ratio model, and ensemble."""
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
    """Multiplicative wrapper: fits scale-free daily ratios (y / train_year_mean) on shape DataFrames."""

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

        X_df = X[self.shape_columns].astype(float)
        self.pipe_ = self.pipeline_factory()
        if sample_weight is not None:
            self.pipe_.fit(X_df, y_ratio, model__sample_weight=sample_weight)
        else:
            self.pipe_.fit(X_df, y_ratio)
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        X_df = X[self.shape_columns].astype(float)
        ratio_pred = self.pipe_.predict(X_df)
        return np.clip(ratio_pred * self.anchor_level_, 0.0, None)

    @property
    def named_steps(self):
        return self.pipe_.named_steps

    def transform_shape(self, X: pd.DataFrame) -> pd.DataFrame:
        X_df = X[self.shape_columns].astype(float)
        return self.pipe_.named_steps["imputer"].transform(X_df)


class DualIndependentForecastModel:
    """Fits Revenue and COGS independently using two instances of a single-target factory."""

    def __init__(self, single_factory: Callable[[], BaseEstimator]):
        self.single_factory = single_factory

    def fit(self, X: pd.DataFrame, y_rev: np.ndarray, y_cogs: np.ndarray, sample_weight: np.ndarray | None = None):
        self.rev_model_ = self.single_factory()
        self.cogs_model_ = self.single_factory()
        if sample_weight is not None:
            self.rev_model_.fit(X, y_rev, sample_weight=sample_weight)
            self.cogs_model_.fit(X, y_cogs, sample_weight=sample_weight)
        else:
            self.rev_model_.fit(X, y_rev)
            self.cogs_model_.fit(X, y_cogs)
        return self

    def predict(self, X: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        pr = np.clip(self.rev_model_.predict(X), 0.0, None)
        pc = np.clip(self.cogs_model_.predict(X), 0.0, None)
        return pr, pc


class CoupledForecastModel:
    """Financially coupled dual-target forecaster: COGS_hat = Revenue_hat * clip(COGS/Revenue_hat, 0.2, 2.0)."""

    def __init__(
        self,
        pipe_factory: Callable[[], Pipeline],
        shape_columns: list[str],
        ratio_bounds: tuple[float, float] = (0.2, 2.0),
    ):
        self.pipe_factory = pipe_factory
        self.shape_columns = list(shape_columns)
        self.ratio_bounds = ratio_bounds

    def fit(self, X: pd.DataFrame, y_rev: np.ndarray, y_cogs: np.ndarray, sample_weight: np.ndarray | None = None):
        y_r = np.asarray(y_rev, dtype=float)
        y_c = np.asarray(y_cogs, dtype=float)
        c_over_r = y_c / np.clip(y_r, 1e-6, None)

        self.rev_model_ = LevelNormalizedRegressor(self.pipe_factory, self.shape_columns)
        self.cogs_ratio_model_ = self.pipe_factory()
        X_df = X[self.shape_columns].astype(float)

        if sample_weight is not None:
            self.rev_model_.fit(X, y_r, sample_weight=sample_weight)
            self.cogs_ratio_model_.fit(X_df, c_over_r, model__sample_weight=sample_weight)
        else:
            self.rev_model_.fit(X, y_r)
            self.cogs_ratio_model_.fit(X_df, c_over_r)
        return self

    def predict(self, X: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        lo, hi = self.ratio_bounds
        pred_rev = np.clip(self.rev_model_.predict(X), 0.0, None)
        ratio_pred = np.clip(self.cogs_ratio_model_.predict(X[self.shape_columns].astype(float)), lo, hi)
        pred_cogs = np.clip(pred_rev * ratio_pred, 0.0, None)
        return pred_rev, pred_cogs


def _make_imputer() -> SimpleImputer:
    return SimpleImputer(strategy="median").set_output(transform="pandas")


def _ridge_pipe() -> Pipeline:
    return Pipeline([
        ("imputer", _make_imputer()),
        ("scaler", StandardScaler().set_output(transform="pandas")),
        ("model", Ridge(alpha=10.0)),
    ])


def _rf_pipe(random_state: int) -> Pipeline:
    return Pipeline([
        ("imputer", _make_imputer()),
        ("model", RandomForestRegressor(
            n_estimators=400,
            max_depth=10,
            min_samples_leaf=5,
            max_features="sqrt",
            random_state=random_state,
            n_jobs=-1,
        )),
    ])


def _lgbm_pipe(random_state: int) -> Pipeline:
    return Pipeline([
        ("imputer", _make_imputer()),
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
    ])


def _xgb_pipe(random_state: int) -> Pipeline:
    return Pipeline([
        ("imputer", _make_imputer()),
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
    ])


def _cb_pipe(random_state: int) -> Pipeline:
    return Pipeline([
        ("imputer", _make_imputer()),
        ("model", cb.CatBoostRegressor(
            loss_function="MAE",
            iterations=600,
            learning_rate=0.025,
            depth=5,
            l2_leaf_reg=6.0,
            random_seed=random_state,
            verbose=0,
        )),
    ])


def build_model_registry(random_state: int = 42) -> dict[str, Callable[[], BaseEstimator]]:
    """Single-target factories kept for backward compatibility and unit tests."""
    return {
        "seasonal_trend_baseline": lambda: LeakFreeSeasonalTrendRegressor(use_damped_growth=False, base_years=1),
        "seasonal_flat_last_year": lambda: LeakFreeSeasonalTrendRegressor(use_damped_growth=True, damping=0.0, base_years=1),
        "ridge_mult": lambda: LevelNormalizedRegressor(_ridge_pipe, SHAPE_FEATURE_COLUMNS),
        "rf_mult": lambda: LevelNormalizedRegressor(lambda: _rf_pipe(random_state), SHAPE_FEATURE_COLUMNS),
        "lgbm_mult_mae": lambda: LevelNormalizedRegressor(lambda: _lgbm_pipe(random_state), SHAPE_FEATURE_COLUMNS),
        "xgb_mult_mae": lambda: LevelNormalizedRegressor(lambda: _xgb_pipe(random_state), SHAPE_FEATURE_COLUMNS),
        "cb_mult_mae": lambda: LevelNormalizedRegressor(lambda: _cb_pipe(random_state), SHAPE_FEATURE_COLUMNS),
    }


def build_forecast_registry(random_state: int = 42) -> dict[str, Callable[[], DualIndependentForecastModel | CoupledForecastModel]]:
    """Dual-target forecast model factories (baselines, uncoupled ablation, coupled ML)."""
    return {
        "seasonal_trend_baseline": lambda: DualIndependentForecastModel(
            lambda: LeakFreeSeasonalTrendRegressor(use_damped_growth=False, base_years=1)
        ),
        "seasonal_flat_last_year": lambda: DualIndependentForecastModel(
            lambda: LeakFreeSeasonalTrendRegressor(use_damped_growth=True, damping=0.0, base_years=1)
        ),
        "lgbm_mult_mae_uncoupled": lambda: DualIndependentForecastModel(
            lambda: LevelNormalizedRegressor(lambda: _lgbm_pipe(random_state), SHAPE_FEATURE_COLUMNS)
        ),
        "ridge_mult_coupled": lambda: CoupledForecastModel(_ridge_pipe, SHAPE_FEATURE_COLUMNS),
        "rf_mult_coupled": lambda: CoupledForecastModel(lambda: _rf_pipe(random_state), SHAPE_FEATURE_COLUMNS),
        "lgbm_mult_mae_coupled": lambda: CoupledForecastModel(lambda: _lgbm_pipe(random_state), SHAPE_FEATURE_COLUMNS),
        "xgb_mult_mae_coupled": lambda: CoupledForecastModel(lambda: _xgb_pipe(random_state), SHAPE_FEATURE_COLUMNS),
        "cb_mult_mae_coupled": lambda: CoupledForecastModel(lambda: _cb_pipe(random_state), SHAPE_FEATURE_COLUMNS),
    }


DEFAULT_MODEL_HALF_LIVES: dict[str, float | None] = {
    "seasonal_trend_baseline": None,
    "seasonal_flat_last_year": None,
    "lgbm_mult_mae_uncoupled": None,
    "ridge_mult_coupled": None,
    "rf_mult_coupled": None,
    "lgbm_mult_mae_coupled": None,
    "xgb_mult_mae_coupled": None,
    "cb_mult_mae_coupled": None,
}

ENSEMBLE_CANDIDATES: list[str] = [
    "seasonal_trend_baseline",
    "lgbm_mult_mae_coupled",
    "xgb_mult_mae_coupled",
    "cb_mult_mae_coupled",
    "rf_mult_coupled",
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
