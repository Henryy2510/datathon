"""Strictly DEV-only Walk-Forward CV, SHAP/FI Explainability, and Pre-Registration Freeze.

GUARANTEE: This script reads ONLY work/gold_dev.csv (Date <= 2021-12-31).
It contains zero references to the locked 2022 partition or future forecast targets.
"""
from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from src.config import (
    CV_COMPARISON_PATH,
    CV_FOLD_DETAILS_PATH,
    CV_FOLDS,
    DEV_END,
    DEV_GOLD_PATH,
    FIGURES_DIR,
    FORECAST_END,
    FORECAST_START,
    FORBIDDEN_FEATURES,
    FROZEN_PROTOCOL_PATH,
    OUTPUTS_TABLES,
    POST_SHIFT_FOLDS,
    RANDOM_STATE,
    TEST_END,
    TEST_START,
)
from src.features import FEATURE_COLUMNS, SHAPE_FEATURE_COLUMNS, make_features
from src.models import (
    DEFAULT_MODEL_HALF_LIVES,
    ENSEMBLE_CANDIDATES,
    build_model_registry,
    compute_recency_weights,
    fit_oof_convex_ensemble,
)


def _metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    mae = float(mean_absolute_error(y_true, y_pred))
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    r2 = float(r2_score(y_true, y_pred))
    denom = np.where(np.abs(y_true) > 1e-9, np.abs(y_true), np.nan)
    mape = float(np.nanmean(np.abs(y_true - y_pred) / denom) * 100.0)
    return {"MAE": mae, "RMSE": rmse, "MAPE": mape, "R2": r2}


def _canonical_sha256(payload: dict) -> str:
    stripped = {k: v for k, v in payload.items() if k != "protocol_sha256"}
    raw = json.dumps(stripped, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def run_dev_cv() -> tuple[pd.DataFrame, pd.DataFrame, dict[str, float], str, dict]:
    """Run expanding-window annual walk-forward CV strictly on DEV (<= 2021-12-31)."""
    dev_cutoff = pd.Timestamp(DEV_END)
    dev_df = pd.read_csv(DEV_GOLD_PATH, parse_dates=["Date"]).sort_values("Date").reset_index(drop=True)
    assert dev_df["Date"].max() <= dev_cutoff, "LEAKAGE: DEV file exceeds DEV_END"

    registry = build_model_registry(RANDOM_STATE)
    model_names = list(registry.keys())

    fold_rows: list[dict] = []
    oof_rev: dict[str, list[np.ndarray]] = {m: [] for m in model_names}
    oof_cogs: dict[str, list[np.ndarray]] = {m: [] for m in model_names}
    oof_y_rev_list: list[np.ndarray] = []
    oof_y_cogs_list: list[np.ndarray] = []
    oof_fold_ids: list[np.ndarray] = []

    for fold_cfg in CV_FOLDS:
        fold_id = int(fold_cfg["fold"])
        tr_end = pd.Timestamp(str(fold_cfg["train_end"]))
        va_start = pd.Timestamp(str(fold_cfg["val_start"]))
        va_end = pd.Timestamp(str(fold_cfg["val_end"]))
        assert va_end <= dev_cutoff, "Fold validation window must stay inside DEV"

        tr_raw = dev_df[dev_df["Date"] <= tr_end].copy()
        va_raw = dev_df[(dev_df["Date"] >= va_start) & (dev_df["Date"] <= va_end)].copy()

        # Build features using STRICTLY tr_raw as history (zero leakage from val window!)
        tr_feat = make_features(tr_raw, tr_raw, history_cutoff_date=tr_end)
        va_feat = make_features(va_raw, tr_raw, history_cutoff_date=tr_end)

        X_tr, X_va = tr_feat[FEATURE_COLUMNS], va_feat[FEATURE_COLUMNS]
        y_r_tr, y_r_va = tr_feat["Revenue"].to_numpy(dtype=float), va_feat["Revenue"].to_numpy(dtype=float)
        y_c_tr, y_c_va = tr_feat["COGS"].to_numpy(dtype=float), va_feat["COGS"].to_numpy(dtype=float)

        oof_y_rev_list.append(y_r_va)
        oof_y_cogs_list.append(y_c_va)
        oof_fold_ids.append(np.full(len(va_raw), fold_id, dtype=int))

        for mname in model_names:
            hl = DEFAULT_MODEL_HALF_LIVES[mname]
            mr = registry[mname]()
            mc = registry[mname]()
            if hl is not None:
                sw = compute_recency_weights(tr_feat["Date"], tr_end, hl)
                mr.fit(X_tr, y_r_tr, sample_weight=sw)
                mc.fit(X_tr, y_c_tr, sample_weight=sw)
            else:
                mr.fit(X_tr, y_r_tr)
                mc.fit(X_tr, y_c_tr)

            pr = np.clip(mr.predict(X_va), 0.0, None)
            pc = np.clip(mc.predict(X_va), 0.0, None)
            oof_rev[mname].append(pr)
            oof_cogs[mname].append(pc)

            mr_m = _metrics(y_r_va, pr)
            mc_m = _metrics(y_c_va, pc)
            fold_rows.append({
                "model": mname,
                "fold": fold_id,
                "val_year": va_start.year,
                "train_rows": len(tr_raw),
                "val_rows": len(va_raw),
                "rev_MAE": mr_m["MAE"],
                "rev_RMSE": mr_m["RMSE"],
                "rev_MAPE": mr_m["MAPE"],
                "rev_R2": mr_m["R2"],
                "cogs_MAE": mc_m["MAE"],
                "cogs_RMSE": mc_m["RMSE"],
                "cogs_MAPE": mc_m["MAPE"],
                "cogs_R2": mc_m["R2"],
                "combined_MAE": mr_m["MAE"] + mc_m["MAE"],
            })

    y_rev_all = np.concatenate(oof_y_rev_list)
    y_cogs_all = np.concatenate(oof_y_cogs_list)
    fold_ids_all = np.concatenate(oof_fold_ids)
    post_mask = np.isin(fold_ids_all, POST_SHIFT_FOLDS)

    oof_rev_arr = {m: np.concatenate(oof_rev[m]) for m in model_names}
    oof_cogs_arr = {m: np.concatenate(oof_cogs[m]) for m in model_names}

    ens_weights = fit_oof_convex_ensemble(
        oof_rev_arr, oof_cogs_arr, y_rev_all, y_cogs_all, candidate_names=ENSEMBLE_CANDIDATES
    )
    oof_rev_arr["oof_convex_ensemble"] = sum(ens_weights[n] * oof_rev_arr[n] for n in ENSEMBLE_CANDIDATES)
    oof_cogs_arr["oof_convex_ensemble"] = sum(ens_weights[n] * oof_cogs_arr[n] for n in ENSEMBLE_CANDIDATES)

    tr_lookup = {
        int(f["fold"]): int(len(dev_df[dev_df["Date"] <= pd.Timestamp(str(f["train_end"]))]))
        for f in CV_FOLDS
    }
    for fold_cfg in CV_FOLDS:
        fid = int(fold_cfg["fold"])
        fm = fold_ids_all == fid
        yr = pd.Timestamp(str(fold_cfg["val_start"])).year
        mr_m = _metrics(y_rev_all[fm], oof_rev_arr["oof_convex_ensemble"][fm])
        mc_m = _metrics(y_cogs_all[fm], oof_cogs_arr["oof_convex_ensemble"][fm])
        fold_rows.append({
            "model": "oof_convex_ensemble",
            "fold": fid,
            "val_year": yr,
            "train_rows": tr_lookup[fid],
            "val_rows": int(np.sum(fm)),
            "rev_MAE": mr_m["MAE"],
            "rev_RMSE": mr_m["RMSE"],
            "rev_MAPE": mr_m["MAPE"],
            "rev_R2": mr_m["R2"],
            "cogs_MAE": mc_m["MAE"],
            "cogs_RMSE": mc_m["RMSE"],
            "cogs_MAPE": mc_m["MAPE"],
            "cogs_R2": mc_m["R2"],
            "combined_MAE": mr_m["MAE"] + mc_m["MAE"],
        })

    fold_df = pd.DataFrame(fold_rows)

    summary_rows: list[dict] = []
    for mname in model_names + ["oof_convex_ensemble"]:
        m_rev_all = _metrics(y_rev_all, oof_rev_arr[mname])
        m_cogs_all = _metrics(y_cogs_all, oof_cogs_arr[mname])
        m_rev_post = _metrics(y_rev_all[post_mask], oof_rev_arr[mname][post_mask])
        m_cogs_post = _metrics(y_cogs_all[post_mask], oof_cogs_arr[mname][post_mask])
        summary_rows.append({
            "model": mname,
            "architecture": "ensemble" if mname == "oof_convex_ensemble" else (
                "baseline" if "seasonal" in mname else "level_normalized_multiplicative"
            ),
            "overall_rev_MAE": round(m_rev_all["MAE"], 2),
            "overall_rev_RMSE": round(m_rev_all["RMSE"], 2),
            "overall_rev_MAPE": round(m_rev_all["MAPE"], 2),
            "overall_rev_R2": round(m_rev_all["R2"], 4),
            "overall_cogs_MAE": round(m_cogs_all["MAE"], 2),
            "overall_cogs_RMSE": round(m_cogs_all["RMSE"], 2),
            "overall_cogs_R2": round(m_cogs_all["R2"], 4),
            "overall_combined_MAE": round(m_rev_all["MAE"] + m_cogs_all["MAE"], 2),
            "post_shift_rev_MAE": round(m_rev_post["MAE"], 2),
            "post_shift_rev_RMSE": round(m_rev_post["RMSE"], 2),
            "post_shift_rev_MAPE": round(m_rev_post["MAPE"], 2),
            "post_shift_rev_R2": round(m_rev_post["R2"], 4),
            "post_shift_cogs_MAE": round(m_cogs_post["MAE"], 2),
            "post_shift_cogs_RMSE": round(m_cogs_post["RMSE"], 2),
            "post_shift_cogs_R2": round(m_cogs_post["R2"], 4),
            "post_shift_combined_MAE": round(m_rev_post["MAE"] + m_cogs_post["MAE"], 2),
        })

    summary_df = pd.DataFrame(summary_rows).sort_values("post_shift_combined_MAE").reset_index(drop=True)

    # Pre-defined champion rule: lowest post-shift (2020-2021) combined MAE
    # subject to beating seasonal_trend_baseline on 4-fold overall combined MAE
    base_overall = float(
        summary_df.loc[summary_df["model"] == "seasonal_trend_baseline", "overall_combined_MAE"].iloc[0]
    )
    eligible = summary_df[summary_df["overall_combined_MAE"] < base_overall]
    champion = str(
        (eligible if len(eligible) > 0 else summary_df).sort_values("post_shift_combined_MAE").iloc[0]["model"]
    )

    report_data = _run_dev_explainability(dev_df, fold_df, champion)
    return summary_df, fold_df, ens_weights, champion, report_data


def _run_dev_explainability(dev_df: pd.DataFrame, fold_df: pd.DataFrame, champion: str) -> dict:
    """Compute Feature Importance, SHAP (RF & LGBM), and CV plots strictly on DEV."""
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    dev_feat = make_features(dev_df, dev_df, history_cutoff_date=DEV_END)
    X_dev = dev_feat[FEATURE_COLUMNS]
    y_rev = dev_feat["Revenue"].to_numpy(dtype=float)

    registry = build_model_registry(RANDOM_STATE)
    tree_names = ["rf_mult", "lgbm_mult_mae", "xgb_mult_mae", "cb_mult_mae"]
    fitted_trees: dict[str, object] = {}
    imp_dict: dict[str, np.ndarray] = {}

    for tname in tree_names:
        model = registry[tname]()
        model.fit(X_dev, y_rev)
        fitted_trees[tname] = model
        raw_imp = np.asarray(model.named_steps["model"].feature_importances_, dtype=float)
        imp_dict[tname] = raw_imp / raw_imp.sum() * 100.0

    imp_matrix = pd.DataFrame(imp_dict, index=SHAPE_FEATURE_COLUMNS).T
    avg_imp = imp_matrix.mean(axis=0)
    importance_df = pd.DataFrame({
        "Feature": SHAPE_FEATURE_COLUMNS,
        "Importance_%": avg_imp.values,
    }).sort_values("Importance_%", ascending=False).reset_index(drop=True)

    # Plot average feature importance
    fig, ax = plt.subplots(figsize=(10, 7))
    top_imp = importance_df.head(20)
    ax.barh(top_imp["Feature"], top_imp["Importance_%"], color=plt.cm.viridis(np.linspace(0.25, 0.9, len(top_imp)))[::-1])
    ax.invert_yaxis()
    ax.set_xlabel("Relative Importance (%)")
    ax.set_title("Average Feature Importance (4 Scale-Free Tree Models, DEV 2012–2021)")
    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "feature_importance.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # Plot per-model stacked importance (top 12 features)
    top12 = importance_df["Feature"].head(12).tolist()
    fig, ax = plt.subplots(figsize=(12, 5.5))
    imp_matrix[top12].plot(kind="barh", stacked=True, ax=ax, colormap="tab20")
    ax.set_xlabel("Relative Importance (%)")
    ax.set_title("Top-12 Feature Importance by Model (Scale-Free DEV Revenue Ratio)")
    ax.legend(loc="center left", bbox_to_anchor=(1, 0.5), fontsize=8.5)
    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "feature_importance_by_model.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # SHAP on RF and LGBM (scale-free ratio units, strictly fit on DEV)
    rng = np.random.default_rng(RANDOM_STATE)
    sample_n = min(1500, len(X_dev))
    idx = np.sort(rng.choice(len(X_dev), size=sample_n, replace=False))

    X_rf_imp = fitted_trees["rf_mult"].transform_shape(X_dev).iloc[idx]
    X_lgb_imp = fitted_trees["lgbm_mult_mae"].transform_shape(X_dev).iloc[idx]

    shap_rf = shap.TreeExplainer(fitted_trees["rf_mult"].named_steps["model"]).shap_values(X_rf_imp)
    shap_lgb = shap.TreeExplainer(fitted_trees["lgbm_mult_mae"].named_steps["model"]).shap_values(X_lgb_imp)

    fig = plt.figure(figsize=(10, 6))
    shap.summary_plot(shap_rf, X_rf_imp, feature_names=SHAPE_FEATURE_COLUMNS, show=False, max_display=15)
    plt.title("SHAP Summary — RandomForest Ratio Model (DEV 2012–2021, relative ratio units)")
    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "shap_rf_summary.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    fig = plt.figure(figsize=(10, 6))
    shap.summary_plot(shap_lgb, X_lgb_imp, feature_names=SHAPE_FEATURE_COLUMNS, show=False, max_display=15)
    plt.title("SHAP Summary — LightGBM MAE Ratio Model (DEV 2012–2021, relative ratio units)")
    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "shap_lgb_summary.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    shap_rf_mean = np.mean(np.abs(shap_rf), axis=0)
    shap_lgb_mean = np.mean(np.abs(shap_lgb), axis=0)
    shap_df = pd.DataFrame({
        "Feature": SHAPE_FEATURE_COLUMNS,
        "SHAP_RF": shap_rf_mean,
        "SHAP_RF_%": shap_rf_mean / shap_rf_mean.sum() * 100.0,
        "SHAP_LGB": shap_lgb_mean,
        "SHAP_LGB_%": shap_lgb_mean / shap_lgb_mean.sum() * 100.0,
    })
    shap_df["SHAP_Avg_%"] = (shap_df["SHAP_RF_%"] + shap_df["SHAP_LGB_%"]) / 2.0
    shap_df = shap_df.sort_values("SHAP_Avg_%", ascending=False).reset_index(drop=True)
    shap_df.to_csv(FIGURES_DIR / "shap_importance.csv", index=False)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
    top_rf = shap_df.sort_values("SHAP_RF_%", ascending=False).head(12)
    axes[0].barh(top_rf["Feature"], top_rf["SHAP_RF_%"], color="#1f77b4")
    axes[0].invert_yaxis()
    axes[0].set_title("Mean |SHAP| % — RandomForest Ratio (DEV)")
    top_lgb = shap_df.sort_values("SHAP_LGB_%", ascending=False).head(12)
    axes[1].barh(top_lgb["Feature"], top_lgb["SHAP_LGB_%"], color="#ff7f0e")
    axes[1].invert_yaxis()
    axes[1].set_title("Mean |SHAP| % — LightGBM MAE Ratio (DEV)")
    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "shap_bar_comparison.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    top4 = shap_df["Feature"].head(4).tolist()
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    for ax, feat in zip(axes.flatten(), top4):
        shap.dependence_plot(feat, shap_lgb, X_lgb_imp, feature_names=SHAPE_FEATURE_COLUMNS, show=False, ax=ax)
        ax.set_title(f"SHAP Dependence (LGBM Ratio, DEV): {feat}")
    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "shap_dependence_top4.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    comp = shap_df[["Feature", "SHAP_Avg_%"]].merge(importance_df[["Feature", "Importance_%"]], on="Feature")
    comp = comp.rename(columns={"Importance_%": "FI_Avg_%"}).sort_values("SHAP_Avg_%", ascending=False)
    comp.to_csv(FIGURES_DIR / "shap_vs_fi_comparison.csv", index=False)

    top_c = comp.head(12)
    fig, ax = plt.subplots(figsize=(10, 5.5))
    xp = np.arange(len(top_c))
    w = 0.36
    ax.bar(xp - w / 2, top_c["SHAP_Avg_%"], w, label="SHAP Avg |SHAP| (%)", color="#2196F3")
    ax.bar(xp + w / 2, top_c["FI_Avg_%"], w, label="Tree FI Avg (%)", color="#4CAF50")
    ax.set_xticks(xp)
    ax.set_xticklabels(top_c["Feature"], rotation=40, ha="right")
    ax.set_ylabel("Relative Importance (%)")
    ax.set_title("SHAP vs Tree Feature Importance (Top 12, DEV 2012–2021)")
    ax.legend()
    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "shap_vs_fi.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # CV comparison plot (champion vs baseline across folds)
    champ_f = fold_df[fold_df["model"] == champion].sort_values("fold")
    base_f = fold_df[fold_df["model"] == "seasonal_trend_baseline"].sort_values("fold")
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))
    axes[0].plot(champ_f["val_year"], champ_f["rev_MAE"], "o-", label=champion)
    axes[0].plot(base_f["val_year"], base_f["rev_MAE"], "s--", label="seasonal_trend_baseline")
    axes[0].set_title("Revenue MAE by Fold (DEV CV)")
    axes[0].set_ylabel("MAE (VND)")
    axes[0].legend(fontsize=8)
    axes[1].plot(champ_f["val_year"], champ_f["rev_RMSE"], "o-", label=champion)
    axes[1].plot(base_f["val_year"], base_f["rev_RMSE"], "s--", label="seasonal_trend_baseline")
    axes[1].set_title("Revenue RMSE by Fold (DEV CV)")
    axes[1].set_ylabel("RMSE (VND)")
    axes[2].plot(champ_f["val_year"], champ_f["rev_R2"], "o-", label=champion)
    axes[2].plot(base_f["val_year"], base_f["rev_R2"], "s--", label="seasonal_trend_baseline")
    axes[2].axhline(0, color="gray", lw=0.8, linestyle=":")
    axes[2].set_title("Revenue R² by Fold (DEV CV)")
    axes[2].set_ylabel("R²")
    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "cv_results.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    return {
        "champion_model": champion,
        "feature_importance": importance_df.to_dict("records"),
        "shap_importance": shap_df.to_dict("records"),
        "shap_vs_fi": comp.to_dict("records"),
        "cv_results": champ_f.to_dict("records"),
        "holdout": None,
        "holdout_status": "PENDING_GATE3_APPROVAL",
    }


def main() -> None:
    OUTPUTS_TABLES.mkdir(parents=True, exist_ok=True)
    summary_df, fold_df, ens_weights, champion, report_data = run_dev_cv()

    summary_df.to_csv(CV_COMPARISON_PATH, index=False)
    fold_df.to_csv(CV_FOLD_DETAILS_PATH, index=False)
    (FIGURES_DIR / "report_data.json").write_text(json.dumps(report_data, indent=2) + "\n", encoding="utf-8")

    protocol = {
        "protocol_version": "1.0",
        "frozen_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "seed": RANDOM_STATE,
        "split": {
            "dev_end": DEV_END,
            "purge_start": None,
            "purge_end": None,
            "test_start": TEST_START,
            "test_end": TEST_END,
            "kaggle_forecast_start": FORECAST_START,
            "kaggle_forecast_end": FORECAST_END,
            "cv_blocks": CV_FOLDS,
        },
        "publication_lag_days": 730,
        "feature_columns": FEATURE_COLUMNS,
        "shape_feature_columns": SHAPE_FEATURE_COLUMNS,
        "forbidden_feature_columns": sorted(FORBIDDEN_FEATURES),
        "champion_model": champion,
        "champion_selection_metric": (
            "Lowest DEV post-shift regime (2020-2021) Combined MAE "
            "subject to beating seasonal_trend_baseline on 4-fold overall Combined MAE"
        ),
        "model_half_lives_years": DEFAULT_MODEL_HALF_LIVES,
        "ensemble_candidates": ENSEMBLE_CANDIDATES,
        "ensemble_weights": ens_weights,
        "hyperparameters": {
            "architecture": "LevelNormalizedRegressor (target = y / train_year_mean, anchor = last_complete_train_year_mean)",
            "ridge_alpha": 10.0,
            "rf_mult": {"n_estimators": 400, "max_depth": 10, "min_samples_leaf": 5},
            "lgbm_mult_mae": {"objective": "regression_l1", "n_estimators": 400, "learning_rate": 0.02, "max_depth": 5, "num_leaves": 23, "min_child_samples": 25},
            "xgb_mult_mae": {"objective": "reg:absoluteerror", "n_estimators": 400, "learning_rate": 0.02, "max_depth": 4, "min_child_weight": 15},
            "cb_mult_mae": {"loss_function": "MAE", "iterations": 600, "learning_rate": 0.025, "depth": 5, "l2_leaf_reg": 6.0},
        },
        "threshold_selection_rule": "Not applicable (continuous daily regression forecasting)",
        "frozen_theta": None,
        "cost_parameters": {
            "fn_cost_source": "Not applicable (MAE/RMSE/R2 symmetric regression loss per competition spec)",
            "fn_cost_value": None,
            "fp_cost_source": "Not applicable (MAE/RMSE/R2 symmetric regression loss per competition spec)",
            "fp_cost_value": None,
        },
    }
    protocol["protocol_sha256"] = _canonical_sha256(protocol)
    FROZEN_PROTOCOL_PATH.write_text(json.dumps(protocol, indent=2) + "\n", encoding="utf-8")

    print("=== DEV WALK-FORWARD CV SUMMARY (sorted by post_shift_combined_MAE) ===")
    print(summary_df[["model", "overall_rev_MAE", "overall_rev_R2", "overall_combined_MAE", "post_shift_rev_MAE", "post_shift_rev_R2", "post_shift_combined_MAE"]].to_string(index=False))
    print(f"\nEnsemble weights (DEV OOF, softmax Nelder-Mead): {ens_weights}")
    print(f"Selected Champion: {champion}")
    print(f"Frozen protocol SHA-256: {protocol['protocol_sha256']}")
    print(f"Saved -> {CV_COMPARISON_PATH}, {CV_FOLD_DETAILS_PATH}, {FROZEN_PROTOCOL_PATH}")


if __name__ == "__main__":
    main()
