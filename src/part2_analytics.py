"""Clean Part 2 business analytics & empirical visualizations (non-cancelled P&L, no hardcoded shock)."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
import seaborn as sns

from src.config import DATA_DIR, FIGURES_DIR, OUTPUTS_TABLES, PART2_METRICS_PATH


def _load_clean_tables() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    sales = pd.read_csv(DATA_DIR / "sales.csv", parse_dates=["Date"]).sort_values("Date").reset_index(drop=True)
    orders = pd.read_csv(DATA_DIR / "orders.csv", parse_dates=["order_date"])
    order_items = pd.read_csv(DATA_DIR / "order_items.csv", low_memory=False)
    products = pd.read_csv(DATA_DIR / "products.csv")
    inventory = pd.read_csv(DATA_DIR / "inventory.csv", parse_dates=["snapshot_date"])
    orders_clean = orders[orders["order_status"] != "cancelled"].copy()
    return sales, orders, orders_clean, order_items, products, inventory


def _fit_empirical_streetwear_gm_ols(q_df: pd.DataFrame) -> dict:
    """Fit OLS: gm_pct ~ 1 + t + Q2 + Q3 + Q4 + (odd_year & Q3) on 2013-2022 non-cancelled Streetwear."""
    df = q_df[q_df["Quarter"] >= "2013Q1"].reset_index(drop=True).copy()
    df["t"] = np.arange(len(df), dtype=float)
    df["year"] = df["Quarter"].dt.year
    df["qnum"] = df["Quarter"].dt.quarter
    df["odd_q3"] = ((df["year"] % 2 == 1) & (df["qnum"] == 3)).astype(float)

    def _design(frame: pd.DataFrame) -> np.ndarray:
        return np.column_stack([
            np.ones(len(frame)),
            frame["t"].to_numpy(dtype=float),
            (frame["qnum"] == 2).astype(float).to_numpy(),
            (frame["qnum"] == 3).astype(float).to_numpy(),
            (frame["qnum"] == 4).astype(float).to_numpy(),
            frame["odd_q3"].to_numpy(dtype=float),
        ])

    X = _design(df)
    y = df["gm_pct"].to_numpy(dtype=float)
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ beta
    n, p = X.shape
    sse = float(np.sum(resid ** 2))
    sst = float(np.sum((y - np.mean(y)) ** 2))
    r2 = 1.0 - sse / sst
    s2 = sse / (n - p)
    cov_beta = s2 * np.linalg.inv(X.T @ X)

    quarters_2023 = pd.period_range(start="2023Q1", end="2023Q4", freq="Q")
    fut = pd.DataFrame({
        "Quarter": quarters_2023,
        "t": np.arange(len(df), len(df) + 4, dtype=float),
        "year": quarters_2023.year,
        "qnum": quarters_2023.quarter,
    })
    fut["odd_q3"] = ((fut["year"] % 2 == 1) & (fut["qnum"] == 3)).astype(float)
    X_fut = _design(fut)
    pred_mean = X_fut @ beta
    # 95% prediction interval (t_{0.975, df=n-p} ~ 2.032 for df=34)
    from scipy.stats import t as t_dist
    t_crit = float(t_dist.ppf(0.975, df=n - p))
    pred_se = np.sqrt(s2 * (1.0 + np.einsum("ij,jk,ik->i", X_fut, np.linalg.inv(X.T @ X), X_fut)))
    pi_low = pred_mean - t_crit * pred_se
    pi_high = pred_mean + t_crit * pred_se

    return {
        "n_obs": int(n),
        "r2": float(r2),
        "rmse": float(np.sqrt(sse / n)),
        "intercept": float(beta[0]),
        "trend_per_quarter": float(beta[1]),
        "odd_q3_coeff": float(beta[5]),
        "quarters_2023": [str(q) for q in quarters_2023],
        "pred_gm_pct_2023": [round(float(v), 2) for v in pred_mean],
        "pi95_low_2023": [round(float(v), 2) for v in pi_low],
        "pi95_high_2023": [round(float(v), 2) for v in pi_high],
        "pred_gm_pct_2023q3": round(float(pred_mean[2]), 2),
        "pred_gm_pct_2023q4": round(float(pred_mean[3]), 2),
    }


def compute_part2_results(save_plots: bool = False) -> dict:
    """Compute clean Part 2 metrics (filtering cancelled orders & zero look-ahead COGS)."""
    sales, orders_all, orders_clean, order_items, products, inventory = _load_clean_tables()

    # Reconciliation delta (full 2012-2022 operational P&L vs sales.csv)
    cancelled_count = int((orders_all["order_status"] == "cancelled").sum())
    cancelled_pct = float(cancelled_count / len(orders_all) * 100)

    orders_clean["Quarter"] = orders_clean["order_date"].dt.to_period("Q")
    inventory["Month"] = inventory["snapshot_date"].dt.to_period("M")
    inventory["Quarter"] = inventory["snapshot_date"].dt.to_period("Q")

    clean_items = (
        order_items.merge(products, on="product_id")
        .merge(orders_clean[["order_id", "Quarter", "order_date"]], on="order_id")
    )
    clean_items["revenue"] = clean_items["quantity"] * clean_items["unit_price"]
    clean_items["cogs_total"] = clean_items["quantity"] * clean_items["cogs"]

    # Check delta vs sales.csv
    nc_daily = clean_items.groupby("order_date")[["revenue", "cogs_total"]].sum().reset_index()
    rec = sales.merge(nc_daily, left_on="Date", right_on="order_date", how="inner")
    rev_delta_pct = float((rec["Revenue"].sum() - rec["revenue"].sum()) / rec["Revenue"].sum() * 100)

    # Monthly overview (sales.csv)
    sales_monthly = sales.set_index("Date").resample("ME")[["Revenue", "COGS"]].sum().reset_index()
    sales_monthly["gm_pct"] = (sales_monthly["Revenue"] - sales_monthly["COGS"]) / sales_monthly["Revenue"] * 100
    worst_month = sales_monthly.loc[sales_monthly["gm_pct"].idxmin()]

    # Streetwear quarterly non-cancelled P&L
    sw_sales = clean_items[clean_items["category"] == "Streetwear"].copy()
    sw_sales["is_loss"] = sw_sales["unit_price"] < sw_sales["cogs"]
    sw_sales["loss_qty"] = np.where(sw_sales["is_loss"], sw_sales["quantity"], 0)
    sw_sales["loss_revenue"] = np.where(sw_sales["is_loss"], sw_sales["revenue"], 0.0)
    sw_sales["loss_profit"] = np.where(sw_sales["is_loss"], sw_sales["revenue"] - sw_sales["cogs_total"], 0.0)

    sw_q = sw_sales.groupby("Quarter")[["revenue", "cogs_total", "discount_amount"]].sum().reset_index()
    sw_q["gm_pct"] = (sw_q["revenue"] - sw_q["cogs_total"]) / sw_q["revenue"] * 100

    # Empirical OLS 2023 forecast (ZERO hardcoded -25)
    ols_res = _fit_empirical_streetwear_gm_ols(sw_q)

    # Inventory by category & Streetwear net cleared
    inv_monthly_cat = inventory.groupby(["Quarter", "Month", "category"])["stock_on_hand"].sum().reset_index()
    inv_q_cat = inv_monthly_cat.groupby(["Quarter", "category"])["stock_on_hand"].mean().reset_index()
    inv_pivot = inv_q_cat.pivot(index="Quarter", columns="category", values="stock_on_hand").fillna(0)

    gm_q_cat = clean_items.groupby(["Quarter", "category"])[["revenue", "cogs_total"]].sum().reset_index()
    gm_q_cat["gm_pct"] = (gm_q_cat["revenue"] - gm_q_cat["cogs_total"]) / gm_q_cat["revenue"] * 100
    gm_pivot = gm_q_cat.pivot(index="Quarter", columns="category", values="gm_pct").fillna(0)

    sw_inv = inventory[inventory["category"] == "Streetwear"]
    sw_inv_q = sw_inv.groupby("Quarter")[["units_sold", "units_received"]].sum().reset_index()
    sw_inv_q["net_cleared"] = sw_inv_q["units_sold"] - sw_inv_q["units_received"]
    cleared_df = pd.merge(sw_q[["Quarter", "discount_amount"]], sw_inv_q, on="Quarter", how="inner")
    neg_cleared_quarters = int((cleared_df["net_cleared"] < 0).sum())

    # Prescriptive simulation (2019Q1-2022Q4) using contemporaneous quarter-segment weighted unit COGS
    df_fin_seg = sw_sales.groupby(["Quarter", "segment"]).agg(
        actual_revenue=("revenue", "sum"),
        actual_cogs_total=("cogs_total", "sum"),
        quantity=("quantity", "sum"),
        loss_qty=("loss_qty", "sum"),
        loss_revenue=("loss_revenue", "sum"),
        loss_profit=("loss_profit", "sum"),
    ).reset_index()
    df_fin_seg["weighted_unit_cogs"] = df_fin_seg["actual_cogs_total"] / df_fin_seg["quantity"]
    df_fin_seg["actual_profit"] = df_fin_seg["actual_revenue"] - df_fin_seg["actual_cogs_total"]
    df_fin_seg["actual_gm_pct"] = df_fin_seg["actual_profit"] / df_fin_seg["actual_revenue"] * 100

    inv_m_seg = sw_inv.groupby(["Quarter", "Month", "segment"])[["stock_on_hand", "units_sold", "units_received"]].sum().reset_index()
    df_inv_seg = inv_m_seg.groupby(["Quarter", "segment"]).agg(
        actual_stock=("stock_on_hand", "mean"),
        actual_received=("units_received", "sum"),
    ).reset_index()

    sim = df_inv_seg.merge(df_fin_seg, on=["Quarter", "segment"], how="inner")
    sim = sim[sim["Quarter"] >= "2016Q1"].reset_index(drop=True)
    start_q = pd.Period("2019Q1", freq="Q")
    sim["opt_revenue"] = sim["actual_revenue"].astype(float)
    sim["opt_profit"] = sim["actual_profit"].astype(float)
    sim["opt_stock"] = sim["actual_stock"].astype(float)
    sim["opt_sold_qty"] = sim["quantity"].astype(float)

    for seg in sim["segment"].unique():
        mask = sim["segment"] == seg
        idxs = sim[mask].index.tolist()
        s_idx_list = sim[mask & (sim["Quarter"] == start_q)].index
        if len(s_idx_list) == 0:
            continue
        curr_stock = float(sim.loc[s_idx_list[0] - 1, "actual_stock"])
        for i in idxs:
            if sim.loc[i, "Quarter"] >= start_q:
                if sim.loc[i, "actual_gm_pct"] < 0:
                    sim.loc[i, "opt_sold_qty"] = sim.loc[i, "quantity"] - sim.loc[i, "loss_qty"]
                    sim.loc[i, "opt_revenue"] = sim.loc[i, "actual_revenue"] - sim.loc[i, "loss_revenue"]
                    sim.loc[i, "opt_profit"] = sim.loc[i, "actual_profit"] - sim.loc[i, "loss_profit"]
                safe_target = sim.loc[i, "opt_sold_qty"] * 1.0
                required_received = safe_target - curr_stock + sim.loc[i, "opt_sold_qty"]
                opt_received = max(required_received, 0.0)
                curr_stock = curr_stock + opt_received - sim.loc[i, "opt_sold_qty"]
                sim.loc[i, "opt_stock"] = max(curr_stock, 0.0)

    # Contemporaneous quarter-segment weighted unit COGS valuation (zero look-ahead)
    sim["actual_trapped_capital"] = sim["actual_stock"] * sim["weighted_unit_cogs"]
    sim["opt_trapped_capital"] = sim["opt_stock"] * sim["weighted_unit_cogs"]
    df_final = sim.groupby("Quarter").agg(
        actual_stock=("actual_stock", "sum"),
        opt_stock=("opt_stock", "sum"),
        actual_profit=("actual_profit", "sum"),
        opt_profit=("opt_profit", "sum"),
        actual_trapped_capital=("actual_trapped_capital", "sum"),
        opt_trapped_capital=("opt_trapped_capital", "sum"),
    ).reset_index()
    df_final["freed_capital"] = df_final["actual_trapped_capital"] - df_final["opt_trapped_capital"]
    df_final["profit_saved"] = df_final["opt_profit"] - df_final["actual_profit"]

    q4_2022 = df_final[df_final["Quarter"] == "2022Q4"].iloc[0]
    q3_2019 = df_final[df_final["Quarter"] == "2019Q3"].iloc[0]
    q3_2021 = df_final[df_final["Quarter"] == "2021Q3"].iloc[0]

    if save_plots:
        sns.set_theme(style="whitegrid")
        FIGURES_DIR.mkdir(parents=True, exist_ok=True)
        _save_part2_plots(sales_monthly, inv_pivot, gm_pivot, cleared_df, sw_inv, sw_q, ols_res, df_final, start_q)

    metrics = {
        "cancelled_orders_filtered": True,
        "contemporaneous_weighted_cogs": True,
        "cancelled_orders_count": cancelled_count,
        "cancelled_orders_pct": round(cancelled_pct, 2),
        "reconciliation_rev_delta_pct_vs_sales_csv": round(rev_delta_pct, 2),
        "worst_month_sales_csv": {
            "month": worst_month["Date"].strftime("%Y-%m"),
            "gm_pct": round(float(worst_month["gm_pct"]), 2),
        },
        "streetwear_net_cleared_negative_quarters": neg_cleared_quarters,
        "streetwear_total_quarters": int(len(cleared_df)),
        "forecast_2023_model": ols_res,
        "simulation_2019_2022": {
            "q4_2022_actual_capital_vnd": round(float(q4_2022["actual_trapped_capital"]), 0),
            "q4_2022_opt_capital_vnd": round(float(q4_2022["opt_trapped_capital"]), 0),
            "q4_2022_freed_capital_vnd": round(float(q4_2022["freed_capital"]), 0),
            "avg_freed_capital_vnd": round(float(df_final[df_final["Quarter"] >= start_q]["freed_capital"].mean()), 0),
            "q3_2019_actual_profit_vnd": round(float(q3_2019["actual_profit"]), 0),
            "q3_2019_opt_profit_vnd": round(float(q3_2019["opt_profit"]), 0),
            "q3_2019_profit_saved_vnd": round(float(q3_2019["profit_saved"]), 0),
            "q3_2021_actual_profit_vnd": round(float(q3_2021["actual_profit"]), 0),
            "q3_2021_opt_profit_vnd": round(float(q3_2021["opt_profit"]), 0),
            "q3_2021_profit_saved_vnd": round(float(q3_2021["profit_saved"]), 0),
        },
    }
    return metrics


def _save_part2_plots(
    sales_monthly: pd.DataFrame,
    inv_pivot: pd.DataFrame,
    gm_pivot: pd.DataFrame,
    cleared_df: pd.DataFrame,
    sw_inv: pd.DataFrame,
    sw_q: pd.DataFrame,
    ols_res: dict,
    df_final: pd.DataFrame,
    start_q: pd.Period,
) -> None:
    # part2.1.png: Monthly Revenue, COGS, GM% (sales.csv)
    fig, ax1 = plt.subplots(figsize=(16, 6.5))
    ax1.plot(sales_monthly["Date"], sales_monthly["Revenue"], marker="o", markersize=3, color="#1f77b4", label="Doanh thu (sales.csv)", lw=1.5)
    ax1.plot(sales_monthly["Date"], sales_monthly["COGS"], marker="o", markersize=3, color="#ff7f0e", label="COGS (sales.csv)", lw=1.5)
    ax1.set_xlabel("Thời gian")
    ax1.set_ylabel("Đơn vị (VND)")
    ax1.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{x:,.0f}"))
    ax2 = ax1.twinx()
    ax2.plot(sales_monthly["Date"], sales_monthly["gm_pct"], marker="s", markersize=3, color="#2ca02c", linestyle="--", label="Gross Margin (%)", lw=1.4)
    ax2.axhline(0, color="#2ca02c", lw=0.9, linestyle=":", alpha=0.7)
    ax2.set_ylabel("Gross Margin (%)")
    ax1.xaxis.set_major_locator(mdates.MonthLocator(interval=6))
    ax1.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    plt.setp(ax1.get_xticklabels(), rotation=45, ha="right", fontsize=9)
    l1, lb1 = ax1.get_legend_handles_labels()
    l2, lb2 = ax2.get_legend_handles_labels()
    ax1.legend(l1 + l2, lb1 + lb2, loc="upper center", bbox_to_anchor=(0.5, 1.13), ncol=3, frameon=False)
    ax1.set_title("Doanh thu, COGS và Gross Margin theo tháng (2012–2022)", fontsize=14, fontweight="bold", pad=32)
    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "part2.1.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # part2.2.png: Quarterly Inventory & Non-cancelled GM% by Category
    common_q = inv_pivot.index.intersection(gm_pivot.index)
    inv_p = inv_pivot.loc[common_q]
    gm_p = gm_pivot.loc[common_q]
    cats = inv_p.columns
    colors = ["#5b84b1", "#fc766a", "#5f4b8b", "#e69a8d"]
    x = np.arange(len(common_q))
    fig, ax1 = plt.subplots(figsize=(15, 7.5))
    ax1.stackplot(x, [inv_p[c] for c in cats], labels=[f"Tồn kho ({c})" for c in cats], colors=colors, alpha=0.35)
    ax2 = ax1.twinx()
    for i, c in enumerate(cats):
        if c in gm_p.columns:
            ax2.plot(x, gm_p[c], label=f"GM% ({c})", color=colors[i % len(colors)], marker="o", markersize=4, lw=2.0)
    ax1.set_ylim(0, inv_p.sum(axis=1).max() * 2.2)
    ax2.set_ylim(gm_p.min().min() * 2.5, gm_p.max().max() + 10)
    ax2.axhline(0, color="red", linestyle="--", lw=1.3, alpha=0.8, label="Hòa vốn (0%)")
    ax1.set_xticks(x)
    ax1.set_xticklabels([f"Q{q.quarter}-{q.year}" for q in common_q], rotation=45, fontsize=8)
    ax1.set_xlabel("Quý")
    ax1.set_ylabel("Trung bình Tồn kho (Số lượng)")
    ax2.set_ylabel("Gross Margin (%) — đã lọc đơn hủy")
    l1, lb1 = ax1.get_legend_handles_labels()
    l2, lb2 = ax2.get_legend_handles_labels()
    ax1.legend(l1 + l2, lb1 + lb2, loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=4, fontsize=9)
    plt.title("Tồn kho & Gross Margin theo Danh mục (Đã lọc đơn cancelled)", fontsize=15, fontweight="bold", pad=16)
    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "part2.2.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # part2.3.png: Streetwear Discount vs Net Cleared (non-cancelled)
    fig, ax1 = plt.subplots(figsize=(14, 6.5))
    x = np.arange(len(cleared_df))
    ax1.bar(x, cleared_df["discount_amount"], color="#e74c3c", alpha=0.6, width=0.6, label="Tổng tiền Giảm giá (non-cancelled)")
    ax1.set_ylabel("Tổng tiền Giảm giá (VND)", color="#c0392b")
    ax1.yaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{v:,.0f}"))
    ax1.set_xticks(x)
    ax1.set_xticklabels([f"Q{q.quarter}-{q.year}" for q in cleared_df["Quarter"]], rotation=45, fontsize=8)
    ax2 = ax1.twinx()
    pt_colors = ["#27ae60" if v > 0 else "#2c3e50" for v in cleared_df["net_cleared"]]
    ax2.plot(x, cleared_df["net_cleared"], color="#2c3e50", lw=1.8, zorder=1)
    ax2.scatter(x, cleared_df["net_cleared"], color=pt_colors, s=55, zorder=2, label="Thực xả (Bán - Nhập)")
    ax2.axhline(0, color="red", linestyle="--", lw=1.5, label="Mốc 0")
    ax2.set_ylabel("Lượng Tồn kho Thực xả (Số lượng)", color="#2c3e50")
    mabs = max(abs(cleared_df["net_cleared"].max()), abs(cleared_df["net_cleared"].min()))
    ax2.set_ylim(-mabs * 1.2, mabs * 1.2)
    ax1.set_ylim(0, cleared_df["discount_amount"].max() * 1.3)
    l1, lb1 = ax1.get_legend_handles_labels()
    l2, lb2 = ax2.get_legend_handles_labels()
    ax1.legend(l1 + l2, lb1 + lb2, loc="upper left", fontsize=10)
    plt.title("Tác động Giảm giá lên Tồn kho Thực xả — Streetwear (Đã lọc đơn hủy)", fontsize=14, fontweight="bold", pad=16)
    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "part2.3.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # part2.4.png: Empirical 2023 Forecast (OLS with biennial odd_Q3 + 95% PI, zero hardcoded shock)
    inv_m = sw_inv.groupby(["Quarter", "Month"])["stock_on_hand"].sum().reset_index()
    hist_inv = inv_m.groupby("Quarter")["stock_on_hand"].mean().reset_index()
    df_h = hist_inv.merge(sw_q[["Quarter", "gm_pct"]], on="Quarter", how="inner")
    df_h = df_h[df_h["Quarter"] >= "2018Q1"].reset_index(drop=True)
    x_h = np.arange(len(df_h))
    x_p = np.arange(len(df_h), len(df_h) + 4)
    z_inv = np.polyfit(x_h, df_h["stock_on_hand"], 1)
    pred_inv = np.poly1d(z_inv)(x_p)
    pred_gm = np.array(ols_res["pred_gm_pct_2023"], dtype=float)
    pi_lo = np.array(ols_res["pi95_low_2023"], dtype=float)
    pi_hi = np.array(ols_res["pi95_high_2023"], dtype=float)
    q23 = pd.period_range(start="2023Q1", end="2023Q4", freq="Q")
    all_x = np.concatenate([x_h, x_p])
    all_labels = [f"Q{q.quarter}-{q.year}" for q in df_h["Quarter"]] + [f"Q{q.quarter}-{q.year}" for q in q23]

    fig, ax1 = plt.subplots(figsize=(14, 7))
    ax1.fill_between(x_h, 0, df_h["stock_on_hand"], color="#3498db", alpha=0.35, label="Tồn kho thực tế")
    ax1.fill_between(x_p, 0, pred_inv, color="#e74c3c", alpha=0.45, hatch="//", label="Tồn kho dự báo (Linear trend)")
    ax1.plot(all_x, np.concatenate([df_h["stock_on_hand"], pred_inv]), color="#2980b9", linestyle="--", lw=1.6)
    ax1.set_ylim(0, max(pred_inv) * 2.1)
    ax1.set_ylabel("Tồn kho Streetwear (Số lượng)", color="#2980b9")
    ax1.set_xlabel("Quý")

    ax2 = ax1.twinx()
    ax2.plot(x_h, df_h["gm_pct"], color="#2c3e50", marker="o", lw=2.2, label="GM% thực tế (non-cancelled)")
    ax2.plot(np.concatenate([x_h[-1:], x_p]), np.concatenate([df_h["gm_pct"].tail(1), pred_gm]),
             color="#c0392b", marker="X", markersize=7, linestyle=":", lw=2.5,
             label=f"GM% dự báo OLS (R²={ols_res['r2']:.3f})")
    ax2.fill_between(x_p, pi_lo, pi_hi, color="#c0392b", alpha=0.18, label="95% Prediction Interval")
    ax2.axhline(0, color="black", linestyle="-", lw=1.2, alpha=0.7)
    ax2.set_ylabel("Gross Margin (%)", color="#2c3e50")
    ax2.set_ylim(min(pi_lo.min(), df_h["gm_pct"].min()) - 8, df_h["gm_pct"].max() + 14)

    q3_x = x_p[2]
    ax2.annotate(
        f"Dự báo Q3-2023:\n{pred_gm[2]:.1f}% (Urban Blowout)",
        xy=(q3_x, pred_gm[2]),
        xytext=(q3_x - 3.2, pred_gm[2] - 5),
        arrowprops=dict(facecolor="#c0392b", shrink=0.05, width=1.6, headwidth=7),
        fontsize=10, color="#c0392b", fontweight="bold",
    )
    ax1.set_xticks(all_x)
    ax1.set_xticklabels(all_labels, rotation=45, fontsize=9)
    l1, lb1 = ax1.get_legend_handles_labels()
    l2, lb2 = ax2.get_legend_handles_labels()
    ax1.legend(l1 + l2, lb1 + lb2, loc="upper left", fontsize=9.5)
    plt.title("Dự báo Thực nghiệm 2023: Tồn kho & GM% Streetwear (OLS có biến giả Urban Blowout)", fontsize=14, fontweight="bold", pad=16)
    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "part2.4.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # part2.5.png: Prescriptive Simulation (contemporaneous weighted COGS, non-cancelled)
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 9), sharex=True)
    x = np.arange(len(df_final))
    start_idx_plot = int(df_final.index[df_final["Quarter"] == start_q].tolist()[0])
    ax1.plot(x, df_final["actual_profit"], color="#e74c3c", marker="o", lw=2.2, label="Lợi nhuận thực tế (non-cancelled)")
    ax1.plot(x, df_final["opt_profit"], color="#27ae60", marker="s", lw=2.5, label="Lợi nhuận tối ưu (Floor Margin)")
    ax1.axhline(0, color="black", lw=1.0)
    ax1.axvspan(start_idx_plot, x[-1], color="#f1c40f", alpha=0.1)
    ax1.axvline(start_idx_plot, color="gray", linestyle="--", lw=1.3)
    ax1.set_title("Hiệu quả Sàn Lợi nhuận (Đã lọc đơn hủy)", fontsize=13, fontweight="bold")
    ax1.set_ylabel("Lợi nhuận gộp (VND)")
    ax1.yaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{v:,.0f}"))
    ax1.legend(loc="upper left")

    ax2.plot(x, df_final["actual_trapped_capital"], color="#c0392b", marker="o", lw=2.0, label="Vốn lưu đọng thực tế (COGS theo quý/phân khúc)")
    ax2.fill_between(x, df_final["opt_trapped_capital"], df_final["actual_trapped_capital"],
                     where=(x >= start_idx_plot), color="#3498db", alpha=0.3, label="Vốn giải phóng")
    ax2.plot(x, df_final["opt_trapped_capital"], color="#2980b9", marker="s", lw=2.5, label="Vốn lưu đọng tối ưu (Safe Stock 1.0x)")
    ax2.axvspan(start_idx_plot, x[-1], color="#f1c40f", alpha=0.1)
    ax2.axvline(start_idx_plot, color="gray", linestyle="--", lw=1.3)
    ax2.set_title("Hiệu quả Tối ưu Tồn kho & Giải phóng Vốn (COGS gia quyền cùng kỳ)", fontsize=13, fontweight="bold")
    ax2.set_ylabel("Vốn lưu đọng (VND)")
    ax2.yaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{v:,.0f}"))
    ax2.legend(loc="upper left")

    plt.xticks(x, [f"Q{q.quarter}-{q.year}" for q in df_final["Quarter"]], rotation=45, fontsize=8.5)
    plt.xlabel("Quý")
    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "part2.5.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    OUTPUTS_TABLES.mkdir(parents=True, exist_ok=True)
    metrics = compute_part2_results(save_plots=True)
    PART2_METRICS_PATH.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    print(f"Saved clean Part 2 metrics -> {PART2_METRICS_PATH}")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
