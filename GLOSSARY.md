# Domain Glossary & Data Contracts

## 1. Financial & Operational Metrics

| Term | Formula | Source & Scope |
|---|---|---|
| `Revenue` (daily target) | Daily total net revenue from `sales.csv` | `sales.csv` (`2012-07-04` → `2022-12-31`) |
| `COGS` (daily target) | Daily total cost of goods sold from `sales.csv` | `sales.csv` (`2012-07-04` → `2022-12-31`) |
| `Gross Margin %` | `(Revenue - COGS) / Revenue × 100` (undefined / `NaN` if `Revenue == 0`) | Computed on aggregated monthly/quarterly totals (ratio of sums, never mean of ratios) |
| `Operational P&L` (Part 2) | `revenue = quantity × unit_price`, `cogs_total = quantity × cogs` filtered to `order_status != 'cancelled'` | `orders.csv` ⋈ `order_items.csv` ⋈ `products.csv` |
| `Net Cleared Stock` | `units_sold - units_received` | `inventory.csv` (positive = inventory drawn down; negative = inventory accumulating) |
| `Weighted Unit COGS` | `sum(quantity × cogs) / sum(quantity)` computed contemporaneously per `(Quarter, segment)` | Avoids look-ahead bias from full-sample global `avg_cogs` |
| `Trapped Working Capital` | `mean_monthly_stock_on_hand × contemporaneous_weighted_unit_cogs` | Quarter-level Streetwear working capital valuation |
| `Safe Stock Target` | `1.0 × quarterly_opt_sold_qty` (caps ending stock at 1 quarter of sales; `opt_received = max(safe_target - current_stock + opt_sold_qty, 0)`) | Prescriptive simulation rule applied from `2019Q1` onward |
| `Floor Margin Rule` | In quarters with `actual_gm_pct < 0`, disallow below-cost line items (`unit_price < cogs`) | Counterfactual diagnostic; assumes zero cross-price demand spillover |

## 2. Reconciliation Contract (`sales.csv` vs `orders`)

- `sales.csv` matches `sum(quantity × unit_price)` and `sum(quantity × cogs)` across **ALL** rows in `orders.csv` with **0.00 MAE difference** (all 3,833 dates match identically).
- `orders.csv` contains ~59,462 `cancelled` orders (~9.2% of orders).
- **Decision:**
  - **Part 3 Forecasting** predicts the official Kaggle target defined in `sales.csv` (and evaluated by Kaggle's `sales_test.csv`).
  - **Part 2 Business P&L Analytics** excludes `order_status == 'cancelled'` to reflect realized operational orders and explicitly reports the reconciliation delta between non-cancelled P&L and `sales.csv`.

## 3. Chronological Split & Holdout Separation

| Partition | Date Range | Rows | Artifact | Allowed Usage |
|---|---|---|---|---|
| `DEV` | `2012-07-04` → `2021-12-31` | 3,468 | `work/gold_dev.csv` (gitignored) | All EDA, DQ, feature design, walk-forward CV, model & ensemble selection, SHAP |
| `Locked TEST` | `2022-01-01` → `2022-12-31` | 365 | `work/gold_test_locked.csv` (gitignored) | Accessed **exactly once** by `src/eval_test_once.py --evaluate-test` after `frozen_protocol.json` is committed |
| `Kaggle Forecast` | `2023-01-01` → `2024-07-01` | 548 | `sample_submission.csv['Date']` only | Final submission date index only. Placeholder `Revenue`/`COGS` values in `sample_submission.csv` are **never** used for training or evaluation. |

### `DEV` Expanding-Window Walk-Forward CV Folds
- **Fold 1:** train `2012-07-04`–`2017-12-31` → val `2018-01-01`–`2018-12-31` (pre-shift)
- **Fold 2:** train `2012-07-04`–`2018-12-31` → val `2019-01-01`–`2019-12-31` (structural break year)
- **Fold 3:** train `2012-07-04`–`2019-12-31` → val `2020-01-01`–`2020-12-31` (post-shift even year)
- **Fold 4:** train `2012-07-04`–`2020-12-31` → val `2021-01-01`–`2021-12-31` (post-shift odd year with `Urban Blowout`)

## 4. Horizon-Safe Feature & Forbidden-Column Policy

- Maximum required forecast horizon: **548 days** (`2023-01-01` → `2024-07-01`).
- Any lag/rolling target feature must have lookback **`>= 730 days`** (2 calendar years, `Feb-29` → `Feb-28`), ensuring 100% availability at inference time without target leakage or recursive error compounding.
- **Forbidden features** (never permitted in `FEATURE_COLUMNS`):
  - Short lags: `rev_lag_1d`, `rev_lag_7d`, `rev_lag_14d`, `rev_lag_28d`, `cogs_lag_1d`, `cogs_lag_7d`, `cogs_lag_14d`, `cogs_lag_28d`
  - Short rolling windows: `rev_roll_7d`, `rev_roll_30d`, `rev_roll_90d`, `cogs_roll_7d`, `cogs_roll_30d`, `cogs_roll_90d`
  - Raw targets: `Revenue`, `COGS`
  - Tricks: `remap_year`, Per-Day Oracle Selection, reading `sample_submission.csv` target columns
- **Deterministic Promo Calendar:** Derived exclusively from `DEV` `promotions.csv` (`2013`–`2021` schedule; recurring annual windows + biennial odd-year `Rural Special` and `Urban Blowout`).

## 5. v2.0 Forecasting Architecture (Pre-Holdout `DEV` Upgrade)
- **Month-End / Payday Features (9 deterministic cols):** `days_in_month`, `days_to_month_end`, `dom_progress`, `days_from_month_boundary`, `dom_sin_1/2`, `dom_cos_1/2`, `is_payday_window` — aligns variable-length months (28/29/30/31 days) where revenue peaks at `days_to_month_end == 1` (`1.74×` daily mean).
- **Coupled COGS Ratio (`CoupledForecastModel`):** Predicts Revenue via `LevelNormalizedRegressor` (`y / train_year_mean`, anchored at last complete training year mean) and enforces financial coupling `COGS_hat = Revenue_hat × clip(COGS/Revenue_hat, 0.2, 2.0)`. Prevents biennial odd/even-year anchor mismatch between `COGS` and `Revenue` under `Urban Blowout`.
- **Feature Sets:** `FEATURE_COLUMNS` = 37 cols (incl. `year` for level anchoring); `SHAPE_FEATURE_COLUMNS` = 36 scale-free cols (excl. `year`).
