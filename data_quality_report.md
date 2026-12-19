# Data Quality & 5-Part Exploratory Data Analysis Report (`DEV`-Only)

> **Holdout Guarantee:** Every statistic in this report is computed strictly on `DEV` (`Date <= 2021-12-31`, `n = 3,468` daily sales rows). Locked `TEST` (`2022-01-01` → `2022-12-31`) was **not** read.

## Part 1 — Schema, Completeness & Source Manifest

- Manifest generated: `2026-12-19T14:40:37Z` (14 canonical CSVs; SHA-256 recorded in `outputs/tables/data_manifest.json`).
- `DEV` sales coverage: `2012-07-04` → `2021-12-31` (`3,468` rows, `0` gaps, `0` nulls).
- `DEV` operational coverage: `610,941` orders, `676,601` order_items, `37,884` returns, `610,941` payments, `55,015` inventory snapshots, `3,287` web_traffic rows, `46` promotions.

| File | Size (bytes) | Rows (Full File) | SHA-256 (prefix) |
|---|---:|---:|---|
| `customers.csv` | 7,079,679 | 121,930 | `5e58abf49e99...` |
| `geography.csv` | 1,402,281 | 39,948 | `f5d150bdfdfc...` |
| `inventory.csv` | 5,668,678 | 60,247 | `1bbcdd89569a...` |
| `order_items.csv` | 23,942,735 | 714,669 | `a8b2adfe54ee...` |
| `orders.csv` | 45,963,232 | 646,945 | `f4b3029f386f...` |
| `payments.csv` | 18,383,288 | 646,945 | `aacef7716fe1...` |
| `products.csv` | 195,223 | 2,412 | `890946808d82...` |
| `promotions.csv` | 4,444 | 50 | `158ee5843ee4...` |
| `returns.csv` | 2,281,456 | 39,939 | `501717bc76cf...` |
| `reviews.csv` | 6,791,414 | 113,551 | `523085940895...` |
| `sales.csv` | 129,634 | 3,833 | `081d539f50d4...` |
| `sample_submission.csv` | 18,530 | 548 | `1c0c574c3bc0...` |
| `shipments.csv` | 19,756,082 | 566,067 | `9a96bd80dde3...` |
| `web_traffic.csv` | 208,722 | 3,652 | `9bc9b72e44a8...` |

## Part 2 — Missingness Regimes & Reconciliation

### Missingness Summary (`DEV`)

| Table | Column(s) | Null % | Regime / Treatment |
|---|---|---:|---|
| `sales (DEV)` | `All columns` | 0.00% | Complete daily grid (0 gaps) |
| `orders (DEV)` | `order_date, order_status, payment_method` | 0.00% | No nulls |
| `order_items (DEV)` | `promo_id` | 61.25% | Non-promotional line items (structural MNAR/expected) |
| `order_items (DEV)` | `promo_id_2` | 99.97% | Non-stacked line items (structural expected) |
| `customers (DEV)` | `gender` | 0.00% | Optional profile field |
| `customers (DEV)` | `age_group` | 0.00% | Optional profile field (excluded in Q6 per spec) |
| `customers (DEV)` | `acquisition_channel` | 0.00% | Optional marketing attribution |
| `promotions (DEV)` | `applicable_category` | 78.26% | Null denotes store-wide promotion |

### Accounting Reconciliation: `sales.csv` vs `orders` (`DEV`)

- **All orders vs `sales.csv`:** Mean abs diff Revenue = **0.00 VND**, COGS = **0.00 VND** (`n = 3,468` days).
- **Non-cancelled orders vs `sales.csv`:** Mean abs diff Revenue = **405,768.21 VND**, COGS = **349,595.93 VND** (`cancelled` = **9.18%** of `DEV` orders).
- **Treatment & Justification:**
  - `sales.csv` aggregates **all** order statuses including `cancelled`. Therefore, **Part 3 forecasting** targets `sales.csv` directly to match Kaggle's official ground truth.
  - **Part 2 operational P&L analytics** filters `order_status != 'cancelled'` so business recommendations reflect realized orders, explicitly disclosing this reconciliation delta.

## Part 3 — Distributions, Outliers & Negative Margin Episodes (`DEV`)

- Daily `Revenue`: mean `4,400,441`, median `3,751,127`, std `2,680,300`, min `279,814`, max `20,905,271`.
- Daily `COGS`: mean `3,789,801`, median `3,242,000`, std `2,264,533`, min `236,576`, max `16,535,858`.
- Negative monthly Gross Margin % episodes in `DEV`: **6 months** — every odd-year August (`2013, 2015, 2017, 2019, 2021`) plus `2021-12`.

| Month | Revenue (VND) | COGS (VND) | Gross Margin % | Known Promotion Cause |
|---|---:|---:|---:|---|
| `2013-08` | 116,271,756 | 151,947,691 | **-30.68%** | Urban Blowout (fixed 50, Streetwear) |
| `2015-08` | 119,854,987 | 158,626,609 | **-32.35%** | Urban Blowout (fixed 50, Streetwear) |
| `2017-08` | 117,297,362 | 158,809,473 | **-35.39%** | Urban Blowout (fixed 50, Streetwear) |
| `2019-08` | 81,495,590 | 109,395,939 | **-34.24%** | Urban Blowout (fixed 50, Streetwear) |
| `2021-08` | 68,280,027 | 95,650,916 | **-40.09%** | Urban Blowout (fixed 50, Streetwear) |
| `2021-12` | 50,403,908 | 51,447,905 | **-2.07%** | Year-End Sale (20%, stackable) |

- **Anomaly Diagnosis:** Odd-year August aggregate GM% = **-34.03%** vs even-year August GM% = **20.43%**. All promotions remain authentic business events (not data errors) and are encoded as deterministic biennial calendar indicators.

## Part 4 — Temporal & Regime Drift (`DEV`)

- **Critical Structural Break (Jan 2019):** Mean daily `Revenue` dropped from **5,070,141 VND** (`2012–2018`) to **2,951,052 VND** (`2019–2021`), a permanent **-41.8%** level shift.
- **Modeling Implication:** Unweighted tree models trained equally on 2012–2018 and 2019–2021 will severely over-predict post-2019 revenue unless equipped with recency weighting / level adaptation and validated on post-shift folds (`2020`, `2021`).

| Year | Days | Mean Revenue | Std Revenue | Mean COGS | Annual GM% (Ratio) |
|---:|---:|---:|---:|---:|---:|
| 2012 | 181 | 4,096,673 | 1,684,324 | 3,245,646 | 20.77% |
| 2013 | 365 | 4,540,190 | 2,272,147 | 4,016,384 | 11.54% |
| 2014 | 365 | 5,128,345 | 2,677,531 | 4,313,993 | 15.88% |
| 2015 | 365 | 5,177,901 | 2,645,186 | 4,562,854 | 11.88% |
| 2016 | 366 | 5,750,384 | 3,087,505 | 4,864,916 | 15.40% |
| 2017 | 365 | 5,236,067 | 3,075,067 | 4,642,153 | 11.34% |
| 2018 | 365 | 5,068,829 | 3,168,626 | 4,225,139 | 16.64% |
| 2019 | 365 | 3,114,524 | 1,642,734 | 2,753,981 | 11.58% |
| 2020 | 366 | 2,881,181 | 1,637,312 | 2,420,998 | 15.97% |
| 2021 | 365 | 2,857,643 | 1,644,091 | 2,578,439 | 9.77% |

## Part 5 — Target Relationships (`DEV`)

- Pearson correlation(`Revenue`, `COGS`) = **0.9752** (strong co-movement; forecasting both consistently matters).
- Peak seasonality occurs in **April–June** (pre-summer/mid-year demand); lowest revenue occurs in **November–December** despite the `Year-End Sale`.

### Day-of-Week Profile (`DEV`)

| Day | Mean Revenue | Mean COGS |
|---|---:|---:|
| Mon | 4,424,791 | 3,808,973 |
| Tue | 4,585,673 | 3,941,054 |
| Wed | 4,800,730 | 4,127,442 |
| Thu | 4,651,897 | 4,013,328 |
| Fri | 4,167,433 | 3,595,553 |
| Sat | 4,004,726 | 3,453,241 |
| Sun | 4,166,989 | 3,588,276 |

### Monthly Seasonality Profile (`DEV`)

| Month | Mean Revenue | Mean COGS | Aggregated GM% |
|---:|---:|---:|---:|
| 01 | 2,665,213 | 2,155,093 | 19.14% |
| 02 | 3,553,082 | 2,878,602 | 18.98% |
| 03 | 4,982,794 | 4,264,400 | 14.42% |
| 04 | 6,735,482 | 5,679,257 | 15.68% |
| 05 | 6,807,710 | 5,439,808 | 20.09% |
| 06 | 6,638,223 | 5,553,950 | 16.33% |
| 07 | 4,810,642 | 4,322,702 | 10.14% |
| 08 | 4,519,045 | 4,479,882 | 0.87% |
| 09 | 3,891,727 | 3,454,377 | 11.24% |
| 10 | 3,390,435 | 2,720,282 | 19.77% |
| 11 | 2,698,424 | 2,321,272 | 13.98% |
| 12 | 2,607,575 | 2,510,773 | 3.71% |

### Key `DEV` Findings Driving Feature & Validation Design
1. **No short lags (`< 548d`):** Required Kaggle horizon is 548 days. Only calendar, Fourier harmonics, deterministic promo flags, and `>= 730d` (2-year / 4-year) lags are leak-free.
2. **Biennial odd-year cycle:** `is_odd_year` and `is_biennial_urban_blowout` capture the recurring odd-year `Urban Blowout` (Jul 30–Sep 02) and `Rural Special` (Jan 30–Mar 01).
3. **Post-2019 regime shift:** Expanding-window CV reports both 4-fold overall (`2018–2021`) and post-shift (`2020–2021`) metrics to evaluate adaptation to the lower post-2019 regime.
4. **Zero uninvestigated DQ anomalies remain.**
