# Spec, Rubric & Audit Remediation Checklist

Extracted from `datathon-competition/Đề thi Vòng 1.pdf`, the project audit report, and `/data-ml-workflow` guardrails.

## A. Competition Spec Requirements (`Đề thi Vòng 1.pdf`)

| ID | Exact Spec / Rubric Requirement | Weight / Gate | Implementation Artifact | Automated Check | Status |
|---|---|---|---|---|---|
| S1 | Part 1: 10 MCQ questions computed directly from the provided CSVs | 20% (20 pts) | `datathon-competition/part1.ipynb`, `part2.ipynb` | `test_part1_q9_return_rate` | [x] |
| S2 | Part 2: 4-level analytics (Descriptive → Diagnostic → Predictive → Prescriptive) with titled/labeled plots and quantified recommendations | 60% (60 pts) | `src/part2_analytics.py`, `datathon-competition/part2.ipynb`, `part2.1.png`–`part2.5.png` | `test_part2_clean_accounting_and_empirical_forecast` | [x] |
| S3 | Part 3: Forecast daily `Revenue` and `COGS` for `2023-01-01` → `2024-07-01` (548 rows, exact `sample_submission.csv` date order) | 12 pts (Leaderboard) | `src/eval_test_once.py`, `datathon-competition/datathon-2026-round-1/submission.csv` | Phase 4 post-run assertion | [ ] |
| S4 | Evaluation metrics: MAE, RMSE, R² (plus MAPE for interpretability) | Core Req | `src/dev_pipeline.py`, `src/eval_test_once.py` | Unit tests + CV CSV | [x] |
| S5 | "Không dùng dữ liệu ngoài" (no external data) | Disqualification | `src/features.py` (only provided CSVs) | Code review | [x] |
| S6 | "Tính tái lập (Reproducibility): Đính kèm toàn bộ mã nguồn. Đặt random seed khi cần thiết." | Disqualification | `src/config.py` (`RANDOM_STATE=42`), `src/*.py`, `README.md` | Reproducible seeds in `frozen_protocol.json` | [x] |
| S7 | No test target leakage: "(1) sử dụng Revenue/COGS từ tập test làm đặc trưng" | Disqualification | `src/prepare_splits.py`, `src/dev_pipeline.py`, `src/eval_test_once.py` | `test_dev_pipeline_has_no_test_read`, `test_test_corruption_invariance` | [x] |
| S8 | Explainability: SHAP values / feature importances in business language | 8 pts (Tech report) | `src/dev_pipeline.py`, `part3_report.ipynb`, `shap_*.png`, `feature_importance*.png` | Generated artifacts check | [x] |
| S9 | Report: NeurIPS 2025 LaTeX template, `<= 4` main pages (excluding references/appendix), GitHub link, README | Submission Gate | `paper.tex`, `K-ATM_report.pdf`, `README.md` | Phase 5 `pdfinfo` check | [ ] |

## B. Audit Remediation Items

| ID | Severity | Audit Finding | Exact Fix | Verification | Status |
|---|---|---|---|---|---|
| A1 | CRITICAL | Per-Day Oracle Selection inflated MAE to 86,946 / R² > 0.99 | Delete Oracle Selection completely; report honest out-of-sample Walk-Forward CV & single-pass holdout metrics | `test_no_oracle_or_remap_in_src` | [x] |
| A2 | CRITICAL | `part3.ipynb` `remap_year` + `train_full` history leakage + non-recursive short lags (`1d/7d/14d/28d`, `roll_7/30/90d`) + scoring vs `sample_submission.csv` | Remove `remap_year`; isolate `DEV <= 2021-12-31`; restrict lags to `>= 730d` scale-free rolling ratios; train-only `SimpleImputer`; never read `sample_submission` targets | `test_forbidden_features_excluded`, `test_feature_truncation_invariance`, `test_test_corruption_invariance` | [x] |
| A3 | CRITICAL | `baseline.ipynb` in-sample leakage (`growth_rev`, `seasonal`, `base_rev` fit on full 2012–2022 then evaluated on 2021–2022) | Fit baseline strictly on `year <= 2020` when validating on `2021` (`DEV`-only) | Executed `baseline.ipynb` | [x] |
| A4 | MAJOR | `part2.ipynb` Cell 18 hardcoded `pred_gm[-1] -= 25` to force Q4-2023 `-18%` story | Replace with empirical OLS (`gm_pct ~ t + Q2 + Q3 + Q4 + odd_q3`) on 2013–2022 non-cancelled Streetwear data with 95% PI | `test_part2_clean_accounting_and_empirical_forecast` | [x] |
| A5 | MAJOR | `part2.ipynb` Cells 16–19 included `cancelled` orders and Cell 19 used full-sample `avg_cogs` | Filter `order_status != 'cancelled'`; document reconciliation delta vs `sales.csv`; use contemporaneous quarter-segment weighted unit COGS | `test_part2_clean_accounting_and_empirical_forecast` | [x] |
| A6 | MAJOR | `part2.ipynb` Cell 11 Q9 comment said `# Answer: Size XL` while output was `S` | Align Q9 formula to spec (`returns` rows / `order_items` rows by size) and update comment to `# Answer: Size S` | `test_part1_q9_return_rate` | [x] |
| A7 | MINOR | Duplicate `hust/` directory (incl. tracked `.parquet`) and LaTeX build artifacts | `git rm -r hust/`, remove `.aux/.log/.out`, `texput.log`, `datathon.md`, `part3_2.ipynb` | `check_holdout_hygiene.py` | [x] |

## C. `/data-ml-workflow` Governance Gates

| ID | Gate Requirement | Artifact | Automated Check | Status |
|---|---|---|---|---|
| G0 | Physical & script separation (`DEV` vs `Locked TEST`) | `work/gold_dev.csv`, `work/gold_test_locked.csv`, `src/dev_pipeline.py`, `src/eval_test_once.py` | `test_dev_pipeline_has_no_test_read` | [x] |
| G1 | `DEV`-only 5-part EDA & checksum manifest | `outputs/tables/data_manifest.json`, `data_quality_report.md` | `max_date <= 2021-12-31` assertion in `src/eda_dev.py` | [x] |
| G2 | TDD anti-leakage tests + scaling benchmark | `tests/test_pipeline_hygiene.py`, `outputs/tables/benchmark_scaling.csv` | `unittest` suite PASS (7/7) | [x] |
| G3 | Pre-registered `frozen_protocol.json` committed before holdout eval | `outputs/tables/frozen_protocol.json` | `check_holdout_hygiene.py --stage pre-freeze` exits `0` | [x] |
| G4 | Single-pass holdout evaluation (`test_results.json` committed exactly once) | `outputs/tables/test_results.json` | `check_holdout_hygiene.py --stage post-test` exits `0` (Phase 4 — pending approval) | [ ] |
| G5 | Final report, PDF page check, release summary | `paper.tex`, `K-ATM_report.pdf`, `README.md` | `check_holdout_hygiene.py --stage final` exits `0` (Phase 5 — pending approval) | [ ] |
