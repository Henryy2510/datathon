# Workflow Handover Notes

Tracks gated execution under `/data-ml-workflow` for `Henryy2510/datathon`.

## Gate 0 — Spec Audit, Architecture & Guardrails (2026-12-19)
- **Completed Skills:** `data-ml-workflow` (Phase 0), read `references/hard-guardrails.md`, read `git-guardrails/SKILL.md`
- **Inputs Verified:** Read `datathon-competition/Đề thi Vòng 1.pdf` (17 pages), all notebooks (`part1`, `part2`, `part3`, `baseline`, `part3_report`), `paper.tex`, `report_data.json`, and verified dataset schemas read-only.
- **Artifacts Written:** `spec_checklist.md`, `GLOSSARY.md`, `.gitignore`, `handover_notes.md`
- **Cleanup Completed:** Removed duplicate `hust/` (including tracked `hust/train_clean_final.parquet`), removed tracked LaTeX build files (`texput.log`, `paper.aux`, `paper.log`, `paper.out`), removed untracked scratch files (`datathon.md`, `datathon-competition/part3_2.ipynb`).
- **Environment Constraints Documented:**
  - `.venv` lacks `pyarrow`/`fastparquet` → isolated splits saved in gitignored `work/` as UTF-8 CSV (`work/gold_dev.csv`, `work/gold_test_locked.csv`).
  - `/home/henry/.config/matplotlib` is read-only → set `MPLCONFIGDIR=/tmp/matplotlib`.
  - `pytest` absent in `.venv` → test suite written with stdlib `unittest`.
- **Open Risks / User Sign-Off Needed:** `git-guardrails` hook (`.agents/hooks.json`) deferred until after the user approves `git push` to GitHub.

## Gate 1 — Data Acquisition & 5-Part EDA (`DEV`-only) (2026-12-19)
- **Completed Skills:** `exploratory-data-analysis` (strictly on `DEV <= 2021-12-31`)
- **Inputs Verified:** 14 canonical CSVs checksummed in `outputs/tables/data_manifest.json`; `sales.csv` contiguous daily grid (`3,833` rows, 0 gaps, 0 nulls) split into `work/gold_dev.csv` (`3,468` rows, `max_date = 2021-12-31`) and `work/gold_test_locked.csv` (`365` rows, `2022-01-01` → `2022-12-31`).
- **Artifacts Written:** `src/config.py`, `src/prepare_splits.py`, `src/eda_dev.py`, `outputs/tables/data_manifest.json`, `data_quality_report.md`.
- **Key Findings:** `sales.csv` matches ALL orders (0.00 MAE diff) including cancelled orders; permanent ~40% revenue drop starting Jan 2019; biennial odd-year August `Urban Blowout` drives negative monthly GM% (-30.7% to -40.1%).
- **Open Risks / User Sign-Off Needed:** None blocking Phase 2.

## Gate 2 — Scalable Processing & Leak-Free Feature Pipeline (`DEV`-only) (2026-12-19)
- **Completed Skills:** `tdd`, `feature-engineering`
- **Tests Verified:** `MPLCONFIGDIR=/tmp/matplotlib .venv/bin/python -m unittest discover -s tests -v` → **7/7 OK** (truncation invariance `< 1e-12`, test-corruption invariance `< 1e-12`, forbidden lag exclusion, no Oracle/remap_year, Part 2 non-cancelled & empirical OLS, Part 1 Q9 = `S`).
- **Artifacts Written:** `tests/test_pipeline_hygiene.py`, `src/features.py`, `src/models.py`, `src/part2_analytics.py`, `src/benchmark_scaling.py`, `src/dev_pipeline.py`, `src/eval_test_once.py`, `outputs/tables/benchmark_scaling.csv`.
- **Scaling Benchmark (Linux, warm OS cache):** `1x` (3,468 rows): 0.352s / 255.1 MB RSS; `2x` (6,936 rows): 0.397s / 261.7 MB RSS; `4x` (13,872 rows): 0.536s / 279.2 MB RSS.
- **Open Risks / User Sign-Off Needed:** None blocking Phase 3 `DEV` CV execution.

## Gate 3 — `DEV` Modeling, Pre-Freeze Audit & Protocol Lock (2026-12-19)
- **Completed Skills:** `data-ml-workflow` (Phase 3), `analyst-peer-reviewer` & `code-review` self-audit vs `spec_checklist.md`
- **Architecture Upgrade:** Switched from raw-level models (confused by Jan 2019 -41.8% regime break) to strictly causal `LevelNormalizedRegressor` (daily ratio = `y / train_year_mean`, anchored at `last_complete_train_year_mean`, 27 scale-free shape features excluding raw `year`).
- **DEV Walk-Forward CV (2018–2021 & Post-Shift 2020–2021):**
  - Champion: `lgbm_mult_mae` — 4-Fold Combined MAE = `1,755,555` (vs baseline `2,046,627`, `-14.2%`), Post-Shift (2020–2021) Rev MAE = `533,937`, Rev R² = `0.7850`, Combined MAE = `1,024,496` (vs baseline `1,063,028`).
  - Ensemble (`oof_convex_ensemble`, softmax Nelder-Mead): 4-Fold Combined MAE = `1,755,322`, Post-Shift Combined MAE = `1,026,768` (`0.850 lgbm_mult_mae + 0.150 xgb_mult_mae`).
- **Notebooks Executed Cleanly (0 error cells):** `part1.ipynb`, `part2.ipynb`, `baseline.ipynb`, `part3.ipynb`, `part3_report.ipynb`.
- **Scaling Benchmark Updated (Linux, warm OS cache):** `1x` 3,468 rows: `0.664s / 248.4 MB`; `2x` 6,936 rows: `0.224s / 256.1 MB`; `4x` 13,872 rows: `0.367s / 268.6 MB`.
- **Tests Verified:** `7/7 OK` (`tests/test_pipeline_hygiene.py`).
- **Protocol Frozen:** `outputs/tables/frozen_protocol.json` SHA-256 = `cff947665d5190ccd212ea1b6bb87427e3816c719352aeab8b429d16414b3f4b`.
- **Open Risks / User Sign-Off Needed:** **HARD STOP GATE 3.** Awaiting explicit user approval before executing `src/eval_test_once.py --evaluate-test` (Phase 4), updating `README.md` / `paper.tex` / `K-ATM_report.pdf` (Phase 5), and running `git push origin main`.

## Gate 3 (v2.0 Upgrade) — Month-End Features & Coupled COGS Ratio (2026-12-19)
- **Rationale:** `DEV` OOF residual analysis revealed top-10 errors clustered at month-end/start boundaries and biennial COGS bias under independent anchoring (`+275k/day` in even year 2020, `-259k/day` in odd year 2021).
- **Changes Applied (`DEV`-only; Locked TEST `2022` untouched):**
  - Added 9 deterministic month-end/payday alignment features (`37` total cols, `36` scale-free shape cols).
  - Implemented `CoupledForecastModel` ($\widehat{\text{COGS}} = \widehat{\text{Revenue}} \times \text{clip}(\widehat{\text{COGS}/\text{Revenue}}, 0.2, 2.0)$) + `lgbm_mult_mae_uncoupled` ablation.
  - Switched `SimpleImputer` / `StandardScaler` to `.set_output(transform="pandas")` eliminating all LightGBM feature-name warnings.
- **v2.0 `DEV` Walk-Forward CV Results:**
  - Champion: `lgbm_mult_mae_coupled` — 4-Fold Combined MAE = `1,772,569` (vs baseline `2,046,627`, `-13.4%`); Post-Shift (2020–2021) Rev MAE = `535,613` (`R² = 0.7915`), COGS MAE = `465,133` (`R² = 0.7836`), Combined MAE = `1,000,746` (vs v1 `1,024,496`, uncoupled ablation `1,027,652`, baseline `1,063,028`).
- **Tests Verified:** `8/8 OK` (added `test_coupled_cogs_ratio_coherence`, zero LightGBM warnings).
- **Scaling Benchmark v2.0 (Linux, warm OS cache):** `1x` (3,468 rows): `0.541s / 253.6 MB`; `2x`: `0.492s / 264.0 MB`; `4x`: `0.832s / 281.8 MB`.
- **Notebooks Re-executed (0 errors):** `part3.ipynb`, `part3_report.ipynb`.
- **Protocol v2.0 Frozen:** `outputs/tables/frozen_protocol.json` SHA-256 = `57feb08f0315d730651f11f18222f11ca02d87cb8d740f9fa71a9e19d8801ca3`.
- **Open Risks / User Sign-Off Needed:** **HARD STOP GATE 3.** Ready for explicit approval to run Phase 4 (`src/eval_test_once.py --evaluate-test`), Phase 5 (`README.md`, `paper.tex`, `K-ATM_report.pdf`), and `git push origin main`.

## Gate 4 — Single-Pass Holdout Evaluation (2026-12-20)
- **Completed Action:** Executed `src/eval_test_once.py --evaluate-test` **exactly once** under frozen protocol v2.0 (`57feb08f0315d730651f11f18222f11ca02d87cb8d740f9fa71a9e19d8801ca3`).
- **Single-Pass Commit:** `f473f8f` (`eval: single-pass holdout evaluation under frozen protocol`) containing `outputs/tables/test_results.json` ONLY.
- **Holdout Results (`2022-01-01` → `2022-12-31`, `365` days):**
  - Revenue: `MAE = 629,666.57`, `RMSE = 869,531.70`, `MAPE = 19.86%`, `R² = 0.7301`
  - COGS: `MAE = 593,129.86`, `RMSE = 811,744.88`, `MAPE = 20.91%`, `R² = 0.6903`
  - Combined MAE: `1,222,796.43 VND/day`
- **Kaggle Submission:** `datathon-competition/datathon-2026-round-1/submission.csv` (`548` rows, `2023-01-01` → `2024-07-01`, exact Date order, 0 NaNs, all positive).
- **Hygiene Check:** `check_holdout_hygiene.py --stage post-test` -> verified below.
- **Open Risks / Notes:** No refitting, retuning, or threshold changes performed after viewing holdout output.

## Gate 5 — Reporting, Visuals, Verification & Release (2026-12-20)
- **Completed Skills:** `show-me` (Mermaid architecture + annotated tree), `present-analysis`, `verification-before-completion`, `release-prep`
- **Artifacts Updated:** `README.md`, `datathon-competition/datathon-2026-round-1/README.md`, `paper.tex`, `paper.pdf`, `K-ATM_report.pdf` (3 pages, NeurIPS 2025, `<= 4` limit), `report_data.json`, `part3_report.ipynb`, `run_all.sh`, `run_all.ps1`, `tests/test_pipeline_hygiene.py`, `spec_checklist.md`.
- **Verification:** `9/9` unit tests OK (including exact report-to-JSON consistency, zero stale Oracle/86,946 text, `submission.csv` 548-row check, and PDF `<= 4` pages); `check_holdout_hygiene.py --stage final` verified below.
- **Release Target:** Push clean linear history (`4437736` → `91f62d5` → `ac3a170` → `aef500e` → `f473f8f` → `docs`) to `origin/main` (`https://github.com/Henryy2510/datathon`).
