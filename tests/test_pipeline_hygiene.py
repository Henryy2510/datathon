"""TDD anti-leakage, parity, accounting, and hygiene tests (stdlib unittest)."""
from __future__ import annotations

import json
import re
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import (
    DATA_DIR,
    DEV_END,
    DEV_GOLD_PATH,
    FORBIDDEN_FEATURES,
    MIN_SAFE_LAG_DAYS,
    REPO_ROOT,
)


class TestPipelineHygiene(unittest.TestCase):
    def test_dev_pipeline_has_no_test_read(self) -> None:
        self.assertEqual(DEV_END, "2021-12-31")
        dev_path = REPO_ROOT / "src" / "dev_pipeline.py"
        self.assertTrue(dev_path.exists(), "src/dev_pipeline.py must exist")
        src_text = dev_path.read_text(encoding="utf-8")
        self.assertNotIn("gold_test_locked", src_text)
        self.assertNotIn("LOCKED_TEST_GOLD_PATH", src_text)
        self.assertNotIn("test_results", src_text)
        self.assertNotIn("sample_submission", src_text)

    def test_no_oracle_or_remap_in_src(self) -> None:
        src_dir = REPO_ROOT / "src"
        py_files = sorted(src_dir.glob("*.py"))
        self.assertGreater(len(py_files), 0)
        for pf in py_files:
            text = pf.read_text(encoding="utf-8")
            self.assertNotIn("remap_year", text, f"Found forbidden remap_year in {pf.name}")
            self.assertIsNone(
                re.search(r"\boracle\b", text, re.IGNORECASE),
                f"Found forbidden Oracle reference in {pf.name}",
            )

    def test_forbidden_features_excluded(self) -> None:
        from src.features import FEATURE_COLUMNS

        overlap = set(FEATURE_COLUMNS).intersection(FORBIDDEN_FEATURES)
        self.assertEqual(overlap, set(), f"Forbidden features present: {overlap}")

        # Verify every lag feature has lookback >= MIN_SAFE_LAG_DAYS (730d >= 548d horizon)
        for col in FEATURE_COLUMNS:
            if "lag" in col:
                m_years = re.search(r"lag_(\d+)y", col)
                m_days = re.search(r"lag_(\d+)d", col)
                if m_years:
                    self.assertGreaterEqual(int(m_years.group(1)) * 365, MIN_SAFE_LAG_DAYS)
                elif m_days:
                    self.assertGreaterEqual(int(m_days.group(1)), MIN_SAFE_LAG_DAYS)
                else:
                    self.fail(f"Unrecognized lag column naming: {col}")

    def test_feature_truncation_invariance(self) -> None:
        from src.features import FEATURE_COLUMNS, make_features

        dev = pd.read_csv(DEV_GOLD_PATH, parse_dates=["Date"]).sort_values("Date").reset_index(drop=True)
        trunc_cutoff = pd.Timestamp("2020-12-31")
        dev_trunc = dev[dev["Date"] <= trunc_cutoff].copy()

        # Pass strict history cutoff matching the frame end
        f_full = make_features(dev, dev, history_cutoff_date=DEV_END)
        f_trunc = make_features(dev_trunc, dev_trunc, history_cutoff_date="2020-12-31")

        # Align on overlapping dates <= 2020-12-31
        f_full_ov = f_full[f_full["Date"] <= trunc_cutoff].reset_index(drop=True)
        f_trunc_ov = f_trunc.reset_index(drop=True)

        pd.testing.assert_series_equal(f_full_ov["Date"], f_trunc_ov["Date"])
        for col in FEATURE_COLUMNS:
            a = f_full_ov[col].to_numpy(dtype=float)
            b = f_trunc_ov[col].to_numpy(dtype=float)
            nan_mask_a = np.isnan(a)
            nan_mask_b = np.isnan(b)
            self.assertTrue(
                np.array_equal(nan_mask_a, nan_mask_b),
                f"NaN pattern mismatch for {col}",
            )
            valid = ~nan_mask_a
            if valid.any():
                max_diff = float(np.max(np.abs(a[valid] - b[valid])))
                self.assertLess(max_diff, 1e-12, f"Truncation invariance violated on {col}: {max_diff}")

    def test_test_corruption_invariance(self) -> None:
        from src.features import FEATURE_COLUMNS, make_features
        from src.models import build_model_registry, compute_recency_weights

        sales = pd.read_csv(DATA_DIR / "sales.csv", parse_dates=["Date"]).sort_values("Date").reset_index(drop=True)
        corrupted = sales.copy()
        mask_2022 = corrupted["Date"] >= pd.Timestamp("2022-01-01")
        corrupted.loc[mask_2022, ["Revenue", "COGS"]] *= 1000.0

        dev_clean = sales[sales["Date"] <= pd.Timestamp(DEV_END)].copy()
        dev_corrupt = corrupted[corrupted["Date"] <= pd.Timestamp(DEV_END)].copy()

        X_clean = make_features(dev_clean, dev_clean, history_cutoff_date=DEV_END)
        X_corrupt = make_features(dev_corrupt, dev_corrupt, history_cutoff_date=DEV_END)

        # Ensure passing un-cutoff future history raises AssertionError
        with self.assertRaises(AssertionError):
            make_features(dev_clean, sales, history_cutoff_date=DEV_END)

        # Features must be strictly identical
        for col in FEATURE_COLUMNS:
            np.testing.assert_allclose(
                X_clean[col].to_numpy(dtype=float),
                X_corrupt[col].to_numpy(dtype=float),
                rtol=0.0,
                atol=1e-12,
                equal_nan=True,
            )

        # Model predictions on a synthetic 2021 fold must be identical
        tr_mask = X_clean["Date"] <= pd.Timestamp("2020-12-31")
        va_mask = X_clean["Date"] >= pd.Timestamp("2021-01-01")
        sw = compute_recency_weights(X_clean.loc[tr_mask, "Date"], "2020-12-31", half_life_years=2.0)

        reg1 = build_model_registry(random_state=42)
        reg2 = build_model_registry(random_state=42)
        m1 = reg1["ridge_mult"]()
        m2 = reg2["ridge_mult"]()
        m1.fit(X_clean.loc[tr_mask, FEATURE_COLUMNS], X_clean.loc[tr_mask, "Revenue"], sample_weight=sw)
        m2.fit(X_corrupt.loc[tr_mask, FEATURE_COLUMNS], X_corrupt.loc[tr_mask, "Revenue"], sample_weight=sw)

        p1 = m1.predict(X_clean.loc[va_mask, FEATURE_COLUMNS])
        p2 = m2.predict(X_corrupt.loc[va_mask, FEATURE_COLUMNS])
        self.assertLess(float(np.max(np.abs(p1 - p2))), 1e-12)

    def test_part2_clean_accounting_and_empirical_forecast(self) -> None:
        from src.part2_analytics import compute_part2_results

        p2_path = REPO_ROOT / "src" / "part2_analytics.py"
        src_text = p2_path.read_text(encoding="utf-8")
        self.assertNotIn("pred_gm[-1] -= 25", src_text)
        self.assertIn("order_status", src_text)
        self.assertIn("cancelled", src_text)

        metrics = compute_part2_results()
        self.assertGreater(metrics["forecast_2023_model"]["r2"], 0.90)
        self.assertTrue(metrics["cancelled_orders_filtered"])
        self.assertTrue(metrics["contemporaneous_weighted_cogs"])
        # Confirm biennial Q3 2023 dip is strictly empirical and negative
        self.assertLess(metrics["forecast_2023_model"]["pred_gm_pct_2023q3"], 0.0)

    def test_part1_q9_return_rate(self) -> None:
        returns = pd.read_csv(DATA_DIR / "returns.csv")
        order_items = pd.read_csv(DATA_DIR / "order_items.csv", low_memory=False)
        products = pd.read_csv(DATA_DIR / "products.csv")

        r_cnt = returns.merge(products[["product_id", "size"]], on="product_id").groupby("size").size()
        oi_cnt = order_items.merge(products[["product_id", "size"]], on="product_id").groupby("size").size()
        rate = (r_cnt / oi_cnt).sort_values(ascending=False)
        self.assertEqual(rate.idxmax(), "S")

    def test_coupled_cogs_ratio_coherence(self) -> None:
        from src.features import FEATURE_COLUMNS, make_features
        from src.models import build_forecast_registry

        sales = pd.read_csv(DATA_DIR / "sales.csv", parse_dates=["Date"]).sort_values("Date").reset_index(drop=True)
        corrupted = sales.copy()
        corrupted.loc[corrupted["Date"] >= pd.Timestamp("2022-01-01"), ["Revenue", "COGS"]] *= 1000.0

        dev_clean = sales[sales["Date"] <= pd.Timestamp(DEV_END)].copy()
        dev_corrupt = corrupted[corrupted["Date"] <= pd.Timestamp(DEV_END)].copy()
        Xc = make_features(dev_clean, dev_clean, history_cutoff_date=DEV_END)
        Xk = make_features(dev_corrupt, dev_corrupt, history_cutoff_date=DEV_END)

        tr_mask = Xc["Date"] <= pd.Timestamp("2020-12-31")
        va_mask = Xc["Date"] >= pd.Timestamp("2021-01-01")

        m1 = build_forecast_registry(42)["ridge_mult_coupled"]()
        m2 = build_forecast_registry(42)["ridge_mult_coupled"]()
        m1.fit(Xc.loc[tr_mask, FEATURE_COLUMNS], Xc.loc[tr_mask, "Revenue"].to_numpy(), Xc.loc[tr_mask, "COGS"].to_numpy())
        m2.fit(Xk.loc[tr_mask, FEATURE_COLUMNS], Xk.loc[tr_mask, "Revenue"].to_numpy(), Xk.loc[tr_mask, "COGS"].to_numpy())

        pr1, pc1 = m1.predict(Xc.loc[va_mask, FEATURE_COLUMNS])
        pr2, pc2 = m2.predict(Xk.loc[va_mask, FEATURE_COLUMNS])

        self.assertTrue(np.all(pr1 > 0) and np.all(pc1 > 0))
        ratio = pc1 / pr1
        self.assertTrue(np.all((ratio >= 0.2 - 1e-12) & (ratio <= 2.0 + 1e-12)))
        self.assertLess(float(np.max(np.abs(pr1 - pr2))), 1e-12)
        self.assertLess(float(np.max(np.abs(pc1 - pc2))), 1e-12)

    def test_deliverables_consistency_and_no_oracle_text(self) -> None:
        import shutil
        import subprocess

        banned = ["Per-Day Oracle", "86,946", "86.946", "0.9905", "0.9867", "pred_gm[-1] -= 25"]
        text_files = [
            REPO_ROOT / "README.md",
            DATA_DIR / "README.md",
            DATA_DIR / "paper.tex",
            REPO_ROOT / "datathon-competition" / "part2.ipynb",
            REPO_ROOT / "datathon-competition" / "part3.ipynb",
            DATA_DIR / "baseline.ipynb",
            DATA_DIR / "part3_report.ipynb",
        ]
        for tf in text_files:
            content = tf.read_text(encoding="utf-8")
            for b in banned:
                self.assertNotIn(b, content, f"Forbidden stale string '{b}' found in {tf.name}")

        tr = json.loads((REPO_ROOT / "outputs" / "tables" / "test_results.json").read_text(encoding="utf-8"))
        readme = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
        tex = (DATA_DIR / "paper.tex").read_text(encoding="utf-8")

        # Exact holdout numbers present in both README and paper.tex
        rev_mae_en = f"{tr['revenue']['MAE']:,.2f}"
        rev_mae_vi = rev_mae_en.replace(",", "X").replace(".", ",").replace("X", ".")
        comb_en = f"{tr['combined_MAE']:,.2f}"
        comb_vi = comb_en.replace(",", "X").replace(".", ",").replace("X", ".")
        r2_en = f"{tr['revenue']['R2']:.4f}"
        r2_vi = r2_en.replace(".", ",")

        self.assertIn(rev_mae_en, readme)
        self.assertIn(comb_en, readme)
        self.assertIn(r2_en, readme)
        self.assertIn(rev_mae_vi, tex)
        self.assertIn(comb_vi, tex)
        self.assertIn(r2_vi, tex)

        # Verify submission.csv integrity
        sub = pd.read_csv(DATA_DIR / "submission.csv")
        samp = pd.read_csv(DATA_DIR / "sample_submission.csv")
        self.assertEqual(len(sub), 548)
        self.assertTrue((sub["Date"] == samp["Date"]).all())
        self.assertEqual(int(sub.isna().sum().sum()), 0)
        self.assertTrue((sub["Revenue"] > 0).all() and (sub["COGS"] > 0).all())

        # Verify PDF exists and page count <= 4 (skip gracefully if pdfinfo unavailable)
        pdf_path = DATA_DIR / "K-ATM_report.pdf"
        self.assertTrue(pdf_path.exists())
        pdfinfo = shutil.which("pdfinfo")
        if pdfinfo is None:
            self.skipTest("pdfinfo not installed on host")
        out = subprocess.run(
            [pdfinfo, str(pdf_path)],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=True,
        )
        m = re.search(r"Pages:\s+(\d+)", out.stdout)
        self.assertIsNotNone(m)
        self.assertLessEqual(int(m.group(1)), 4)


if __name__ == "__main__":
    unittest.main()
