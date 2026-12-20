# [K-ATM] — Datathon 2026 Round 1 (Artifacts & Report)

Thư mục này chứa 14 file CSV dữ liệu gốc, báo cáo LaTeX/PDF (`paper.tex`, `K-ATM_report.pdf`), file dự báo cuối (`submission.csv`, 548 ngày `2023-01-01 → 2024-07-01`), cùng hai notebook `baseline.ipynb` (fit `<= 2020`, validate `2021`) và `part3_report.ipynb` (SHAP, Feature Importance, Walk-Forward CV & Holdout `2022`).

Xem hướng dẫn đầy đủ, kiến trúc pipeline, kiểm định anti-leakage và cách tái lập tại [README.md gốc](../../README.md).

## Tóm tắt kết quả đã kiểm chứng

### Phần 2 — Business Insights (Đã lọc `59,462` đơn `cancelled` / `9.19%`)
- **Descriptive (`part2.1.png`):** Tháng có GM% thấp nhất trên `sales.csv`: `2021-08` (`-40.09%`).
- **Diagnostic (`part2.2.png`, `part2.3.png`):** Chương trình 2 năm/lần **Urban Blowout** kéo tụt biên lợi nhuận Streetwear; tồn kho thực xả âm `42/42` quý.
- **Predictive (`part2.4.png`):** Mô hình OLS thực nghiệm (`R² = 0.9767`, `odd_q3 = -22.95 pp`) dự báo `Q3-2023 = -10.63%` (`95% PI: [-13.82%, -7.44%]`).
- **Prescriptive (`part2.5.png`):** Safe Stock `1.0x` + Floor Margin (COGS gia quyền cùng kỳ) giải phóng **`185,794,312 VND`** tại `Q4-2022` (TB `142,599,916 VND`/quý) và cứu `37,166,457 VND` (`Q3-2019`) / `36,546,442 VND` (`Q3-2021`).

### Phần 3 — Single-Pass Locked Holdout 2022 (`lgbm_mult_mae_coupled`, SHA-256 `57feb08f...`)
| Chỉ số | Revenue | COGS | Kết hợp |
|---|---:|---:|---:|
| **MAE (VND/ngày)** | **629,666.57** | **593,129.86** | **1,222,796.43** |
| **RMSE (VND/ngày)** | 869,531.70 | 811,744.88 | — |
| **MAPE (%)** | 19.86% | 20.91% | — |
| **R²** | **0.7301** | **0.6903** | — |

## Chạy nhanh từ thư mục gốc
```bash
uv sync
./run_all.sh --with-test
xelatex paper.tex && xelatex paper.tex
```
