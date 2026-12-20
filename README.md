# [K-ATM] — Datathon 2026 Round 1: E-Commerce Analytics & Leak-Free Sales Forecasting

## Tổng quan
Dự án phân tích hiệu quả kinh doanh 10 năm (`2012–2022`) của một doanh nghiệp thương mại điện tử thời trang (14 bảng CSV, `646,945` đơn hàng), phát hiện chu kỳ khuyến mãi 2 năm **Urban Blowout** gây lỗ biên lợi nhuận trên danh mục **Streetwear**, và xây dựng pipeline dự báo `Revenue` & `COGS` hàng ngày **548 ngày** (`2023-01-01 → 2024-07-01`) **không rò rỉ dữ liệu** (zero data leakage), tách bạch hoàn toàn `DEV` (`2012–2021`) và `Locked TEST` (`2022`), kèm pre-registration `frozen_protocol.json` (SHA-256) và kiểm định tự động `8/8` unit tests.

### Kết quả chính (Single-Pass Locked Holdout 2022, 365 ngày)
| Chỉ số | Revenue | COGS | Kết hợp (`Rev + COGS`) |
|---|---:|---:|---:|
| **MAE (VND/ngày)** | **629,666.57** | **593,129.86** | **1,222,796.43** |
| **RMSE (VND/ngày)** | 869,531.70 | 811,744.88 | — |
| **MAPE (%)** | 19.86% | 20.91% | — |
| **R²** | **0.7301** | **0.6903** | — |

> *Ghi chú tính trung thực:* Tất cả siêu tham số, đặc trưng và mô hình champion (`lgbm_mult_mae_coupled`) được chốt và commit tại `frozen_protocol.json` (`aef500e`, SHA-256 `57feb08f0315d730651f11f18222f11ca02d87cb8d740f9fa71a9e19d8801ca3`) **trước** lần đánh giá duy nhất trên holdout `2022` (`f473f8f`). Không refit, không tune lại sau khi xem điểm `2022`.

---

## Kiến trúc Pipeline

```mermaid
flowchart LR
    A["14 Canonical CSVs\n(2012-07-04 to 2022-12-31)"] --> B["src/prepare_splits.py\nSHA-256 Manifest"]
    B --> C["work/gold_dev.csv\nDEV (2012-2021, 3,468 rows)"]
    B --> D["work/gold_test_locked.csv\nLocked TEST (2022, 365 rows)"]
    C --> E["src/eda_dev.py\n5-Part DEV EDA"]
    C --> F["src/features.py\n37 Leak-Free Features\n(min lag >= 730d)"]
    F --> G["src/dev_pipeline.py\nWalk-Forward CV + SHAP"]
    G --> H["frozen_protocol.json\nSHA-256 Lock (v2.0)"]
    H --> I["src/eval_test_once.py\n--evaluate-test (1 pass)"]
    D --> I
    I --> J["outputs/tables/test_results.json\n& holdout_validation.png"]
    I --> K["submission.csv\n(548 days, 2023-01-01..2024-07-01)"]
```

---

## Cấu trúc thư mục

```text
datathon/
├── src/
│   ├── config.py                # Hằng số đường dẫn, split DEV/TEST, danh sách forbidden features
│   ├── prepare_splits.py        # Tách cứng gold_dev.csv & gold_test_locked.csv + SHA-256 manifest
│   ├── eda_dev.py               # 5-part EDA chỉ trên DEV (assert max_date <= 2021-12-31)
│   ├── features.py              # 37 đặc trưng an toàn (calendar, month-end/payday, Fourier, promo, lag >= 730d)
│   ├── models.py                # LevelNormalizedRegressor + CoupledForecastModel + softmax OOF ensemble
│   ├── part2_analytics.py       # Phân tích Part 2 sạch (lọc đơn hủy, OLS thực nghiệm, COGS cùng kỳ)
│   ├── dev_pipeline.py          # Walk-Forward CV, SHAP/FI, xuất frozen_protocol.json (chỉ đọc DEV)
│   ├── eval_test_once.py        # Đánh giá single-pass holdout 2022 & xuất submission.csv
│   └── benchmark_scaling.py     # Benchmark thời gian & peak RSS memory (1x/2x/4x)
├── tests/
│   └── test_pipeline_hygiene.py # Anti-leakage (<1e-12), coupling coherence, consistency & PDF checks
├── outputs/tables/
│   ├── data_manifest.json       # SHA-256 của 14 file CSV gốc
│   ├── part2_metrics.json       # Số liệu Part 2 đã kiểm chứng
│   ├── cv_model_comparison.csv  # Bảng so sánh Walk-Forward CV trên DEV
│   ├── cv_fold_details.csv      # Chi tiết từng fold (2018-2021)
│   ├── benchmark_scaling.csv    # Benchmark scaling (wall-clock & peak RSS)
│   ├── frozen_protocol.json     # Giao thức v2.0 khóa trước khi chấm test
│   └── test_results.json        # Kết quả single-pass holdout 2022 (1 commit duy nhất)
├── datathon-competition/
│   ├── part1.ipynb              # Giải 10 câu MCQ (Q9 = Size S: 5.65%)
│   ├── part2.ipynb              # Phân tích kinh doanh 4 cấp độ (đã lọc đơn cancelled)
│   ├── part3.ipynb              # Tổng hợp DEV Walk-Forward CV & protocol đã khóa
│   └── datathon-2026-round-1/
│       ├── baseline.ipynb       # Baseline mùa vụ-xu hướng sạch (fit <= 2020, val 2021)
│       ├── part3_report.ipynb   # SHAP, Feature Importance, CV & Holdout 2022
│       ├── paper.tex            # Source LaTeX (NeurIPS 2025, <= 4 trang)
│       ├── K-ATM_report.pdf     # Báo cáo PDF đã compile
│       ├── submission.csv       # Dự báo 548 ngày (2023-01-01 → 2024-07-01)
│       └── *.png / *.csv / report_data.json
├── spec_checklist.md            # Đối chiếu yêu cầu đề thi & hạng mục khắc phục audit
├── GLOSSARY.md                  # Định nghĩa chỉ số, quy tắc reconciliation & split contract
├── data_quality_report.md       # Báo cáo chất lượng dữ liệu & 5-part EDA (DEV-only)
├── handover_notes.md            # Nhật ký stage-gate (Gate 0 → Gate 5)
├── run_all.sh / run_all.ps1     # Script tái lập đa nền tảng (Linux/macOS & Windows)
└── pyproject.toml / uv.lock     # Quản lý môi trường Python 3.11+
```

---

## Business Insights (Phần 2 — Đã lọc đơn `cancelled`)

- **Đối chiếu kế toán (`Reconciliation`):** `sales.csv` khớp `sum(quantity * unit_price)` của **toàn bộ** đơn hàng (sai lệch `0.00 VND`), bao gồm `59,462` đơn hủy (`9.19%`). Toàn bộ phân tích P&L ở Phần 2 lọc `order_status != 'cancelled'` (chênh lệch doanh thu so với `sales.csv`: `9.23%`).
- **Descriptive (`part2.1.png`):** Gross Margin chạm đáy vào mỗi tháng 8 năm lẻ; sâu nhất là **`2021-08` (`-40.09%`)**.
- **Diagnostic (`part2.2.png`, `part2.3.png`):** Khuyến mãi 2 năm/lần **Urban Blowout** (giảm cố định `50k/sp` Streetwear, `30/07–02/09` năm lẻ) bào mòn biên lợi nhuận, trong khi lượng tồn thực xả Streetwear (`units_sold - units_received`) âm **`42 / 42` quý**.
- **Predictive (`part2.4.png` — OLS thực nghiệm, không ép số):** Hồi quy `GM% ~ t + Q2 + Q3 + Q4 + (odd_year & Q3)` trên Streetwear `2013–2022` (non-cancelled) đạt **`R² = 0.9767`**, `RMSE = 1.26%`, hệ số `odd_q3 = -22.95 pp`, dự báo **`Q3-2023 = -10.63%`** (`95% PI: [-13.82%, -7.44%]`) và `Q4-2023 = 10.30%`.
- **Prescriptive (`part2.5.png` — COGS gia quyền cùng kỳ):** Áp dụng `Safe Stock 1.0x` + `Floor Margin` (`2019Q1–2022Q4`) giúp giải phóng **`185,794,312 VND`** vốn lưu đọng tại **`Q4-2022`** (TB **`142,599,916 VND`/quý**) và cứu **`37,166,457 VND`** (`Q3-2019`) / **`36,546,442 VND`** (`Q3-2021`).

---

## Phương pháp & Kết quả Forecasting (Phần 3)

### Chẩn đoán từ `DEV` EDA & Thiết kế mô hình v2.0
1. **Structural break (01/2019):** Doanh thu TB ngày giảm vĩnh viễn **`-41.8%`** (`5.07M → 2.95M VND/ngày`). Mô hình dùng kiến trúc nhân tính **`LevelNormalizedRegressor`**: chuẩn hóa mục tiêu `y / train_year_mean`, học trên `36` đặc trưng không phụ thuộc `year`, và neo mức ở năm hoàn chỉnh gần nhất của tập train.
2. **Horizon-safe features (`37` cột, `min lag >= 730 ngày`):** Lịch + **9 đặc trưng cuối tháng/payday** (`days_to_month_end`, `dom_sin/cos`, `is_payday_window` — căn chỉnh đỉnh doanh thu `1.74×` tại `days_to_month_end == 1`), Fourier harmonics, lịch khuyến mãi định kỳ (`Urban Blowout`, `Rural Special`, ...), và 2 lag tỷ lệ trượt 2 năm (`*_lag_2y_roll28_ratio`).
3. **Coupled COGS Ratio (`CoupledForecastModel`):** $\widehat{\text{COGS}} = \widehat{\text{Revenue}} \times \text{clip}(\widehat{\text{COGS}/\text{Revenue}}, 0.2, 2.0)$, loại bỏ sai lệch anchor năm chẵn/lẻ giữa Revenue và COGS.

### Bảng so sánh `DEV` Walk-Forward CV (2018–2021, hoàn toàn Out-of-Sample)
| Model | 4-Fold Rev MAE | 4-Fold Rev R² | 4-Fold Comb MAE | Post-Shift (2020–21) Rev MAE / R² | Post-Shift COGS MAE / R² | Post-Shift Comb MAE |
|---|---:|---:|---:|---:|---:|---:|
| **`lgbm_mult_mae_coupled` (Champion)** | **943,220** | **0.6669** | **1,772,569** | **535,613 / 0.7915** | **465,133 / 0.7836** | **1,000,746** |
| `oof_convex_ensemble` | 943,069 | 0.6674 | 1,772,176 | 537,094 / 0.7902 | 466,395 / 0.7827 | 1,003,489 |
| `rf_mult_coupled` | 999,970 | 0.6264 | 1,875,300 | 542,303 / 0.7879 | 470,730 / 0.7775 | 1,013,033 |
| `xgb_mult_mae_coupled` | 945,868 | 0.6657 | 1,778,155 | 545,237 / 0.7829 | 474,331 / 0.7758 | 1,019,567 |
| `lgbm_mult_mae_uncoupled` (ablation) | 943,220 | 0.6669 | 1,742,545 | 535,613 / 0.7915 | 492,039 / 0.7602 | 1,027,652 |
| `cb_mult_mae_coupled` | 962,164 | 0.6558 | 1,806,320 | 559,759 / 0.7741 | 489,988 / 0.7649 | 1,049,747 |
| `seasonal_trend_baseline` | 1,125,080 | 0.5346 | 2,046,627 | 566,185 / 0.7678 | 496,844 / 0.7569 | 1,063,028 |
| `seasonal_flat_last_year` | 1,101,396 | 0.5642 | 1,998,838 | 598,255 / 0.7583 | 505,591 / 0.7548 | 1,103,846 |
| `ridge_mult_coupled` | 1,157,840 | 0.5053 | 2,159,940 | 704,238 / 0.6360 | 597,318 / 0.6433 | 1,301,556 |

- **Ablation coupling:** Coupling giảm Post-Shift COGS MAE **`-26,906 VND/ngày`** (`COGS R²: 0.7602 → 0.7836`).
- **Explainability (SHAP Top Drivers, `DEV`):** `doy_cos_1` (`17.67%`), `dayofyear` (`8.92%`), `dom_sin_1` (`6.91%`), `doy_sin_1` (`6.06%`), `dom_cos_1` (`5.84%`), `rev_lag_2y_roll28_ratio` (`5.80%`), `days_to_month_end` (`4.37%`). Nhóm đặc trưng cuối tháng/payday đóng góp **`17.12%`** tổng `|SHAP|`.
- **Single-Pass Holdout `2022` vs `DEV` Post-Shift:** MAPE thực tế trên `2022` là **`19.86%`** (Revenue) và **`20.91%`** (COGS), nhất quán với `DEV` CV (`2020–2021`). MAE tuyệt đối cao hơn (`629,667` vs `535,613`) chủ yếu do doanh thu TB ngày năm `2022` phục hồi `+12.1%` (`2.86M → 3.20M VND/ngày`) trong khi mô hình neo trung thực vào mức năm `2021`.

### Scaling Benchmark (Linux, warm OS cache)
| Scale | Rows | Features | Feature Time (s) | Fit Time (s) | Peak RSS (MB) |
|---|---:|---:|---:|---:|---:|
| `1x` | 3,468 | 37 | 0.080 | 0.461 | 253.6 |
| `2x` | 6,936 | 37 | 0.043 | 0.449 | 264.0 |
| `4x` | 13,872 | 37 | 0.124 | 0.708 | 281.8 |

---

## Hướng dẫn tái lập (Reproducibility)

```bash
# 1. Cài đặt môi trường
uv sync

# 2. Chạy toàn bộ pipeline DEV-only + unit tests
./run_all.sh          # Linux/macOS
# .\run_all.ps1       # Windows PowerShell

# 3. Chạy single-pass holdout evaluation + xuất submission.csv (opt-in)
./run_all.sh --with-test

# 4. Compile báo cáo LaTeX (tùy chọn)
cd datathon-competition/datathon-2026-round-1
xelatex paper.tex && xelatex paper.tex
```

### Kiểm định tự động
- Anti-leakage, invariance (`< 1e-12`), coupling coherence & consistency tests:
  ```bash
  MPLCONFIGDIR=/tmp/matplotlib .venv/bin/python -m unittest discover -s tests -v
  ```
- Holdout hygiene & pre-registration audit:
  ```bash
  python3 ~/.gemini/config/skills/data-ml-workflow/scripts/check_holdout_hygiene.py --repo . --stage final
  ```
