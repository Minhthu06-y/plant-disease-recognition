# Đánh giá Độ bền vững, Kiểm thử Ngoài miền & Nghiên cứu Ablation (Mục 2.5)

> Báo cáo tổng hợp kết quả thực nghiệm Mục 2.5 (25 điểm) chạy từ notebook [07_robustness_ablation.ipynb](../notebooks/07_robustness_ablation.ipynb) (inference-only trên GPU T4 Colab, không huấn luyện lại).

## 1. Thiết lập thực nghiệm

- **3 mô hình đại diện ứng với 3 kiến trúc chốt báo cáo** (từ lộ trình 6 phiên bản trong [`model/so-sanh.md`](../model/so-sanh.md), nạp trọng số gốc `strict=True` từ `model/outputs/`):
  1. `#1 VGG-CNN (PV Raw)` — `26.09M` tham số (`99.53 MB`), `norm="imagenet"`, huấn luyện trên `data_splits_raw.zip`.
  2. `#5 VGG-CNN-SE (Mixed v3)` — `4.88M` tham số (`18.68 MB`), `norm="mixed_v3"`, huấn luyện trên `data_splits_mixed_v3.zip`.
  3. **`#6 EfficientNet-B0 TL (Mixed v3)`** — `4.34M` tham số (`16.85 MB`), `norm="imagenet"`, huấn luyện trên `data_splits_mixed_v3.zip` (**mô hình chốt cuối**, Single-view) — kèm phiên bản ablation **`#6 + 3-view TTA`**.
- **2 tập kiểm thử chuẩn** (từ `data_splits_mixed_v3.zip`):
  - `test_plantvillage`: **3.094 ảnh**, 15 lớp (ảnh phòng thí nghiệm sạch, dùng cho Exp 1 & Exp 3).
  - `test_outdoor`: **462 ảnh**, 13 lớp = **118** ảnh `plantdoc__` (12 lớp) + **344** ảnh `plantwild__` (13 lớp), ánh xạ về hệ 15 lớp chuẩn.
- **Chỉ số chính:** Macro-F1 (%), Accuracy (%), Retention % (= Mean Corrupted Macro-F1 / Clean Macro-F1 × 100%).

---

## 2. Thí nghiệm 1 — Độ bền vững trước 5 nhóm biến dạng (`test_plantvillage`, 3.094 ảnh)

5 nhóm biến dạng gồm 11 mức + `Clean`: `Brightness` (`0.6×`, `1.4×`), `Gaussian Noise` (`σ=15`, `σ=35`), `Gaussian Blur` (`k=5`, `k=9`), `Rotation` (`25°`, `45°`), `Resolution/JPEG` (`112→224`, `64→224`, `JPEG q=20`).

| Mô hình | Clean | Brightness | Gaussian Noise | Gaussian Blur | Rotation | Resolution/JPEG | Mean Corrupted | Retention % |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `#1 VGG-CNN (PV Raw)` | 96.04% | 90.45% | **43.75%** | 58.33% | 92.72% | 70.05% | 70.97% | 73.89% |
| `#5 VGG-CNN-SE (Mixed v3)` | 97.37% | 92.32% | 18.50% | 57.28% | 98.11% | 71.10% | 67.80% | 69.63% |
| **`#6 EfficientNet-B0 TL (Mixed v3)`** | 99.28% | 98.54% | 19.51% | 83.48% | 98.79% | 87.83% | 78.56% | 79.13% |
| `#6 EfficientNet-B0 TL (v3+TTA)` *(Ablation)* | **99.51%** | **98.86%** | 20.40% | **84.86%** | **98.99%** | **88.98%** | **79.38%** | **79.77%** |

### Nhận xét trọng tâm
- **`#6 EfficientNet-B0 TL` dẫn đầu vượt trội ở 4/5 nhóm biến dạng** dù nhẹ nhất (`4.34M` params): đạt Mean Corrupted Macro-F1 **78.56%** (giữ **79.13%** hiệu năng sạch; tăng lên **79.38% / 79.77%** nếu bật TTA). Gần như bất biến trước thay đổi độ sáng (**98.54%**) và xoay góc lớn (**98.79%**), vượt xa 2 mô hình train từ đầu ở `Blur` (**83.48%** vs `58.33%`/`57.28%`) và `Resolution/JPEG` (**87.83%** vs `70.05%`/`71.10%`; riêng ảnh nén mạnh `JPEG q=20` vẫn giữ tới **94.04%**, `64→224` đạt **73.77%** so với `47.08%` và `39.90%`).
- **Phát hiện điểm yếu quan trọng — Nhiễu Gaussian tần số cao:** Ở nhiễu `σ=15` và `σ=35`, cả `EfficientNet-B0 TL` (`36.29%` / `2.72%`) lẫn `VGG-CNN-SE` (`34.42%` / `2.58%`) đều tụt sâu hơn mạng nông `#1 VGG-CNN Raw` (`67.99%` / `19.51%`). Nguyên nhân: pipeline augmentation khi huấn luyện chưa bổ sung nhiễu Gaussian cộng thêm và đặc trưng tầng sâu nhạy với biến đổi kết cấu (*texture*) tần số cao. **Hướng cải thiện:** bổ sung nhẹ `GaussianNoise (σ ∈ [5, 20])` lúc train hoặc kiểm soát khử nhiễu thích nghi cho ảnh camera thiếu sáng.
- **Phân tích theo lớp của `#6 EfficientNet-B0 TL (Mixed v3)`** (`robustness_per_class_effnet_b0_v3.csv`):
  - **3 lớp bền vững nhất:** `Pepper__bell___healthy` (**87.60%**), `Pepper__bell___Bacterial_spot` (**85.86%**), `Potato___Early_blight` (**85.20%**).
  - **3 lớp nhạy cảm nhất:** `Tomato__Target_Spot` (**64.21%** — tụt mạnh khi blur `k=9` còn `33.86%` và res `64→224` còn `42.96%`), `Tomato_Early_blight` (**73.57%**), `Potato___healthy` (**73.92%**).

---

## 3. Thí nghiệm 2 — Đánh giá vượt miền ngoài thực địa (`test_outdoor`, 462 ảnh, 13 lớp)

| Mô hình | Outdoor Combined (462 ảnh, 13 lớp) | PlantDoc (118 ảnh, 12 lớp) | PlantWild (344 ảnh, 13 lớp) |
| --- | ---: | ---: | ---: |
| `#1 VGG-CNN (PV Raw)` | 15.58% Acc / 10.91% F1 | 23.73% Acc / 19.19% F1 | 12.79% Acc / 7.81% F1 |
| `#5 VGG-CNN-SE (Mixed v3)` | 53.25% Acc / 53.47% F1 | 55.08% Acc / 56.53% F1 | 52.62% Acc / 51.14% F1 |
| **`#6 EfficientNet-B0 TL (Mixed v3)`** | **60.39% Acc / 60.12% F1** | **61.02% Acc / 58.89% F1** | **60.17% Acc / 58.51% F1** |
| `#6 EfficientNet-B0 TL (v3+TTA)` *(Ablation)* | 61.04% Acc / 60.32% F1 | 61.02% Acc / 59.48% F1 | 61.05% Acc / 59.03% F1 |

- **Kết luận:** Trên cùng tập `test_outdoor` (462 ảnh, 13 lớp), hiệu năng ngoài thực địa tăng **5,5× Macro-F1** so với baseline `#1` (`10.91% → 60.12%`, **`+49.21 pp`**):
  - Bước nhảy từ **`#1 → #5`** (`+42.56 pp`, `10.91% → 53.47%`) khẳng định vai trò quyết định của dữ liệu đa miền `Mixed v3` + kiến trúc `SE-Block + GAP`.
  - Bước nhảy từ **`#5 → #6`** (`+6.65 pp`, `53.47% → 60.12%`) tách bạch rõ đóng góp của **Transfer Learning `EfficientNet-B0` + Fine-Tuning 2 giai đoạn + `Val Balanced F1`**.

---

## 4. Thí nghiệm 3 — Nghiên cứu Ablation tại thời điểm suy luận

### 4a. TTA Ablation (`Single-view` vs `3-view TTA` trên `#6 EfficientNet-B0 TL`)

| Benchmark | Single-view F1 | 3-view TTA F1 | Δ (pp) |
| --- | ---: | ---: | ---: |
| PV Clean (3.094) | 99.28% | **99.51%** | **+0.24** |
| PV Mean Corrupted (11) | 78.56% | **79.38%** | **+0.82** |
| PV Severe (4 worst) | 62.01% | **63.21%** | **+1.20** |
| Outdoor Combined (462) | 60.12% | **60.32%** | **+0.21** |
| PlantDoc (118) | 58.89% | **59.48%** | **+0.59** |
| PlantWild (344) | 58.51% | **59.03%** | **+0.52** |

→ `3-view TTA` tăng dương nhẹ trên cả **6/6 benchmark** (rõ nhất ở ảnh nhiễu nặng `+1.20 pp`), nhưng trên tập thực địa `test_outdoor` chỉ tăng **`+0.21 pp`** (`60.12% → 60.32%`) trong khi chi phí suy luận tăng **gấp 3×**. Điều này **khẳng định quyết định chốt `#6 EfficientNet-B0 TL` ở chế độ Single-view (`83.53 FPS`)** là cân bằng tối ưu giữa độ chính xác và tốc độ triển khai.

### 4b. Preprocessing Filter Ablation (`#6 EfficientNet-B0 TL`, Single-view)

| Bộ lọc áp thêm lúc suy luận | PV Macro-F1 | Δ PV (pp) | Outdoor Macro-F1 | Δ Outdoor (pp) |
| --- | ---: | ---: | ---: | ---: |
| **Baseline (`preprocess_image_v2`)** | **99.28%** | **0.00** | **60.12%** | **0.00** |
| `+ Gaussian (k=5)` | 94.73% | -4.55 | 57.74% | -2.38 |
| `+ Hist. Eq.` | 90.13% | -9.15 | 54.45% | -5.67 |
| `+ CLAHE (clip=2.0)` | 89.77% | -9.50 | 54.16% | -5.96 |
| `+ Median (k=5)` | 81.99% | -17.29 | 46.90% | -13.21 |

→ Áp thêm bất kỳ bộ lọc cổ điển mạnh nào lên trên `preprocess_image_v2` đều làm **giảm Macro-F1 trên cả 2 miền** (`-4.55` đến `-17.29 pp` trên PV; `-2.38` đến `-13.21 pp` trên Outdoor), khẳng định thực nghiệm tính tối ưu của tổ hợp `Bilateral(5,15,15) → UnsharpMask(1.0,0.35) → Resize(INTER_AREA)`.

---

## 5. Danh mục file kết quả đã lưu trong repo

| Loại | File | Mục đích |
| --- | --- | --- |
| Hình | [`corruption_examples.png`](../results/figures/robustness/corruption_examples.png) | Minh họa 12 điều kiện (Clean + 5 nhóm biến dạng) trên 1 lá bệnh |
| Hình | [`robustness_comparison_overall.png`](../results/figures/robustness/robustness_comparison_overall.png) | So sánh Macro-F1 theo nhóm và quỹ đạo suy giảm qua 12 mức |
| Hình | [`robustness_per_class_heatmap.png`](../results/figures/robustness/robustness_per_class_heatmap.png) | Heatmap F1 từng lớp của `#6 EfficientNet-B0 TL` (xếp tăng dần theo độ bền vững) |
| Hình | [`external_outdoor_comparison.png`](../results/figures/robustness/external_outdoor_comparison.png) | So sánh Macro-F1 ngoài miền (`Outdoor`, `PlantDoc`, `PlantWild`) |
| Hình | [`preprocessing_ablation.png`](../results/figures/robustness/preprocessing_ablation.png) | So sánh tác động của bộ lọc cổ điển lúc suy luận |
| Số liệu | [`robustness_overall.csv`](../results/metrics/robustness/robustness_overall.csv) | Kết quả chi tiết 4 cấu hình × 12 điều kiện |
| Số liệu | [`robustness_group_summary.csv`](../results/metrics/robustness/robustness_group_summary.csv) | Bảng tổng hợp theo nhóm biến dạng & Retention % |
| Số liệu | [`robustness_per_class_effnet_b0_v3.csv`](../results/metrics/robustness/robustness_per_class_effnet_b0_v3.csv) | F1 từng lớp × 12 điều kiện của `#6 EfficientNet-B0 TL` |
| Số liệu | [`external_outdoor_comparison.csv`](../results/metrics/robustness/external_outdoor_comparison.csv) | Chỉ số đầy đủ (`Acc`, `Macro P/R/F1`, `Weighted F1`) trên `test_outdoor` |
| Số liệu | [`tta_ablation_summary.csv`](../results/metrics/robustness/tta_ablation_summary.csv) | So sánh `Single-view` vs `3-view TTA` |
| Số liệu | [`preprocessing_ablation.csv`](../results/metrics/robustness/preprocessing_ablation.csv) | So sánh `preprocess_image_v2` với 4 bộ lọc cổ điển lúc suy luận |
