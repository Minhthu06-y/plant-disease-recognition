# Đánh giá Độ bền vững, Kiểm thử Ngoài miền & Nghiên cứu Ablation (Mục 2.5)

> Báo cáo tổng hợp kết quả thực nghiệm Mục 2.5 (25 điểm) chạy từ notebook [07_robustness_ablation.ipynb](../notebooks/07_robustness_ablation.ipynb) (inference-only trên GPU T4 Colab, không huấn luyện lại).

> Các bảng số hiện có của mục robustness được đo trên 01, 04 và 06 (single-view/TTA); 02, 03 và 05 chưa đo. Notebook 07 đã được mở rộng để chạy đủ sáu checkpoint, nhưng output cần được tạo lại trước khi điền các ô N/A.

## 1. Thiết lập thực nghiệm

- **3 mô hình đại diện chốt báo cáo** (nạp trọng số gốc `strict=True` từ `model/outputs/`):
  1. `#1 VGG-CNN (PV Raw)` — `26.09M` tham số, `norm="imagenet"`, huấn luyện trên `data_splits_raw.zip`.
  2. `#4 VGG-CNN-SE (Mixed v2)` — `4.88M` tham số, `norm="mixed_v2"`, huấn luyện trên `data_splits_mixed_v2.zip`.
  3. `#6 VGG16-BN TL (Mixed v3)` & **`#6 + 3-view TTA`** — `14.86M` tham số, `norm="imagenet"`, huấn luyện trên `data_splits_mixed_v3.zip` (dùng chung trọng số).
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
| `#4 VGG-CNN-SE (Mixed v2)` | 97.42% | 93.95% | 28.23% | 55.07% | 98.11% | 69.18% | 68.93% | 70.76% |
| `#6 VGG16-BN TL (Mixed v3)` | 99.32% | 99.24% | 15.85% | 84.91% | 98.92% | 87.80% | 78.29% | 78.83% |
| **`#6 VGG16-BN TL (Mixed v3+TTA)`** | **99.46%** | **99.37%** | 16.47% | **86.12%** | **99.04%** | **88.65%** | **78.90%** | **79.33%** |

### Nhận xét trọng tâm
- **`#6 + TTA` dẫn đầu toàn diện ở 4/5 nhóm biến dạng:** đạt Mean Corrupted Macro-F1 cao nhất (**78.90%**, giữ lại **79.33%** hiệu năng sạch). Gần như bất biến trước thay đổi độ sáng (**99.37%**) và xoay góc lớn (**99.04%**), đồng thời vượt xa 2 mô hình train từ đầu ở Blur (**86.12%** vs `58.33%`/`55.07%`) và Resolution/JPEG (**88.65%** vs `70.05%`/`69.18%`; riêng ảnh nén mạnh `64→224` vẫn giữ được **80.45%** so với `47.08%` và `35.35%`).
- **Phát hiện điểm yếu quan trọng — Nhiễu Gaussian tần số cao:** Cả `VGG16-BN TL` (`28.13%` ở σ=15, `4.81%` ở σ=35) và `VGG-CNN-SE` (`50.45%` / `6.01%`) đều suy giảm mạnh hơn mô hình nông `VGG-CNN Raw` (`67.99%` / `19.51%`). Nguyên nhân: pipeline augmentation khi huấn luyện chưa bổ sung nhiễu Gaussian cộng thêm, và mạng sâu pretrained ImageNet nhạy với biến đổi kết cấu (texture) tần số cao. **Đề xuất cải thiện:** bổ sung nhẹ `GaussianNoise (σ ∈ [5, 20])` khi train hoặc dùng khử nhiễu thích nghi cho ảnh camera chụp thiếu sáng.
- **Phân tích theo lớp của `#6 + TTA`** (`robustness_per_class_vgg16_v3_tta.csv`):
  - **3 lớp bền vững nhất:** `Potato___Early_blight` (**85.96%**), `Pepper__bell___healthy` (**85.03%**), `Tomato_Septoria_leaf_spot` (**83.51%**).
  - **3 lớp nhạy cảm nhất:** `Tomato__Tomato_mosaic_virus` (**72.04%** — phụ thuộc vân khảm mịn, tụt mạnh khi blur `k=9` còn `46.28%` và res `64→224` còn `42.26%`), `Tomato__Target_Spot` (**72.07%**), `Tomato_Early_blight` (**72.51%**).

---

## 3. Thí nghiệm 2 — Đánh giá vượt miền ngoài thực địa (`test_outdoor`, 462 ảnh, 13 lớp)

| Mô hình | Outdoor Combined (462 ảnh, 13 lớp) | PlantDoc (118 ảnh, 12 lớp) | PlantWild (344 ảnh, 13 lớp) |
| --- | ---: | ---: | ---: |
| `#1 VGG-CNN (PV Raw)` | 15.58% Acc / 10.91% F1 | 23.73% Acc / 19.19% F1 | 12.79% Acc / 7.81% F1 |
| `#4 VGG-CNN-SE (Mixed v2)` | 28.79% Acc / 26.23% F1 | 38.98% Acc / 36.57% F1 | 25.29% Acc / 22.65% F1 |
| `#6 VGG16-BN TL (Mixed v3)` | 59.74% Acc / 59.75% F1 | 55.08% Acc / 54.27% F1 | 61.34% Acc / 60.42% F1 |
| **`#6 VGG16-BN TL (Mixed v3+TTA)`** | **61.90% Acc / 62.18% F1** | **59.32% Acc / 59.75% F1** | **62.79% Acc / 61.92% F1** |

- **Kết luận:** Nhờ kết hợp dữ liệu đa miền `Mixed v3` + Transfer Learning `VGG16-BN` + `3-view TTA`, khả năng tổng quát hóa ngoài thực địa tăng **5,7× Macro-F1** so với baseline `#1` (`10.91% → 62.18%`, **`+51.27 pp`**), và tăng **`+35.95 pp`** so với `#4 VGG-CNN-SE (Mixed v2)`.

---

## 4. Thí nghiệm 3 — Nghiên cứu Ablation tại thời điểm suy luận

### 4a. TTA Ablation (`Single-view` vs `3-view TTA` trên `#6 VGG16-BN TL Mixed v3`)

| Benchmark | Single-view F1 | 3-view TTA F1 | Δ (pp) |
| --- | ---: | ---: | ---: |
| PV Clean (3.094) | 99.32% | **99.46%** | **+0.14** |
| PV Mean Corrupted (11) | 78.29% | **78.90%** | **+0.61** |
| PV Severe (4 worst) | 64.71% | **65.19%** | **+0.47** |
| Outdoor Combined (462) | 59.75% | **62.18%** | **+2.43** |
| PlantDoc (118) | 54.27% | **59.75%** | **+5.48** |
| PlantWild (344) | 60.42% | **61.92%** | **+1.49** |

→ `3-view TTA` (trung bình softmax của ảnh gốc, lật ngang, lật dọc) mang lại **mức tăng dương trên cả 6/6 benchmark** mà không cần huấn luyện lại, hiệu quả nhất ở ảnh ngoài thực địa khó (`PlantDoc +5.48 pp`, `Outdoor +2.43 pp`).

### 4b. Preprocessing Filter Ablation (`#6 VGG16-BN TL Mixed v3+TTA`)

| Bộ lọc áp thêm lúc suy luận | PV Macro-F1 | Δ PV (pp) | Outdoor Macro-F1 | Δ Outdoor (pp) |
| --- | ---: | ---: | ---: | ---: |
| **Baseline (`processed_v2`)** | **99.46%** | **0.00** | **62.18%** | **0.00** |
| `+ Gaussian (k=5)` | 96.52% | -2.95 | 58.13% | -4.05 |
| `+ CLAHE (clip=2.0)` | 96.12% | -3.34 | 55.04% | -7.14 |
| `+ Hist. Eq.` | 87.67% | -11.80 | 57.15% | -5.04 |
| `+ Median (k=5)` | 83.24% | -16.22 | 47.58% | -14.61 |

→ Áp thêm bất kỳ bộ lọc cổ điển mạnh nào lên trên `processed_v2` đều làm **giảm Macro-F1 trên cả 2 miền** (`-2.95` đến `-16.22 pp` trên PV; `-4.05` đến `-14.61 pp` trên Outdoor), khẳng định lựa chọn giữ lại `Bilateral(5,15,15) + UnsharpMask(1.0,0.35)` là tối ưu và tránh làm mất chi tiết/màu vết bệnh.

---

## 5. Danh mục file kết quả đã lưu trong repo

| Loại | File | Mục đích |
| --- | --- | --- |
| Hình | [`corruption_examples.png`](../results/figures/robustness/corruption_examples.png) | Minh họa 12 điều kiện (Clean + 5 nhóm biến dạng) trên 1 lá bệnh |
| Hình | [`robustness_comparison_overall.png`](../results/figures/robustness/robustness_comparison_overall.png) | So sánh Macro-F1 theo nhóm và quỹ đạo suy giảm qua 12 mức |
| Hình | [`robustness_per_class_heatmap.png`](../results/figures/robustness/robustness_per_class_heatmap.png) | Heatmap F1 từng lớp của `#6 + TTA` (xếp tăng dần theo độ bền vững) |
| Hình | [`external_outdoor_comparison.png`](../results/figures/robustness/external_outdoor_comparison.png) | So sánh Macro-F1 ngoài miền (`Outdoor`, `PlantDoc`, `PlantWild`) |
| Hình | [`preprocessing_ablation.png`](../results/figures/robustness/preprocessing_ablation.png) | So sánh tác động của bộ lọc cổ điển lúc suy luận |
| Số liệu | [`robustness_overall.csv`](../results/metrics/robustness/robustness_overall.csv) | Kết quả chi tiết 4 cấu hình × 12 điều kiện |
| Số liệu | [`robustness_group_summary.csv`](../results/metrics/robustness/robustness_group_summary.csv) | Bảng tổng hợp theo nhóm biến dạng & Retention % |
| Số liệu | [`robustness_per_class_vgg16_v3_tta.csv`](../results/metrics/robustness/robustness_per_class_vgg16_v3_tta.csv) | F1 từng lớp × 12 điều kiện của `#6 + TTA` |
| Số liệu | [`external_outdoor_comparison.csv`](../results/metrics/robustness/external_outdoor_comparison.csv) | Chỉ số đầy đủ (`Acc`, `Macro P/R/F1`, `Weighted F1`) trên `test_outdoor` |
| Số liệu | [`tta_ablation_summary.csv`](../results/metrics/robustness/tta_ablation_summary.csv) | So sánh `Single-view` vs `3-view TTA` |
| Số liệu | [`preprocessing_ablation.csv`](../results/metrics/robustness/preprocessing_ablation.csv) | So sánh `processed_v2` với 4 bộ lọc cổ điển lúc suy luận |
