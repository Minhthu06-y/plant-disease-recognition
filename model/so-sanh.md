# So sánh Chi tiết Toàn bộ Quá trình Cải tiến: `01 PV Raw` → `02 Mixed v2` → `03 Bal + Focal` → `04 VGG-CNN-SE (v2)` → `05 VGG-CNN-SE (v3)` → `06 EfficientNet-B0 TL (v3)`

Tài liệu tổng hợp **đầy đủ mọi thay đổi về dữ liệu, tiền xử lý ảnh số, chuẩn hóa, lấy mẫu, hàm mất mát, kiến trúc mạng, chiến lược huấn luyện và kết quả thực nghiệm đối chiếu** trên **6 mô hình** theo đúng chuỗi thực nghiệm kiểm soát từng biến (Ablation Study):

1. **`01` — `VGG-CNN (PV Raw)`**: [01_vgg_cnn_raw.ipynb](./01_vgg_cnn_raw.ipynb) *(Baseline thuần **PlantVillage** gốc, train từ đầu, **26.09M params**)*
2. **`02` — `VGG-CNN (Mixed v2)`**: [02_vgg_cnn_mixed_v2.ipynb](./02_vgg_cnn_mixed_v2.ipynb) *(Giữ nguyên kiến trúc `01`, nâng cấp dữ liệu **PlantVillage + PlantDoc** + pipeline `src/preprocessing.py`, **26.09M params**)*
3. **`03` — `VGG-CNN (Bal + Focal)`**: [03_vgg_cnn_mixed_v2_bal_focal.ipynb](./03_vgg_cnn_mixed_v2_bal_focal.ipynb) *(Thử nghiệm thêm cân bằng lớp `1/sqrt` & `FocalLoss(2.0)` trên nền `02` — **Ablation âm tính**, **26.09M params**)*
4. **`04` — `VGG-CNN-SE (Mixed v2)`**: [04_vgg_cnn_se_mixed_v2.ipynb](./04_vgg_cnn_se_mixed_v2.ipynb) *(Loại bỏ `03`, cải tiến kiến trúc tự xây lên 5-block Double Conv + **SE-Block** + **GAP** + `Label Smoothing 0.05` + AMP FP16, **4.88M params**)*
5. **`05` — `VGG-CNN-SE (Mixed v3)`**: [05_vgg_cnn_se_mixed_v3.ipynb](./05_vgg_cnn_se_mixed_v3.ipynb) *(Giữ nguyên **100% kiến trúc & siêu tham số** của `04`, chỉ nâng cấp tập dữ liệu lên **`data_splits_mixed_v3.zip`** trộn 3 miền **PlantVillage + PlantDoc + PlantWild** + `norm_mode="mixed_v3"` + `outdoor_weight=2.5`, **4.88M params**)*
6. **`06` — `EfficientNet-B0 TL (Mixed v3)`**: [06_efficientnet_b0_tl_mixed_v3.ipynb](./06_efficientnet_b0_tl_mixed_v3.ipynb) *(Giữ nguyên dữ liệu `mixed_v3`, sampler `2.5`, Classifier Head gọn & `label_smoothing=0.05` của `05`, nâng cấp **Transfer Learning `EfficientNet-B0`** pretrained ImageNet + `norm_mode="imagenet"` + **Fine-Tuning 2 giai đoạn (`AdamW` + Differential LR + Gradient Clipping)** + **`Val Balanced F1`**, **4.34M params**)*

---

## 1. Bảng So sánh Toàn diện Mọi Thay đổi giữa 6 Phiên bản

| Nhóm thay đổi | `01` `VGG-CNN (PV Raw)` | `02` `VGG-CNN (Mixed v2)` | `03` `VGG-CNN (Bal + Focal)` | `04` `VGG-CNN-SE (Mixed v2)` | `05` `VGG-CNN-SE (Mixed v3)` | `06` `EfficientNet-B0 TL (Mixed v3)` |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Tập dữ liệu (`.zip`)** | `data_splits_raw.zip` (**PlantVillage**) | `data_splits_mixed_v2.zip` (**PV + PlantDoc**) | `data_splits_mixed_v2.zip` (**PV + PlantDoc**) | `data_splits_mixed_v2.zip` (**PV + PlantDoc**) | **`data_splits_mixed_v3.zip`** (**PV + PlantDoc + PlantWild**) | **`data_splits_mixed_v3.zip`** (**PV + PlantDoc + PlantWild**) |
| **Tập Train** | `14.436` ảnh (100% PV) | `15.530` ảnh (`14.436` PV + `1.094` PD, tỷ lệ `1:13.2`) | `15.530` ảnh (`14.436` PV + `1.094` PD) | `15.530` ảnh (`14.436` PV + `1.094` PD) | **`17.249` ảnh** (`14.436` PV + `1.094` PD + **`1.719` PW**, Outdoor:PV ≈ `1:5.1`) | **`17.249` ảnh** (`14.436` PV + `1.094` PD + **`1.719` PW**) |
| **Tập Val** | `3.094` ảnh (100% PV) | `3.287` ảnh (`3.094` PV + `193` PD) | `3.287` ảnh (`3.094` PV + `193` PD) | `3.287` ảnh (`3.094` PV + `193` PD) | **`3.517` ảnh** (`3.094` PV + `193` PD + **`230` PW**) | **`3.517` ảnh** (`3.094` PV + `193` PD + **`230` PW**) |
| **Tập Test đánh giá** | `test_pv` (`3.094`) + `plantdoc.zip` (`1.405`, 13 lớp) | `test_pv` (`3.094`) + `test_plantdoc` (`118`, 12 lớp) | `test_pv` (`3.094`) + `test_plantdoc` (`118`, 12 lớp) | `test_pv` (`3.094`) + `test_plantdoc` (`118`, 12 lớp) | **`test_pv` (`3.094`, 15 lớp) + `test_outdoor` (`462` = `118` PD + `344` PW, 13 lớp)** | **`test_pv` (`3.094`, 15 lớp) + `test_outdoor` (`462` = `118` PD + `344` PW, 13 lớp)** |
| **Tiền xử lý ảnh số (Offline)** | Ảnh thô (`Resize 224×224`) | `preprocess_image_v2`: `Bilateral(5,15)` → `UnsharpMask(1.0, 0.35)` → `Resize(224×224)` | `preprocess_image_v2`: `Bilateral(5,15)` → `UnsharpMask(1.0, 0.35)` → `Resize(224×224)` | `preprocess_image_v2`: `Bilateral(5,15)` → `UnsharpMask(1.0, 0.35)` → `Resize(224×224)` | `preprocess_image_v2`: `Bilateral(5,15)` → `UnsharpMask(1.0, 0.35)` → `Resize(224×224)` + lọc 3 tầng PlantWild (`min_side≥140`, `white_bg<35%`, `MD5+pHash≤8`) | `preprocess_image_v2`: `Bilateral(5,15)` → `UnsharpMask(1.0, 0.35)` → `Resize(224×224)` + lọc 3 tầng PlantWild (`min_side≥140`, `white_bg<35%`, `MD5+pHash≤8`) |
| **Chuẩn hóa (`norm_mode`)** | ImageNet thủ công (`mean=[0.485, 0.456, 0.406]`) | `mixed_v2` (`mean=[0.4569, 0.4779, 0.4055]`) | `mixed_v2` (`mean=[0.4569, 0.4779, 0.4055]`) | `mixed_v2` (`mean=[0.4569, 0.4779, 0.4055]`) | **`mixed_v3`** (`mean=[0.4554, 0.4807, 0.3972]`) | **`imagenet`** (`mean=[0.485, 0.456, 0.406]`, *khớp trọng số pretrained*) |
| **Data Augmentation** | `TrivialAugmentWide(31)` | `RRC(0.8–1.0)`, `H/VFlip`, `Rot(20°)`, `ColorJitter`, `RandomErasing(0.2)` | `RRC(0.8–1.0)`, `H/VFlip`, `Rot(20°)`, `ColorJitter`, `RandomErasing(0.2)` | `RRC(0.8–1.0)`, `H/VFlip`, `Rot(20°)`, `ColorJitter`, `RandomErasing(0.2)` | `RRC(0.8–1.0)`, `H/VFlip`, `Rot(20°)`, `ColorJitter`, `RandomErasing(0.2)` | `RRC(0.8–1.0)`, `H/VFlip`, `Rot(20°)`, `ColorJitter`, `RandomErasing(0.2)` |
| **Lấy mẫu (`Sampler`)** | `shuffle=True` | `build_mixed_domain_sampler(plantdoc_weight=4.0)` (~23.3% PD/batch) | `(5.0 nếu PD) / sqrt(class_count)` | `build_mixed_domain_sampler(plantdoc_weight=4.0)` (~23.3% PD/batch) | **`build_mixed_domain_sampler(outdoor_weight=2.5)`** (`plantdoc__` + `plantwild__`, ~**32.8% Outdoor**/batch) | **`build_mixed_domain_sampler(outdoor_weight=2.5)`** (`plantdoc__` + `plantwild__`, ~**32.8% Outdoor**/batch) |
| **Hàm mất mát (Loss)** | `CrossEntropyLoss()` | `CrossEntropyLoss()` | `FocalLoss(gamma=2.0)` | **`CrossEntropyLoss(label_smoothing=0.05)`** | `CrossEntropyLoss(label_smoothing=0.05)` | `CrossEntropyLoss(label_smoothing=0.05)` |
| **Kiến trúc & Trọng số** | `VGG_CNN` 4-block + `Flatten` (từ đầu, **26.09M**) | `VGG_CNN` 4-block + `Flatten` (từ đầu, **26.09M**) | `VGG_CNN` 4-block + `Flatten` (từ đầu, **26.09M**) | **`VGG_CNN_SE`** 5-block Double Conv + SE + GAP (từ đầu, **4.88M**) | **`VGG_CNN_SE`** 5-block Double Conv + SE + GAP (từ đầu, **4.88M**) | **`EfficientNet-B0` pretrained ImageNet** (MBConv + SE) + GAP head gọn (**4.34M**) |
| **Chiến lược Train & Best Ckpt** | `Adam(lr=1e-3, wd=1e-3)`, `Plateau(0.1, p=3)`, 30 ep (`patience=5`), `Val Loss` | `Adam(lr=1e-3, wd=1e-3)`, `Plateau(0.1, p=3)`, 30 ep (`patience=5`), `Val Loss` | `Adam(lr=1e-3, wd=1e-3)`, `Plateau(0.1, p=3)`, 30 ep (`patience=5`), `Val Loss` | `Adam(lr=1e-3, wd=1e-3)`, `Plateau(0.5, p=3)`, 40 ep (`patience=7`), AMP FP16, `Val Loss` | `Adam(lr=1e-3, wd=1e-3)`, `Plateau(0.5, p=3)`, 40 ep (`patience=7`), AMP FP16, `Val Loss` | **2-Stage Fine-Tuning** (`AdamW(wd=1e-4)` + AMP + **Grad Clip `1.0`**): GĐ 1 đóng băng 5 ep (`1e-3`, `Plateau(0.5, p=2)`); GĐ 2 mở băng 25 ep (`1e-4 / 5e-4`, `Plateau(0.5, p=3)`, `patience=6`), **`Val Balanced F1`** |
| **Thư mục Outputs** | `outputs/01_vgg-cnn-raw/` | `outputs/02_vgg-cnn-mixed-v2/` | `outputs/03_vgg-cnn-mixed-v2-bal-focal/` | `outputs/04_vgg-cnn-se-mixed-v2/` | `outputs/05_vgg-cnn-se-mixed-v3/` | `outputs/06_efficientnet-b0-tl-mixed-v3/` |

---

## 2. Phân tích Chi tiết Từng Giai đoạn & Tác dụng của Mỗi Thay đổi

### Giai đoạn 1: `01 PV Raw` → `02 Mixed v2` *(Giải quyết Domain Shift từ Dữ liệu & Tiền xử lý)*
- **Giữ nguyên**: 100% kiến trúc `VGG_CNN` (26.09M params), `CrossEntropyLoss()`, `Adam`, scheduler, 30 epoch.
- **Những thay đổi cụ thể & tác dụng**:
  1. **Trộn thêm 1.094 ảnh thực địa PlantDoc vào tập Train (`data_splits_mixed_v2.zip`)**: Mô hình ở `01` chỉ thấy ảnh nền đồng nhất trong phòng lab (PlantVillage) nên khi gặp nền đất, cỏ, ánh sáng gắt ngoài ruộng bị sụp đổ hoàn toàn (`12.11%` Macro-F1). Đưa dữ liệu đa miền vào huấn luyện buộc mạng học đặc trưng vết bệnh thay vì học thuộc nền xám.
  2. **Tiền xử lý ảnh số `preprocess_image_v2` (`Bilateral(5, 15)` → `UnsharpMask(1.0, 0.35)` → `Resize INTER_AREA`)**: Bộ lọc Bilateral làm mượt nhiễu nền cảm biến nhưng **bảo toàn đường biên sắc nét** của đốm bệnh; Unsharp Mask tăng độ tương phản viền tổn thương nhẹ nhàng mà không làm lệch màu lá (tránh sai lệch màu vàng/nâu vốn là tín hiệu bệnh).
  3. **Chuẩn hóa `norm_mode="mixed_v2"` & Augmentation chuyên biệt cho ảnh lá**: Thay `TrivialAugmentWide` quá gắt (dễ biến dạng màu bệnh) bằng bộ augmentation có kiểm soát (`RandomResizedCrop`, lật ngang/dọc, xoay `±20°`, `ColorJitter` nhẹ, `RandomErasing(0.2)` mô phỏng lá bị che khuất).
  4. **`WeightedRandomSampler(plantdoc_weight=4.0)`**: Vì PlantDoc chỉ chiếm `1:13.2` so với PlantVillage, nếu lấy mẫu đều thì mỗi batch 64 ảnh chỉ có ~4 ảnh thực địa → gradient bị phòng lab áp đảo. Tăng trọng số `4.0` nâng tỷ lệ ảnh PlantDoc lên **~23.3%/batch**.
- **Tác động thực nghiệm**: Macro-F1 trên PlantDoc tăng **2.49×** (`12.11% → 30.17%`), đổi lại PlantVillage giảm nhẹ `-1.72%` (`97.16% → 95.44%`) do mô hình phải chia sẻ dung lượng cho miền ảnh khó hơn.

---

### Giai đoạn 2: `02 Mixed v2` → `03 Bal + Focal` *(Thử nghiệm Ablation âm tính — Loại bỏ)*
- **Giữ nguyên**: Kiến trúc `VGG_CNN`, dữ liệu `mixed_v2`, tiền xử lý và bộ optimizer.
- **Những thay đổi cụ thể & nguyên nhân thất bại**:
  1. **Thay `CrossEntropyLoss` bằng `FocalLoss(gamma=2.0)`**: Focal Loss dồn trọng số gradient cực lớn vào các mẫu khó phân loại nhất. Trên PlantDoc, nhiều ảnh thực địa có nền nhiễu rất nặng hoặc độ mờ cao → Focal Loss ép mạng bám vào nhiễu nền thay vì học đặc trưng tổng quát.
  2. **Kết hợp sampler `plantdoc_weight=5.0` với `1 / sqrt(class_count)`**: Đẩy tần suất lặp lại các mẫu thực địa thuộc lớp hiếm lên quá cao, gây hiện tượng học vẹt (overfitting) trên số ít ảnh PlantDoc.
- **Tác động thực nghiệm**: Giảm đồng loạt trên cả hai miền — PlantVillage tụt **`-3.75%`** (`95.44% → 91.69%`), PlantDoc Macro-F1 giảm **`-1.48%`** (`30.17% → 28.69%`), số lớp có F1 = 0% tăng ngược từ `2` lên `3` lớp → **Khẳng định hướng này không phù hợp và loại bỏ hoàn toàn ở `04`**.

---

### Giai đoạn 3: `02/03` → `04 VGG-CNN-SE (Mixed v2)` *(Cải tiến Kiến trúc Tự xây & Regularization)*
- **Loại bỏ hoàn toàn thay đổi của `03`**: Quay lại sampler `plantdoc_weight=4.0` ổn định của `02`.
- **Những thay đổi cụ thể & tác dụng**:
  1. **Kiến trúc `VGG_CNN_SE` (5 block Double Conv + `SEBlock` + `GAP` + `Kaiming Init`)**:
     - *Double Conv (`3×3` liên tiếp) & mở rộng lên 5 block*: Tăng vùng tiếp nhận (receptive field) và độ sâu biểu diễn đặc trưng nhiều tầng (từ đốm nhỏ đến hình thái toàn lá).
     - *`SEBlock` (Squeeze-and-Excitation) ở block 3, 4, 5*: Tự động tính trọng số chú ý theo từng kênh đặc trưng (channel attention) → **khuếch đại các kênh mang dấu hiệu vết bệnh và ức chế kênh nền nhiễu**.
     - *Thay `Flatten → Linear(50176, 512)` bằng `Global Average Pooling (GAP)` + head gọn (`512 → 256 → 15`, Dropout `0.4 / 0.3`)*: Cắt bỏ gần như toàn bộ tham số dư thừa ở tầng FC (vốn chiếm ~98% của `26.09M`), giảm tổng tham số **5.34×** xuống còn **`4.88M`** (`18.67 MB`), chống overfit mạnh mẽ.
  2. **`CrossEntropyLoss(label_smoothing=0.05)`**: Làm mềm nhãn mục tiêu (`0.95` thay vì `1.0`) giúp ngăn mạng quá tự tin (overconfident) trên ảnh phòng lab và tăng khả năng tổng quát hóa sang ảnh thực địa.
  3. **AMP FP16 + tăng lịch train (`40` epoch, `patience=7`, `Plateau(factor=0.5, patience=3)`)**: Giảm phân rã LR êm hơn (`0.5` thay vì `0.1`) giúp kiến trúc sâu hơn hội tụ trọn vẹn (dừng sớm ở epoch 36).
- **Tác động thực nghiệm**: Vượt cả `01 PV Raw` trên PlantVillage (**`97.67%`** vs `97.16%`), đồng thời đẩy PlantDoc lên **`38.98%` Acc / `36.57%` Macro-F1** (**+6.40%** Macro-F1 so với `02`) và **xóa sạch hoàn toàn lớp bị F1 = 0%** (`0/12` lớp).

---

### Giai đoạn 4: `04 VGG-CNN-SE (Mixed v2)` → `05 VGG-CNN-SE (Mixed v3)` *(Ablation thuần về Mở rộng Dữ liệu Thực địa)*
- **Giữ nguyên 100% từ `04`**: Kiến trúc `VGG_CNN_SE` (`4.88M` params), `CrossEntropyLoss(label_smoothing=0.05)`, `Adam(1e-3, wd=1e-3)`, `Plateau(0.5, p=3)`, 40 epoch (`patience=7`), AMP FP16, chọn best checkpoint theo `Val Loss`, suy luận single-view.
- **Những thay đổi cụ thể & tác dụng**:
  1. **Nâng cấp dữ liệu lên `data_splits_mixed_v3.zip` (thêm nguồn PlantWild đã lọc sạch)**:
     - Bổ sung **`1.719` ảnh PlantWild** vào Train, **`230`** vào Val và **`344`** vào Test (gộp chung với `118` ảnh PlantDoc thành **`test_outdoor` gồm `462` ảnh, 13 lớp**).
     - Tổng ảnh thực địa trong Train tăng **2.57×** (`1.094 → 2.813` ảnh), bổ sung đa dạng góc chụp, bối cảnh vườn ruộng và **lấp đầy lớp `Potato___healthy`** mà PlantDoc bị thiếu.
  2. **Chuẩn hóa `norm_mode="mixed_v3"`**: Cập nhật mean/std theo đúng phân bố RGB của `17.249` ảnh train mới (`mean=[0.4554, 0.4807, 0.3972]`, `std=[0.1984, 0.1793, 0.2115]`).
  3. **Điều chỉnh sampler `outdoor_weight=2.5`**: Vì số lượng ảnh thực địa đã tăng 2.57×, hạ trọng số từ `4.0` xuống `2.5` (áp dụng cho cả tiền tố `plantdoc__` và `plantwild__`) giữ tỷ lệ ảnh ngoài ruộng ở mức lý tưởng **~32.8%/batch** mà không gây lặp mẫu quá mức.
- **Tác động thực nghiệm** *(cô lập hoàn toàn hiệu quả của dữ liệu `mixed_v3`)*:
  - Trên **cùng tập con `test_plantdoc` (`118` ảnh, 12 lớp)**: Accuracy vọt từ `38.98%` → **`55.08%`** (**`+16.10%`**), Macro-F1 vọt từ `36.57%` → **`56.53%`** (**`+19.96%`**) dù **không đổi một dòng kiến trúc nào**!
  - Trên **toàn bộ `test_outdoor` (`462` ảnh, 13 lớp)**: đạt **`53.25%` Acc / `53.47%` Macro-F1** (`0/13` lớp F1=0%, lớp mới `Potato___healthy` đạt `58.97%` F1).
  - Trên `test_plantvillage` (`3.094` ảnh): giữ vững **`97.48%` Acc / `97.37%` Macro-F1** (chỉ lệch `-0.19%` không đáng kể so với `04`).

---

### Giai đoạn 5: `05 VGG-CNN-SE (Mixed v3)` → `06 EfficientNet-B0 TL (Mixed v3)` *(Transfer Learning + Chiến lược Fine-Tuning tối ưu đa miền)*
- **Giữ nguyên từ `05`**: Tập dữ liệu `mixed_v3`, tiền xử lý & augmentation, sampler `outdoor_weight=2.5`, cấu trúc Classifier Head gọn (`GAP → Dropout → Linear(256) → BN → ReLU → Dropout → Linear(15)`), `CrossEntropyLoss(label_smoothing=0.05)`, AMP FP16.
- **Những thay đổi cụ thể & tác dụng**:
  1. **Backbone `EfficientNet-B0` pretrained ImageNet-1K (`4.34M` params, `16.85 MB`)**:
     - Kế thừa trực tiếp bộ trích xuất đặc trưng học từ **1,2 triệu ảnh tự nhiên ImageNet** (đa dạng ánh sáng, hậu cảnh tự nhiên, kết cấu thực vật) thay vì phải tự học lại từ đầu trên 17k ảnh.
     - Các khối `MBConv` của EfficientNet-B0 **tích hợp sẵn SE-Block** (tiếp nối đúng tinh thần chú ý kênh của `04`–`05`) nhưng hiệu quả tham số cao hơn — **nhẹ hơn cả `VGG_CNN_SE` (`4.34M` vs `4.88M`)**.
  2. **Chuẩn hóa `norm_mode="imagenet"`**: Bắt buộc khớp với phân bố `(mean, std)` ImageNet mà trọng số pretrained và thống kê `BatchNorm` của backbone đã học, tránh lệch phân bố đầu vào (`distribution mismatch`).
  3. **Fine-Tuning 2 giai đoạn với `AdamW(wd=1e-4)` + Differential LR**:
     - *Giai đoạn 1 (5 epoch, đóng băng backbone, `lr=1e-3`)*: Chỉ cập nhật Classifier Head khởi tạo ngẫu nhiên để ổn định nhanh (đạt `85.18%` Val Acc / `67.85%` Bal F1 sau ep 5), tránh gradient lớn lúc đầu phá hỏng trọng số pretrained.
     - *Giai đoạn 2 (mở băng toàn bộ, Differential LR `1e-4` cho backbone / `5e-4` cho head)*: Cho phép backbone tinh chỉnh nhẹ nhàng thích nghi với đặc trưng vết bệnh lá trong khi head tiếp tục hội tụ nhanh hơn.
  4. **Gradient Clipping (`max_norm=1.0`)**: Giới hạn chuẩn gradient khi mở băng fine-tune sâu kết hợp AMP FP16, giúp đường cong huấn luyện mượt và tránh bước nhảy xấu.
  5. **Chọn Best Checkpoint & `ReduceLROnPlateau(mode='max')` theo `Val Balanced F1` (`0.5 × PV_F1 + 0.5 × Outdoor_F1`)**:
     - Trong tập `val` của `mixed_v3` (`3.517` ảnh), có tới **88% là ảnh PlantVillage** và chỉ **12% là ảnh Outdoor**. Nếu chọn checkpoint theo `Val Loss` như `05`, mô hình sẽ bị chi phối bởi phòng lab. Chuyển sang `Val Balanced F1` đặt trọng số ngang nhau `50/50` cho 2 miền, bắt trúng điểm tối ưu ngay **Epoch 11** (`Val Balanced F1 = 82.50%`, dừng sớm ở epoch 17 — nhanh hơn gấp **2.35×** số epoch so với `05`).
- **Tác động thực nghiệm**:
  - **`test_plantvillage` (`3.094` ảnh)**: tăng từ `97.48%` → **`99.29%` Acc / `99.28%` Macro-F1** — số ảnh dự đoán sai giảm **3.55×** (từ **78 ảnh** ở `05` xuống chỉ còn **22 ảnh**).
  - **`test_outdoor` (`462` ảnh, 13 lớp)**: tăng từ `53.25%` → **`60.39%` Acc** (**`+7.14%`**) và Macro-F1 từ `53.47%` → **`60.12%`** (**`+6.65%`**), đồng đều trên cả 2 miền thực địa (`PlantDoc`: **`61.02%` Acc / `58.89%` F1**; `PlantWild`: **`60.17%` Acc / `58.51%` F1**).

---

### 2.1. Ý nghĩa Biến thiên Số tham số (`26.09M` → `4.88M` → `4.34M`) & Tốc độ Suy luận
- **`01`–`03` (`26.09M` params / `99.53 MB`)**: Dùng `Flatten` nối vào `Linear(50176, 512)` khiến riêng tầng phân loại FC chiếm ~98% tham số → cồng kềnh và dễ overfit nền phòng lab.
- **`04`–`05` (`4.88M` params / `18.68 MB`, nhẹ hơn `5.34×`)**: Dùng `GAP` triệt tiêu tham số dư ở FC, dồn dung lượng vào 5 block Double Conv + SE-Block → vừa nhẹ, vừa nhanh (**475–506 FPS** trên GPU T4), vừa chính xác hơn.
- **`06` (`4.34M` params / `16.85 MB`, nhẹ nhất toàn bộ 6 mô hình — nhẹ hơn `01` tới `6.01×`)**: Kiến trúc Depthwise Separable Conv (`MBConv` + `SE`) cực kỳ gọn nhẹ về dung lượng lưu trữ (`16.85 MB`), dù độ trễ từng ảnh trên GPU `bs=1` cao hơn (`11.97 ms` ~ **83.5 FPS**) do số tầng depthwise tuần tự nhiều hơn — vẫn dư sức chạy thời gian thực (>80 FPS).

---

## 3. Kết quả Thực nghiệm Đối chiếu

### 3.1. Bảng Tổng hợp Các Độ đo Chính (6 Mô hình)

| Chỉ số đánh giá | `01` `VGG-CNN (Raw)` | `02` `VGG-CNN (v2)` | `03` `Bal + Focal` | `04` `VGG-CNN-SE (v2)` | `05` `VGG-CNN-SE (v3)` | `06` `EfficientNet-B0 TL (v3)` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Số Epoch chạy** | 30 / 30 | 30 / 30 | 30 / 30 | 36 / 40 *(Early Stop)* | 40 / 40 *(Best ep 39)* | **17 / 30** *(Early Stop, Best ep 11)* |
| **Best Val Accuracy (%)** | 97.26% *(Val PV)* | 93.07% *(Val v2)* | 89.68% *(Val v2)* | 95.50% *(Val v2)* | 92.77% *(Val v3)* | **95.51%** *(Val v3)* |
| **Best Val Balanced F1 (%)** | — | — | — | — | — | **82.50%** |
| **Test PlantVillage (`3.094`) — Accuracy (%)** | 97.16% | 95.44% | 91.69% | 97.67% | 97.48% *(sai 78)* | **99.29%** *(sai 22)* |
| **Test PlantVillage — Macro Precision (%)** | 96.60% | 95.33% | 91.67% | 97.70% | 97.68% | **99.25%** |
| **Test PlantVillage — Macro Recall (%)** | 96.94% | 94.75% | 91.76% | 97.21% | 97.14% | **99.30%** |
| **Test PlantVillage — Macro F1 (%)** | 96.70% | 94.95% | 91.55% | 97.42% | 97.37% | **99.28%** |
| **Test PlantVillage — Weighted F1 (%)** | 97.12% | 95.41% | 91.73% | 97.66% | 97.47% | **99.29%** |
| **Test PlantDoc (`118` ảnh, 12 lớp) — Accuracy (%)** | 18.65%* | 32.20% | 33.05% | **38.98%** | — | — |
| **Test PlantDoc — Macro Precision (%)** | 15.45%* | 33.86% | 30.25% | **49.85%** | — | — |
| **Test PlantDoc — Macro Recall (%)** | 16.24%* | 28.96% | 29.79% | **36.07%** | — | — |
| **Test PlantDoc — Macro F1 (%)** | 12.11%* | 30.17% | 28.69% | **36.57%** | — | — |
| **Test PlantDoc — Weighted F1 (%)** | 16.38%* | 33.23% | 31.76% | **39.40%** | — | — |
| **Test Outdoor (`462` ảnh, 13 lớp) — Accuracy (%)** | — | — | — | — | 53.25% | **60.39%** |
| **Test Outdoor — Macro Precision (%)** | — | — | — | — | 56.41% | **61.45%** |
| **Test Outdoor — Macro Recall (%)** | — | — | — | — | 53.55% | **60.32%** |
| **Test Outdoor — Macro F1 (%)** | — | — | — | — | 53.47% | **60.12%** |
| **Test Outdoor — Weighted F1 (%)** | — | — | — | — | 53.49% | **59.84%** |
| **Số lớp F1 = 0% trên thực địa** | 3 / 13 lớp | 2 / 12 lớp | 3 / 12 lớp | **0 / 12 lớp** | **0 / 13 lớp** *(min 36.84%)* | **0 / 13 lớp** *(min 34.92%)* |
| **Tốc độ suy luận — FPS (GPU T4, `bs=1`)** | 650.73 | **825.75** | 812.30 | 505.94 | 475.36 | 83.53 |
| **Độ trễ suy luận — Latency (`ms/ảnh`)** | 1.54 | **1.21** | 1.23 | 1.98 | 2.10 | 11.97 |
| **Tổng tham số (`Params`)** | 26.09M | 26.09M | 26.09M | 4.88M | 4.88M | **4.34M** |
| **Kích thước file trọng số (`.pth`)** | 99.53 MB | 99.53 MB | 99.53 MB | 18.67 MB | 18.68 MB | **16.85 MB** |

*\*Ghi chú: `01 PV Raw` đánh giá PlantDoc trên toàn bộ `plantdoc.zip` (1.405 ảnh, 13 lớp); `02`–`04` đánh giá trên `test_plantdoc` (118 ảnh, 12 lớp); `05`–`06` đánh giá trên `test_outdoor` (462 ảnh = PlantDoc + PlantWild, 13 lớp).*

---

### 3.2. Chi tiết F1-score theo Lớp trên `test_plantdoc` (`01` → `04`)

| Lớp bệnh | `01 PV Raw`* | Support | `02 Mixed v2` | `03 Bal + Focal` | `04 VGG-CNN-SE (v2)` | Chênh lệch (`04` vs `02`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `Pepper__bell___Bacterial_spot` | 15.38% | 9 | 0.00% | 25.00% | **40.00%** | **+40.00%** |
| `Pepper__bell___healthy` | 14.39% | 8 | **66.67%** | 55.56% | 57.14% | -9.53% |
| `Potato___Early_blight` | 16.00% | 14 | 22.22% | 23.08% | **26.09%** | **+3.87%** |
| `Potato___Late_blight` | 1.78% | 8 | 8.33% | 8.33% | **21.05%** | **+12.72%** |
| `Tomato_Bacterial_spot` | 5.71% | 9 | **22.22%** | 0.00% | 20.69% | -1.53% |
| `Tomato_Early_blight` | 19.87% | 9 | 26.67% | **41.67%** | 26.67% | 0.00% |
| `Tomato_Late_blight` | 20.87% | 10 | 22.22% | 20.00% | **38.71%** | **+16.49%** |
| `Tomato_Leaf_Mold` | 8.33% | 6 | 0.00% | 0.00% | **14.29%** | **+14.29%** |
| `Tomato_Septoria_leaf_spot` | 6.38% | 12 | 60.87% | **63.64%** | **63.64%** | **+2.77%** |
| `Tomato__Tomato_YellowLeaf__Curl_Virus` | 48.69% | 15 | 70.97% | 70.59% | **75.00%** | **+4.03%** |
| `Tomato__Tomato_mosaic_virus` | 0.00% | 10 | 28.57% | 0.00% | **33.33%** | **+4.76%** |
| `Tomato_healthy` | 0.00% | 8 | 33.33% | **36.36%** | 22.22% | -11.11% |
| **Macro Avg F1** | **12.11%** | **118** | **30.17%** | **28.69%** | **36.57%** | **+6.40%** |

---

### 3.3. Đối chiếu Chi tiết Từng Lớp trên `test_outdoor` (`462` ảnh, 13 lớp): `05 VGG-CNN-SE (v3)` vs `06 EfficientNet-B0 TL (v3)`

| Lớp bệnh | Support | `05` Precision | `05` Recall | `05` F1 | `06` Precision | `06` Recall | `06` F1 | Chênh lệch F1 (`06` vs `05`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Pepper__bell___Bacterial_spot` | 24 | 61.54% | 33.33% | **43.24%** | 77.78% | 58.33% | **66.67%** | **+23.43%** |
| `Pepper__bell___healthy` | 36 | 72.00% | 50.00% | **59.02%** | 80.65% | 69.44% | **74.63%** | **+15.61%** |
| `Potato___Early_blight` | 35 | 43.33% | 37.14% | **40.00%** | 39.29% | 31.43% | **34.92%** | -5.08% |
| `Potato___Late_blight` | 34 | 33.33% | 41.18% | **36.84%** | 45.45% | 44.12% | **44.78%** | **+7.94%** |
| `Potato___healthy` *(lớp mới từ PlantWild)* | 28 | 46.00% | 82.14% | **58.97%** | 57.50% | 82.14% | **67.65%** | **+8.68%** |
| `Tomato_Bacterial_spot` | 43 | 43.18% | 44.19% | **43.68%** | 51.06% | 55.81% | **53.33%** | **+9.65%** |
| `Tomato_Early_blight` | 47 | 57.50% | 48.94% | **52.87%** | 52.08% | 53.19% | **52.63%** | -0.24% |
| `Tomato_Late_blight` | 47 | 54.00% | 57.45% | **55.67%** | 63.49% | 85.11% | **72.73%** | **+17.06%** |
| `Tomato_Leaf_Mold` | 34 | 86.96% | 58.82% | **70.18%** | 67.74% | 61.76% | **64.62%** | -5.56% |
| `Tomato_Septoria_leaf_spot` | 33 | 41.18% | 63.64% | **50.00%** | 55.17% | 48.48% | **51.61%** | **+1.61%** |
| `Tomato__Tomato_YellowLeaf__Curl_Virus` | 37 | 72.41% | 56.76% | **63.64%** | 66.67% | 70.27% | **68.42%** | **+4.78%** |
| `Tomato__Tomato_mosaic_virus` | 34 | 67.86% | 55.88% | **61.29%** | 71.43% | 44.12% | **54.55%** | -6.74% |
| `Tomato_healthy` | 30 | 54.05% | 66.67% | **59.70%** | 70.59% | 80.00% | **75.00%** | **+15.30%** |
| **Accuracy / Micro Avg** | **462** | — | — | **53.25%** | — | — | **60.39%** | **+7.14%** |
| **Macro Avg (13 lớp)** | **462** | 56.41% | 53.55% | **53.47%** | 61.45% | 60.32% | **60.12%** | **+6.65%** |
| **Weighted Avg** | **462** | 56.34% | 53.25% | **53.49%** | 60.75% | 60.39% | **59.84%** | **+6.35%** |

*Nhận xét từ bảng đối chiếu*: `06 EfficientNet-B0 TL` vượt trội rõ rệt ở **9 / 13 lớp** (đặc biệt tăng mạnh trên `Pepper__bell___Bacterial_spot` `+23.43%`, `Tomato_Late_blight` `+17.06%`, `Pepper__bell___healthy` `+15.61%`, `Tomato_healthy` `+15.30%`), đồng thời kéo giảm mạnh các ca dự đoán sai giữa bệnh đốm lá và lá khỏe.

---

### 3.4. Bảng Tổng quát Thực nghiệm & Độ đo Chính (6 Mô hình)

| Mô hình | Tập Test Outdoor | PlantVillage — Accuracy | PlantVillage — Macro Precision | PlantVillage — Macro Recall | PlantVillage — Macro F1 | Outdoor — Accuracy | Outdoor — Macro Precision | Outdoor — Macro Recall | Outdoor — Macro F1 | Tốc độ (FPS) | Độ trễ (ms) | Tham số | Kích thước (.pth) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`01` `VGG-CNN-Raw`** | PlantDoc (1.405)* | 97.16% | 96.60% | 96.94% | 96.70% | 18.65% | 15.45% | 16.24% | 12.11% | 650.73 | 1.54 | 26.09M | 99.53 MB |
| **`02` `VGG-CNN-Mixed-v2`** | PlantDoc (118) | 95.44% | 95.33% | 94.75% | 94.95% | 32.20% | 33.86% | 28.96% | 30.17% | **825.75** | **1.21** | 26.09M | 99.53 MB |
| **`03` `VGG-CNN-Mixed-v2-Balanced-Focal`** | PlantDoc (118) | 91.69% | 91.67% | 91.76% | 91.55% | 33.05% | 30.25% | 29.79% | 28.69% | 812.30 | 1.23 | 26.09M | 99.53 MB |
| **`04` `VGG-CNN-SE-Mixed-v2`** | PlantDoc (118) | 97.67% | 97.70% | 97.21% | 97.42% | 38.98% | 49.85% | 36.07% | 36.57% | 505.94 | 1.98 | 4.88M | 18.67 MB |
| **`05` `VGG-CNN-SE-Mixed-v3`** | Outdoor (462) | 97.48% | 97.68% | 97.14% | 97.37% | 53.25% | 56.41% | 53.55% | 53.47% | 475.36 | 2.10 | 4.88M | 18.68 MB |
| **`06` `EfficientNet-B0-TL-Mixed-v3`** | Outdoor (462) | **99.29%** | **99.25%** | **99.30%** | **99.28%** | **60.39%** | **61.45%** | **60.32%** | **60.12%** | 83.53 | 11.97 | **4.34M** | **16.85 MB** |

*\*Ghi chú: `PlantVillage` gồm `3.094` ảnh (15 lớp). `Outdoor` ở `01` là toàn bộ PlantDoc (`1.405` ảnh, 13 lớp); ở `02`–`04` là PlantDoc (`118` ảnh, 12 lớp); ở `05`–`06` là PlantDoc + PlantWild (`462` ảnh, 13 lớp).*

---

## 4. Kết luận & Khuyến nghị Lựa chọn Mô hình

1. **`06` — `EfficientNet-B0 TL (Mixed v3)` là mô hình tốt nhất toàn diện để triển khai thực tế**:
   - **Độ chính xác cao nhất trên cả 2 miền**: đạt **`99.29%` Acc / `99.28%` Macro-F1** trên `test_plantvillage` (chỉ sai 22/3.094 ảnh) và **`60.39%` Acc / `60.12%` Macro-F1** trên `test_outdoor` (`462` ảnh, 13 lớp — đồng đều ~`60–61%` trên cả PlantDoc và PlantWild).
   - **Nhẹ nhất trong toàn bộ 6 mô hình**: chỉ **`4.34M` params (`16.85 MB`)**, hội tụ rất nhanh (đạt đỉnh ở epoch 11, chỉ chạy 17 epoch) và đạt **83.53 FPS** trên GPU T4.
2. **`05` — `VGG-CNN-SE (Mixed v3)` là lựa chọn tối ưu trong nhóm mô hình tự xây từ đầu (không pretrained ngoài)**:
   - Chỉ `4.88M` params (`18.68 MB`), tốc độ cực nhanh (**475.36 FPS**, `2.10 ms/ảnh`), đạt **`97.48%`** trên PlantVillage và **`53.25%` Acc / `53.47%` Macro-F1** trên `test_outdoor` (riêng PlantDoc đạt `55.08%` Acc / `56.53%` F1).
3. **Tổng kết mạch Ablation Study qua 6 giai đoạn**:
   - **`01` → `02`** *(Trộn `Mixed v2` + Tiền xử lý + Sampler `4.0`)*: PlantDoc Macro-F1 **`12.11% → 30.17%`** (`+18.06%`).
   - **`02` → `03`** *(Thử `Bal + FocalLoss`)*: PlantVillage `-3.75%`, PlantDoc Macro-F1 `-1.48%` → **Ablation âm tính, loại bỏ**.
   - **`02/03` → `04`** *(Kiến trúc `VGG-CNN-SE` + `GAP` + `Label Smoothing 0.05`)*: giảm tham số **5.34×** (`4.88M`), PlantVillage **`97.67%`**, PlantDoc Macro-F1 **`36.57%`** (`+6.40%`), xóa sạch lớp F1 = 0%.
   - **`04` → `05`** *(Chỉ mở rộng dữ liệu lên `Mixed v3` + `outdoor_weight=2.5`)*: giữ nguyên 100% mô hình, PlantDoc Macro-F1 nhảy vọt **`36.57% → 56.53%`** (`+19.96%`), `test_outdoor` (462 ảnh) đạt **`53.47%` Macro-F1**.
   - **`05` → `06`** *(Transfer Learning `EfficientNet-B0` + `norm_mode="imagenet"` + 2-Stage Fine-Tuning + `Grad Clip` + `Val Balanced F1`)*: nhẹ hơn (`4.34M`), hội tụ nhanh hơn 2.35×, đẩy PlantVillage lên **`99.29%`** và `test_outdoor` lên **`60.39%` Acc / `60.12%` Macro-F1** (`+6.65%`).
