# So sánh kết quả mô hình

Các metric dưới đây lấy từ lượt so sánh hiện có trên cùng validation và hai test split của `mixed-v3`, với preprocessing/normalization khai báo cho từng checkpoint. Outdoor macro tính trên 13 lớp có mẫu. `06` được báo single-view và 3-view TTA riêng. Lượt cũ dùng AMP riêng từng model, nên accuracy/F1 là tạm thời; runner đã đổi sang một chế độ AMP chung và sẽ tính lại khi bạn chạy. Latency/FPS cũ đã được gỡ khỏi CSV vì không cùng cấu hình.

| Cấu hình | PV Acc / Macro-F1 | Outdoor Acc / Macro-F1 | Checkpoint | Latency / FPS |
|---|---:|---:|---:|---:|
| 01 VGG-CNN Raw | 96,61% / 96,04% | 15,58% / 10,91% | 99,53 MiB | Chờ đo AMP chung |
| 02 VGG-CNN Mixed-v2 | 95,44% / 94,95% | 23,81% / 21,33% | 99,53 MiB | Chờ đo AMP chung |
| 03 VGG-CNN Focal | 91,69% / 91,55% | 26,41% / 23,19% | 99,53 MiB | Chờ đo AMP chung |
| 04 VGG-CNN-SE | 97,67% / 97,42% | 28,79% / 26,23% | 18,67 MiB | Chờ đo AMP chung |
| 05 VGG16-BN TL Mixed-v2 | 99,55% / 99,58% | 43,07% / 41,11% | 56,75 MiB | Chờ đo AMP chung |
| 06 VGG16-BN Mixed-v3, single-view | 99,29% / 99,32% | 59,74% / 59,75% | 56,75 MiB | Chờ đo AMP chung |
| 06 VGG16-BN Mixed-v3, 3-view TTA | 99,39% / 99,46% | 61,90% / 62,18% | 56,75 MiB | Chờ đo AMP chung |

Latency sẽ được đo lại ở batch 1, 20 warm-up và 100 lượt, cùng chế độ AMP cho tất cả checkpoint. Lượt đo cũ dùng AMP riêng từng model và không được xem là so sánh latency công bằng. Chạy `run_comparison()` trong [notebook 08](../notebooks/08_so_sanh_tong_hop.ipynb) để ghi latency/FPS mới, setup train, audit split và bảng per-class. Hai lớp Outdoor vắng mẫu (`Tomato_Spider_mites_Two_spotted_spider_mite`, `Tomato__Target_Spot`) được ghi `N/A`, support 0; không đưa vào macro.

## Cấu hình train và mức tương đương

| ID | Dữ liệu train / preprocessing | Pretrained | Ngân sách đã ghi |
|---|---|---|---|
| 01 | Raw; resize 224, ImageNet mean/std, TrivialAugmentWide | Không | 30 epoch; AMP tắt; thời gian/GPU không lưu |
| 02 | Mixed-v2; resize 224, mixed-v2 mean/std, augmentation dùng chung | Không | 30 epoch; AMP tắt; thời gian/GPU không lưu |
| 03 | Mixed-v2; như 02, focal loss và sampler cân bằng | Không | 30 epoch; AMP tắt; thời gian/GPU không lưu |
| 04 | Mixed-v2; mixed-v2 mean/std, augmentation dùng chung, SE | Không | 36 epoch; AMP bật; thời gian/GPU không lưu |
| 05 | Mixed-v2; ImageNet mean/std, augmentation dùng chung | VGG16-BN ImageNet-1K V1 | 30 epoch; AMP bật; thời gian/GPU không lưu |
| 06 | Mixed-v3; ImageNet mean/std, augmentation dùng chung, outdoor sampler weight 2.5 | VGG16-BN ImageNet-1K V1 | 30 epoch; AMP bật; thời gian/GPU không lưu |

Kết quả bảng đầu dùng chung split mixed-v3 nên so sánh được trên cùng ảnh; chuẩn hóa theo checkpoint vẫn khác nhau. Metric lịch sử của 01 lấy từ raw PlantVillage, metric lịch sử 02–05 lấy từ mixed-v2; các số đó không tương đương split với bảng này. Metadata và ghi chú đối chiếu nằm trong `model_setup.csv` và `metric_reference_check.csv` sau khi chạy notebook.

## Per-class và robustness

F1 trên test PlantVillage của `06 + TTA` từ 97,96% đến 100%; lớp thấp nhất là `Tomato_Early_blight` (support 150). Trên Outdoor, F1 lớp có mẫu từ 37,29% đến 78,87%; thấp nhất là `Tomato_Septoria_leaf_spot`. Xem [metric theo lớp](../results/metrics/model_comparison/per_class_f1.csv) và [bảng Outdoor](../results/metrics/confusion_matrix/vgg16-tl-mixed-v3-tta_test_outdoor_per_class_metrics.csv).

Robustness hiện có số liệu cho các cấu hình đã chạy trước đây; `N/A` nghĩa là chưa đo, không phải điểm 0.

| Cấu hình | Mean corrupted Macro-F1 | Retention | Outdoor Macro-F1 |
|---|---:|---:|---:|
| 01 VGG-CNN Raw | 70,97% | 73,89% | 10,91% |
| 02 VGG-CNN Mixed-v2 | N/A | N/A | N/A |
| 03 VGG-CNN Focal | N/A | N/A | N/A |
| 04 VGG-CNN-SE | 68,93% | 70,76% | 26,23% |
| 05 VGG16-BN TL Mixed-v2 | N/A | N/A | N/A |
| 06 VGG16-BN Mixed-v3, single-view | 78,29% | 78,83% | 59,75% |
| 06 VGG16-BN Mixed-v3, 3-view TTA | 78,90% | 79,33% | 62,18% |

Corruption suite gồm 11 mức brightness, Gaussian noise, blur, rotation và resolution/JPEG trên PlantVillage. Noise Gaussian là điểm yếu rõ nhất của 06 + TTA (Macro-F1 16,47%). [Báo cáo robustness chi tiết](ROBUSTNESS_2_5_EVALUATION.md). Notebook 07 đã được mở rộng để đo đủ sáu checkpoint; các ô output hiện có chưa được chạy lại.

## Chọn mô hình demo

Chọn trước theo macro-F1 validation trên mixed-v3: giữ các cấu hình cách điểm cao nhất không quá 1 điểm phần trăm, rồi ưu tiên latency batch 1 thấp hơn và checkpoint nhỏ hơn. Theo validation hiện có, 06 single-view chỉ kém 06 TTA khoảng 0,05 điểm phần trăm; vì chỉ cần một forward thay vì ba, đề xuất **06 single-view làm mặc định demo** và để **TTA làm chế độ tùy chọn ngoài thực địa**. Con số latency/FPS tuyệt đối sẽ được chốt sau lượt AMP chung. Tiêu chí này không dùng test để chọn.
