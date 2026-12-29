# Đánh giá dự án — Plant Disease Recognition

So sánh sáu checkpoint trên cùng các split mixed-v3. Số dưới đây lấy từ lượt cũ có AMP không đồng nhất, nên sẽ được tính lại cùng AMP. VGG16-BN Mixed-v3 + 3-view TTA hiện đạt PlantVillage accuracy/macro-F1 **99,39%/99,46%** và Outdoor **61,90%/62,18%** (13 lớp có mẫu). F1 theo lớp trên PlantVillage là 97,96–100%; Outdoor là 37,29–78,87%. Hai lớp Outdoor không có mẫu ghi N/A.

Latency/FPS đang chờ đo lại cả sáu checkpoint với AMP chung; checkpoint TTA là **56,75 MiB**. Robustness của 06 + TTA đạt mean corrupted Macro-F1 **78,90%**, retention **79,33%**; Gaussian noise là điểm yếu (**16,47%**). Robustness cho 02, 03 và 05 chưa đo, không suy diễn điểm.

Đề xuất 06 single-view làm mặc định demo: macro-F1 validation chỉ thấp hơn TTA khoảng 0,05 điểm phần trăm và chỉ cần một forward. Bật 3-view TTA khi ưu tiên chất lượng ngoài miền; chi phí là ba lượt forward. Xem [bảng so sánh, setup train và ghi chú tương đương](RESULTS_ANALYSIS.md), [báo cáo robustness](ROBUSTNESS_2_5_EVALUATION.md) và [notebook tổng hợp](../notebooks/08_so_sanh_tong_hop.ipynb).
