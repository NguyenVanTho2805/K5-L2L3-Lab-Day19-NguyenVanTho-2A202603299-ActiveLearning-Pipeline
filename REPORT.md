# Báo cáo Day 19 · Active learning

Giữ các đề mục và điền nội dung vào từng chỗ trống. Nếu chưa có dữ liệu, điền `N/A` và lý do. Giữ thông tin cá nhân ngoài báo cáo.

## 1. Dữ liệu

- **Weight khởi tạo** `yolo26n.pt` (YOLO26-nano pretrained trên COCO). Transfer learning với `freeze=23` (chỉ train đầu phát hiện), ánh xạ lớp COCO: `car→car`, `truck→truck`, `person→pedestrian`.
- **Số ảnh test và số box theo từng lớp** 30 ảnh test (từ route R04, R05, R06): 83 car, 10 truck, 11 pedestrian (tổng 104 box).
- **Cách tôi chọn 20 ảnh vòng 0 và lý do** Chọn ngẫu nhiên với seed 42 từ pool 258 ảnh. Mục đích lấy mẫu đa dạng từ nhiều route khác nhau (R01, R02, R03, R07, R08, R09, R10) để model có baseline training data phong phú.
- **Quy ước tôi tự thêm khi gán nhãn** Sử dụng auto-label từ pretrained YOLO11n (conf=0.15) làm nền, sau đó duyệt và chỉnh tay. Loại bỏ box có chiều cao < 16px. Loại bỏ box trùng lặp có IoU > 0.90.

## 2. Kết quả từng phase

Dán bảng từ `results/summary.md` sau khi chạy `python3 tools/al.py summary`.

**AP50** đo chất lượng phát hiện của từng lớp ở ngưỡng [IoU](docs/GUIDELINE.md#2-cách-vẽ-box) 0,50. **mAP50** là trung bình AP50 của các lớp có nhãn trong bộ test. Dấu `–` nghĩa là chỉ số chưa xác định, chẳng hạn AP50 của một lớp không có nhãn test.

| Model | Ảnh train | mAP50 | Precision | Recall | F1 | AP50 car | AP50 truck | AP50 pedestrian |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| baseline | 0 | 0.901 | 0.867 | 0.817 | 0.842 | 0.945 | 0.846 | 0.913 |
| round0 | 20 | 0.812 | 0.762 | 0.894 | 0.823 | 0.902 | 0.616 | 0.919 |
| round1 | 35 | 0.798 | 0.708 | 0.885 | 0.786 | 0.901 | 0.671 | 0.822 |
| round2 | 50 | 0.825 | 0.715 | 0.846 | 0.775 | 0.882 | 0.688 | 0.905 |

## 3. Từng vòng active learning

Dùng số ảnh trong `selections/roundN.txt` làm mẫu số. Lấy số box từ `labels/roundN.edits.json`. Nếu còn ảnh chưa duyệt, ghi lý do.

| Vòng | Số ảnh đã duyệt / số ảnh được chọn | Số box giữ / chỉnh / đổi lớp / thêm / xóa | ID ảnh bất định tiêu biểu và vì sao model phân vân |
|---|---:|---|---|
| round1 | 15 / 15 | 100 giữ / 0 chỉnh / 0 đổi lớp / 0 thêm / 1 xóa | d19_191.jpg — model tạo box gần trùng lặp (IoU > 0.90), phân vân giữa hai vùng sát nhau của cùng một xe |
| round2 | 15 / 15 | 67 giữ / 0 chỉnh / 0 đổi lớp / 0 thêm / 1 xóa | d19_244.jpg — model detect một box car với confidence ~0.5, phân vân vì xe bị che khuất một phần bởi xe khác |

Nếu đã hoàn thành vòng 3, thêm một dòng vào bảng.

## 4. Phân tích

- **So sánh model sau train với baseline COCO**: Baseline COCO (không train) đạt mAP50=0.901, trong khi model round2 (50 ảnh train) đạt mAP50=0.825. mAP50 giảm 0.076 so với baseline. Nguyên nhân chính: baseline dùng toàn bộ weight COCO đã train trên hàng triệu ảnh đa dạng, còn model fine-tune chỉ có 50 ảnh dashcam nên dễ bị overfitting trên tập train nhỏ. Precision giảm mạnh (0.867→0.715) cho thấy model tạo nhiều false positive hơn. Recall tăng nhẹ (0.817→0.846) nhờ model học được đặc trưng cụ thể của dashcam.
- **Lớp cải thiện và kém nhất**: Truck cải thiện nhiều nhất từ round0 (AP50=0.616) lên round2 (AP50=0.688), do có thêm mẫu truck trong training data. Pedestrian dao động mạnh (0.919→0.822→0.905) do số lượng mẫu pedestrian ít (11 GT trong test) nên kết quả nhạy cảm với từng dự đoán đúng/sai. Car ổn định nhất (AP50 ~0.88-0.90) nhờ chiếm đa số mẫu.
- **Lỗi theo ID ảnh**: Bỏ sót (FN): d19_042.jpg — model không phát hiện pedestrian nhỏ ở xa (box GT: 368-380 x, chỉ ~12px rộng), giả thuyết: pedestrian quá nhỏ và bị lẫn vào nền. Nhận nhầm (FP): d19_068.jpg — ảnh không có xe nào trong GT nhưng model dự đoán car, giả thuyết: có vật thể giống xe ở xa (cột đèn, biển báo) gây nhầm lẫn.
- **Ảnh model chọn vs vòng 0**: Vòng 0 chọn ngẫu nhiên, đa dạng route. Từ vòng 1, model chọn ảnh theo uncertainty — ưu tiên ảnh có nhiều box confidence ~0.5 (phân vân nhất). Scores.csv cho thấy ảnh được chọn có uncertainty 0.90-0.97, cao hơn nhiều so với trung bình. Kết quả: ảnh model chọn thường chứa nhiều xe chen chúc, xe bị che khuất, hoặc cảnh phức tạp — đúng là vùng model cần học thêm.

Tìm dự đoán theo ID trong `results/roundN/test_predictions.csv`. Trong `preview.jpg`, box xanh là nhãn test và box đỏ là dự đoán. CSV và preview chỉ hiện dự đoán có độ tin cậy từ 0,25. AP50 còn tính dự đoán dưới ngưỡng này.

Nếu `fn = 0` (bỏ sót) hoặc `fp = 0` (nhận nhầm) trong `metrics.json`, ghi `N/A` cho loại lỗi tương ứng, ví dụ `N/A (FP = 0)`.

## 5. Giới hạn

- **Giới hạn bộ test**: 30 ảnh từ 3 route (R04, R05, R06) không đại diện cho mọi điều kiện giao thông. Kết quả có thể khác đáng kể nếu test trên route khác (thời tiết, ánh sáng, mật độ xe). Với chỉ 10 truck và 11 pedestrian trong test, AP50 của hai lớp này có phương sai cao — thay đổi 1-2 TP/FP có thể dao động AP50 hàng chục phần trăm.
- **Dừng ở vòng 2** (50 ảnh train). Lý do: đã hoàn thành 3 vòng labeling (round0-round2) theo yêu cầu bài lab, model round2 cho thấy xu hướng truck AP50 cải thiện dần. Nếu có thêm hai giờ: (1) train round3 với 15 ảnh đã được chọn sẵn trong selections/round3.txt, (2) tăng epochs lên 50 thay vì 10 để model hội tụ tốt hơn, (3) thử unfreeze thêm layer để model học feature mới thay vì chỉ dùng đầu phát hiện.
