# Báo cáo Day 19 · Active learning

## 1. Dữ liệu

- **Weight khởi tạo:** `yolo26n.pt` (giữ cố định qua baseline và cả ba vòng train; cấu hình 50 epoch, `imgsz=640`, `freeze=23`).
- **Số ảnh test và số box theo từng lớp:** 30 ảnh (`data/test/images/`), tổng 86 box gồm `car`: 71, `truck`: 6, `pedestrian`: 9.
- **Cách tôi chọn 20 ảnh vòng 0 và lý do:** Dùng lệnh `python tools/al.py init --seed 42` để lấy 20 ảnh trải đều các đoạn ghi trong pool (`selections/round0.txt`), đảm bảo các ảnh cùng đoạn ghi cách nhau ít nhất 3 giây. Cách chọn này giúp tập train khởi đầu bao phủ đa dạng bối cảnh ánh sáng, góc đường và mật độ phương tiện thay vì dồn vào một đoạn đường duy nhất.
- **Quy ước tôi tự thêm khi gán nhãn:** Tuân thủ chặt [docs/GUIDELINE.md](docs/GUIDELINE.md), đặc biệt nhất quán loại bỏ xe buýt/shuttle ở mép ảnh (như `d19_184`), gán pickup thùng tiêu chuẩn là `car`, không gán các box có chiều cao dưới 16 px (màu cam trong editor) và vẫn duyệt ảnh 0 box khi không có vật đạt tiêu chí.

## 2. Kết quả từng phase

**AP50** đo chất lượng phát hiện của từng lớp ở ngưỡng [IoU](docs/GUIDELINE.md#2-cách-vẽ-box) 0,50. **mAP50** là trung bình AP50 của các lớp có nhãn trong bộ test.

| Model | Ảnh train | mAP50 | Precision | Recall | F1 | AP50 car | AP50 truck | AP50 pedestrian |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| baseline | 0 | 0.750 | 0.765 | 0.872 | 0.815 | 0.878 | 0.549 | 0.823 |
| round0 | 20 | 0.829 | 0.889 | 0.744 | 0.810 | 0.897 | 0.752 | 0.838 |
| round1 | 35 | 0.891 | 0.819 | 0.895 | 0.856 | 0.929 | 0.897 | 0.846 |
| round2 | 50 | 0.910 | 0.814 | 0.919 | 0.863 | 0.930 | 0.929 | 0.871 |

## 3. Từng vòng active learning

| Vòng | Số ảnh đã duyệt / số ảnh được chọn | Số box giữ / chỉnh / đổi lớp / thêm / xóa | ID ảnh bất định tiêu biểu và vì sao model phân vân |
|---|---:|---|---|
| round1 | 15 / 15 | 53 / 1 / 0 / 13 / 4 | `d19_239` (độ bất định 0,908): ngã tư có nhiều xe ở xa lẫn trong bóng cây bên trái, xe SUV đỗ che khuất một phần xe tải trắng bên phải và người đi bộ bị cắt sát mép phải, nên model không chắc ranh giới và độ tin cậy của nhiều box. |
| round2 | 15 / 15 | 43 / 0 / 0 / 6 / 3 | `d19_207` (độ bất định 0,841): cảnh ngược sáng chiều tà, bóng cây đổ dài ngang đường, có xe bị cắt ở mép trái và dãy xe đỗ bên lề phải bị cột đèn/tán cây che khuất một phần, làm độ tin cậy dự đoán dao động quanh ngưỡng 0,5. |

## 4. Phân tích

- **So sánh model sau train với baseline COCO:** Sau 50 ảnh train (round2), `mAP50` tăng đều qua từng vòng từ `0.750` (baseline) → `0.829` (round0) → `0.891` (round1) → `0.910` (round2), tức tăng tổng cộng **+0.160**. Cả ba lớp đều cải thiện so với baseline: `car` tăng từ `0.878` lên `0.930` (+0.052), `truck` tăng từ `0.549` lên `0.929` (+0.380), và `pedestrian` tăng từ `0.823` lên `0.871` (+0.048). `Recall` tăng từ `0.872` (baseline) sau khi giảm tạm thời ở round0 (`0.744`) lên `0.919` ở round2, kéo `F1` tăng từ `0.815` lên `0.863`.
- **Lớp nào cải thiện nhiều nhất, lớp nào kém nhất và vì sao?**
  - **Cải thiện nhiều nhất:** `truck` (+0.380 AP50, từ `0.549` lên `0.929`). Ở baseline COCO, model có tới 9 nhận nhầm (`FP = 9`) do định nghĩa `truck` của COCO khác với guideline (COCO thường gán pickup thùng chuẩn hoặc xe lớn thành `truck`). Khi fine-tune bằng nhãn theo đúng guideline, `FP` của `truck` giảm mạnh xuống còn 3 ở round2 và giữ `Recall = 1.0` (`TP = 6, FN = 0`).
  - **Kém nhất:** `pedestrian` (AP50 = `0.871`, thấp nhất trong 3 lớp ở round2; `Recall = 0.667`, bỏ sót 3/9 người). Nguyên nhân là số mẫu `pedestrian` trong tập train rất ít (chỉ 12 box trên 50 ảnh train: 4 ở round0, 5 ở round1, 3 ở round2), đồng thời người đi bộ trên ảnh 480 × 300 có kích thước nhỏ và dễ lẫn vào bóng râm/hàng cây.
- **Lỗi theo ID ảnh (trên `results/round2/test_predictions.csv` ở ngưỡng `conf >= 0.25`):**
  - **Bỏ sót (FN):** `d19_042` bỏ sót 1 `pedestrian` (cao 32 px). Giả thuyết: người đi bộ đứng trong vùng bóng râm rất tối dưới hàng cây bên phải đường (gần biển báo STOP), độ tương phản với nền tối thấp và lớp `pedestrian` có ít mẫu train trong điều kiện bóng râm.
  - **Nhận nhầm (FP):** `d19_184` nhận nhầm 2 box `truck` (`conf = 0.39` tại `x1=0.2..25.1` và `conf = 0.27` tại `x1=0.0..45.0`). Giả thuyết: ở sát mép trái ảnh là phần thân một chiếc xe buýt trắng bị cắt; theo guideline xe buýt phải bỏ hẳn, nhưng vì hình dáng thân hộp lớn gần giống thùng xe tải và ít mẫu âm về xe buýt bị cắt mép trong tập train nên model vẫn dự đoán thành `truck` ở độ tin cậy thấp.
- **Ảnh model chọn khác gì so với ảnh tôi tự chọn ở vòng 0?** Ảnh vòng 0 lấy đều theo đoạn ghi nên có mật độ vật thể thấp hơn (trung bình **1,75 box/ảnh**, gồm 4 ảnh trống 0 box). Ngược lại, ảnh model chọn qua uncertainty sampling ở vòng 1 và vòng 2 tập trung vào các khung hình đông đúc và khó hơn hẳn: vòng 1 trung bình **4,47 box/ảnh** (0 ảnh trống) và vòng 2 trung bình **3,27 box/ảnh**, thường chứa xe đỗ san sát, bị che khuất một phần, ngược sáng hoặc vật thể cắt mép ảnh. Nhờ bổ sung đúng các mẫu khó này, số lượng sửa đổi pre-label cũng giảm rõ từ vòng 1 (thêm 13, xóa 4, chỉnh 1) xuống vòng 2 (thêm 6, xóa 3, chỉnh 0).

## 5. Giới hạn

- **Bộ test 30 ảnh từ ba đoạn ghi giới hạn cách diễn giải kết quả như thế nào?** Cỡ mẫu test nhỏ, đặc biệt `truck` chỉ có 6 box và `pedestrian` chỉ có 9 box, nên chỉ cần lệch 1–2 dự đoán đúng/sai cũng làm AP50 của các lớp này dao động mạnh. Ngoài ra, 30 ảnh chỉ đến từ 3 đoạn ghi nên chưa đại diện hết các điều kiện lái xe khác (ban đêm, mưa, đường cao tốc hay khu đông người đi bộ); vì vậy không nên xem `mAP50 = 0.910` là độ chính xác tổng quát ngoài thực tế.
- **Tôi dừng ở vòng nào, vì sao và sẽ làm gì nếu có thêm hai giờ?** Tôi dừng ở **round2** (50 ảnh train) vì đã hoàn thành đủ các vòng bắt buộc trong rubric và mAP50 đã tăng ổn định lên `0.910` với mức sửa pre-label giảm mạnh. Nếu có thêm hai giờ, tôi sẽ thực hiện tiếp **round3** (dùng `selections/round3.txt` và `prelabels/round3.xml`), đồng thời ưu tiên bổ sung thêm mẫu `pedestrian` trong bóng râm và mẫu âm có xe buýt bị cắt mép để cải thiện recall của `pedestrian` và giảm FP của `truck`.
