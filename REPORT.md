# Báo cáo Day 19 · Active learning

Giữ các đề mục và điền nội dung vào từng chỗ trống. Nếu chưa có dữ liệu, điền `N/A` và lý do. Giữ thông tin cá nhân ngoài báo cáo.

## 1. Dữ liệu

- **Weight khởi tạo**: `yolo26n.pt` (COCO pretrained, Ultralytics 8.4.215, torch 2.14.1). Mọi vòng dùng cùng cấu hình: 50 epoch, `imgsz` 640, `batch` 8, `freeze` 23, AdamW `lr0` 0,001, `seed` 19 (theo `results/roundN/metrics.json`).
- **Số ảnh test và số box theo từng lớp** (`car`, `truck`, `pedestrian`): 30 ảnh từ 3 đoạn ghi R04, R05, R06 (mỗi đoạn 10 ảnh), tổng 91 box: `car` 71, `truck` 13, `pedestrian` 7. Có 3 ảnh không có vật đạt tiêu chí (d19_068, d19_139, d19_267). SHA-256 nhãn test: `9f01e7cc4e6e90f89ff4c4f8b784a67fdf79edac621f14870ca6039e27096789`, chốt ở commit `89706db` trước mọi kết quả.
- **Cách tôi chọn 20 ảnh vòng 0 và lý do**: chọn trải đều trên cả 7 đoạn ghi của pool: R01, R02, R03, R07, R08, R09 mỗi đoạn 3 ảnh, R10 2 ảnh. Trong mỗi đoạn, chọn các mốc thời gian cách xa nhau (ví dụ R08 lấy t = 19 s, 50,75 s, 58 s; R09 lấy t = 601 s, 841,5 s, 1082 s). Lý do: tập train đầu tiên nhỏ, nên cần phủ càng nhiều bối cảnh càng tốt (đường phố có xe đỗ, ngã tư, ánh sáng khác nhau). Ba đoạn ngắn R02, R09, R10 chỉ có 6 ảnh mỗi đoạn trong pool nên tôi lấy luôn để không bỏ sót bối cảnh của chúng. Nhãn vòng 0: 42 box (`car` 29, `truck` 8, `pedestrian` 5).
- **Quy ước tôi tự thêm khi gán nhãn** (kèm ID ảnh nếu có): không thêm quy ước riêng, chỉ áp dụng guideline. Các trường hợp hay gặp: pickup thùng thấp có giá nóc gán `car` (d19_037); xe/người cao dưới 16 px thì bỏ; ảnh test không có vật đạt tiêu chí vẫn duyệt với 0 box (d19_068, d19_139, d19_267).

## 2. Kết quả từng phase

Dán bảng từ `results/summary.md` sau khi chạy `python3 tools/al.py summary`.

**AP50** đo chất lượng phát hiện của từng lớp ở ngưỡng [IoU](docs/GUIDELINE.md#2-cách-vẽ-box) 0,50. **mAP50** là trung bình AP50 của các lớp có nhãn trong bộ test. Dấu `–` nghĩa là chỉ số chưa xác định, chẳng hạn AP50 của một lớp không có nhãn test.

| Model | Ảnh train | mAP50 | Precision | Recall | F1 | AP50 car | AP50 truck | AP50 pedestrian |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| baseline | 0 | 0.457 | 0.673 | 0.725 | 0.698 | 0.743 | 0.147 | 0.483 |
| round0 | 20 | 0.451 | 0.660 | 0.703 | 0.681 | 0.766 | 0.221 | 0.367 |
| round1 | 35 | 0.441 | 0.660 | 0.703 | 0.681 | 0.754 | 0.157 | 0.413 |
| round2 | 50 | 0.480 | 0.663 | 0.758 | 0.708 | 0.764 | 0.230 | 0.445 |

TP / FP / FN theo lớp (từ `metrics.json`, ngưỡng confidence 0,25):

| Model | car (gt 71) | truck (gt 13) | pedestrian (gt 7) |
|---|---|---|---|
| baseline | 58 / 17 / 13 | 4 / 11 / 9 | 4 / 4 / 3 |
| round0 | 58 / 13 / 13 | 5 / 19 / 8 | 1 / 1 / 6 |
| round1 | 57 / 16 / 14 | 4 / 14 / 9 | 3 / 3 / 4 |
| round2 | 61 / 16 / 10 | 5 / 16 / 8 | 3 / 3 / 4 |

Nhận xét: mAP50 đi xuống nhẹ ở round0 và round1 (0,457 → 0,451 → 0,441) rồi tăng lên 0,480 ở round2, cao hơn baseline 0,023. Mức thay đổi nhỏ so với độ nhiễu của một bộ test 91 box (xem mục 5).

## 3. Từng vòng active learning

Dùng số ảnh trong `selections/roundN.txt` làm mẫu số. Lấy số box từ `labels/roundN.edits.json`. Nếu còn ảnh chưa duyệt, ghi lý do.

Điểm bất định của một ảnh là trung bình `1 − |2c − 1|` của 3 box bất định nhất, cao nhất khi confidence ≈ 0,5 (`tools/core.py`).

| Vòng | Số ảnh đã duyệt / số ảnh được chọn | Số box giữ / chỉnh / đổi lớp / thêm / xóa | ID ảnh bất định tiêu biểu và vì sao model phân vân |
|---|---:|---|---|
| round1 | 15 / 15 | 37 / 14 / 3 / 6 / 16 (70 box gợi ý → 60 box sau khi duyệt) | **d19_086** (0,943, 10 box ở conf ≥ 0,05): cảnh ngược sáng lúc hoàng hôn, nhiều xe nhỏ ở xa và một xe tải hộp trắng lẫn với xe con, nên model phân vân cả có vật hay không lẫn `car`/`truck`. **d19_191** (0,909): có một xe khung hở kiểu xe tiện ích ở giữa đường, không giống hẳn `car` hay `truck`. **d19_085** (0,882, 11 box): nhiều xe đỗ chồng nhau. Lỗi gợi ý phổ biến nhất là `truck` thừa: 20 box `truck` gợi ý, nhiều box bị xóa hoặc đổi lớp. |
| round2 | 15 / 15 | 32 / 7 / 2 / 2 / 9 (50 box gợi ý → 43 box sau khi duyệt) | **d19_117** (0,872): ngã tư rộng, nhiều xe nhỏ ở xa và bãi đỗ xe phía sau, box ở xa có confidence quanh 0,5. **d19_151** (0,845) và **d19_207** (0,824): xe ở xa và vùng bóng râm, model gợi ý dư (d19_207 gợi ý 4 `car`, giữ 2). **d19_219**: model gợi ý 3 `car`, sau khi duyệt có 2 `truck`, 1 `car`, cho thấy model vẫn lẫn `car`/`truck`. d19_048 có 0 box gợi ý và 0 box sau khi duyệt. |

Vòng 3: model đã chọn 15 ảnh (`selections/round3.txt`, nhãn gợi ý ở `prelabels/round3.xml`). Tôi chưa gán vòng này (0 / 15), xem mục 5.

Số lần sửa giảm từ vòng 1 sang vòng 2: tỷ lệ box gợi ý giữ nguyên tăng từ 37/70 = 53% lên 32/50 = 64%, số box xóa giảm từ 16 xuống 9. Nhãn gợi ý đã sát hơn sau mỗi vòng train.

## 4. Phân tích

- **So sánh model sau train với baseline COCO** (dùng AP50 theo từng lớp nếu có): model round2 so với baseline:
  - `car`: 0,743 → 0,764 (+0,021). Recall 0,817 → 0,859 (TP 58 → 61, FN 13 → 10), precision 0,773 → 0,792.
  - `truck`: 0,147 → 0,230 (+0,083). TP 4 → 5 nhưng FP tăng 11 → 16, precision vẫn chỉ 0,24.
  - `pedestrian`: 0,483 → 0,445 (−0,038). TP 4 → 3. Ở round0 lớp này giảm mạnh (0,367, recall 1/7) rồi hồi lại dần qua round1, round2.
  - mAP50: 0,457 → 0,480 (+0,023). Recall chung 0,725 → 0,758.
- **Lớp nào cải thiện nhiều nhất, lớp nào kém nhất và vì sao?**
  - Cải thiện nhiều nhất về AP50 là `truck` (+0,083), nhưng nó vẫn là lớp kém nhất (0,230). Có ba lý do. (1) Ranh giới `car`/`truck` theo guideline khác COCO: COCO coi pickup là `truck`, guideline coi pickup thùng thấp là `car`. 50 ảnh train (33 box `truck`) không đủ để model học lại ranh giới này, nhất là khi backbone bị freeze. (2) Bộ test chỉ có 13 box `truck`, mỗi box đúng/sai làm AP thay đổi nhiều. (3) Một số nhãn `truck` trong test có vẻ bị sai (xem mục lỗi bên dưới và mục 5).
  - `pedestrian` là lớp duy nhất giảm so với baseline. Tập train chỉ có 13 box `pedestrian` trên 50 ảnh, và vòng 1, 2 model gần như không chọn ảnh có người (ảnh được chọn do bất định `car`/`truck`). Fine-tune nghiêng về xe nên model mất một phần khả năng nhận người của COCO. Với 7 box test, một người bị sót làm recall giảm 0,14.
  - `car` tăng ổn định nhờ là lớp nhiều dữ liệu nhất (99 box train).
- **Lỗi theo ID ảnh** (model round2, `results/round2/test_predictions.csv`, conf ≥ 0,25):
  - *Bỏ sót* (FN `pedestrian` = 4): **d19_266**, người đang cúi xuống xếp vali cạnh đuôi SUV mở cốp, box test (278, 146)–(298, 189). Cả bốn model (baseline, round0, round1, round2) đều sót người này. Giả thuyết: tư thế cúi người khác hẳn người đứng/đi, thân người bị xe và vali che một phần, lại sát một vật lớn; tập train chỉ có 13 box `pedestrian` và không có tư thế này.
  - *Nhận nhầm* (FP `truck` = 16): **d19_267**, ảnh test có 0 box, nhưng model dự đoán `truck` conf 0,52 tại (384, 152)–(453, 211). Vị trí này là dãy thùng rác màu tối đặt trên vỉa hè. Giả thuyết: khối hộp tối, cao, xếp liền nhau giống đuôi thùng xe tải nhìn từ sau. Lỗi có từ baseline (0,26) và tăng confidence sau fine-tune (0,43 → 0,52), có thể vì tập train nhiều đuôi xe tải thùng kín.
  - *Nhầm lớp* (vừa FP vừa FN): **d19_037**, pickup trắng có giá nóc, nhãn test `car` theo guideline, model dự đoán `truck` conf 0,84 (IoU 0,77). Đây là lỗi kế thừa từ COCO: baseline đã dự đoán `truck` 0,89 và fine-tune chưa sửa được. Lỗi tương tự ở d19_070, d19_168, d19_220.
- **Ảnh model chọn khác gì so với ảnh tôi tự chọn ở vòng 0?**
  - Vòng 0 tôi chọn theo độ phủ: đều trên 7 đoạn ghi (3/3/3/3/3/3/2 ảnh), không biết ảnh nào khó.
  - Model chọn theo độ bất định nên dồn vào một số đoạn: vòng 1 có 6/15 ảnh từ R07; vòng 2 có 6/15 ảnh từ R03. Ảnh model chọn đông vật hơn (4–11 box ở conf ≥ 0,05), nhiều xe nhỏ ở xa, ngược sáng hoặc bóng râm, và nhiều trường hợp lẫn `car`/`truck`.
  - Ảnh model chọn cho nhiều nhãn hơn trên mỗi ảnh: 4,0 box/ảnh ở vòng 1 và 2,9 box/ảnh ở vòng 2, so với 2,1 box/ảnh ở vòng 0. Vòng 1 cũng thêm 16 box `truck` so với 8 ở vòng 0. Đổi lại, model hầu như bỏ qua ảnh có người, nên `pedestrian` không được bổ sung (vòng 1: 5 box, vòng 2: 3 box).
  - Hiệu quả trên test chỉ thấy ở vòng 2 (+0,039 mAP so với round1). Vòng 1 làm mAP giảm, nên với số ảnh nhỏ như này tôi chưa đủ bằng chứng để nói chọn theo bất định tốt hơn chọn ngẫu nhiên hay chọn theo độ phủ.

Tìm dự đoán theo ID trong `results/roundN/test_predictions.csv`. Trong `preview.jpg`, box xanh là nhãn test và box đỏ là dự đoán. CSV và preview chỉ hiện dự đoán có độ tin cậy từ 0,25. AP50 còn tính dự đoán dưới ngưỡng này.

Nếu `fn = 0` (bỏ sót) hoặc `fp = 0` (nhận nhầm) trong `metrics.json`, ghi `N/A` cho loại lỗi tương ứng, ví dụ `N/A (FP = 0)`.

## 5. Giới hạn

- **Bộ test 30 ảnh từ ba đoạn ghi giới hạn cách tôi diễn giải kết quả như thế nào?**
  - Bộ test lấy từ R04, R05, R06; pool (và mọi ảnh train) lấy từ 7 đoạn khác. Kết quả đo khả năng tổng quát sang đoạn ghi mới, nhưng chỉ là 3 bối cảnh, nên không đại diện cho mọi điều kiện đường.
  - Số box nhỏ: 13 `truck` và 7 `pedestrian`. Một box đúng/sai làm recall `pedestrian` đổi 0,14 và recall `truck` đổi 0,08. Các chênh lệch mAP giữa các vòng (0,01–0,04) nằm trong mức nhiễu này, nên tôi chỉ coi xu hướng của `car` là đáng tin.
  - Ảnh trong cùng đoạn ghi giống nhau nhiều, nên 30 ảnh không phải 30 mẫu độc lập.
  - **Nhãn test có lỗi.** Khi đọc lỗi theo ID sau khi có kết quả, tôi thấy một số nhãn test sai lớp hoặc thiếu box: d19_253 (xe con trắng bị gán `pedestrian`, hai người đi bộ bị gán `car`/`truck`, xe tải Penske gán `car`, xe con đỏ gán `truck`); d19_084 và d19_096 (xe sedan gán `truck`); d19_266 (người đứng sau xe, khoảng x 346–363, gán `car`); d19_214 (sót xe con bị cắt ở mép phải). Ở những chỗ này dự đoán của model thường đúng hơn nhãn, nên AP50 của cả ba lớp, nhất là `truck` và `pedestrian`, bị thấp hơn thực tế. Theo quy tắc, tôi giữ nguyên bộ test sau khi đã thấy kết quả. Lần sau tôi sẽ duyệt lại bộ test lượt thứ hai, tập trung vào lớp của từng box, trước khi chốt.
- **Tôi dừng ở vòng nào, vì sao và sẽ làm gì nếu có thêm hai giờ?**
  - Tôi dừng sau vòng 2 (50 ảnh train). Model đã chọn 15 ảnh cho vòng 3 và đã tạo nhãn gợi ý, nhưng tôi không đủ thời gian trong buổi lab để soát, train và đánh giá thêm một vòng, nên ưu tiên tổng hợp kết quả và hoàn thiện báo cáo. `models/final.pt` là model round2.
  - Nếu có thêm hai giờ: (1) làm vòng 3 với 15 ảnh đã chọn; (2) bổ sung có chủ đích ảnh có người đi bộ và pickup/van để sửa hai điểm yếu `pedestrian` và ranh giới `car`/`truck`, vì chọn theo bất định không tự lấy những ảnh này; (3) thử bỏ bớt `freeze` để model học lại ranh giới `car`/`truck`; (4) chạy một nhánh chọn ngẫu nhiên cùng số ảnh để so với active learning trên cùng bộ test.
