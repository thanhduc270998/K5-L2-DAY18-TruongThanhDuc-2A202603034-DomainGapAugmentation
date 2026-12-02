# Báo cáo Day 18

Giữ đúng bốn mục dưới đây. Mỗi mục cần ít nhất 80 ký tự văn xuôi. Bảng, tiêu đề và dòng gợi ý không được tính. Thay các dấu `…` ở chỗ cần điền.

Mã số: 2A202603034
Link fork GitHub: https://github.com/thanhduc270998/K5-L2-DAY18-TruongThanhDuc-2A202603034-DomainGapAugmentation.git
Nơi train và thiết bị (CPU/GPU): Colab T4 GPU

## 1. Dữ liệu và rà nhãn

> Ghi số box giữ, chỉnh, thêm và xóa từ lệnh `labels`. Nêu lỗi gán nhãn và một trường hợp khó quyết định. Dẫn ít nhất hai tên ảnh.

test: 102 car, 24 person · so với gán sẵn: giữ nguyên 121, chỉnh 3, thêm 2, xóa 19
train: 134 car, 14 person · so với gán sẵn: giữ nguyên 131, chỉnh 10, thêm 7, xóa 36

Khi xem lại từng ảnh, lỗi gặp nhiều nhất là model gán nhầm phần đầu xe/táp-lô của chính xe quay ở mép dưới ảnh thành car (nhiều ảnh ở tập train bị gán tới 2 box đè lên nhau như r047.jpg, r053.jpg, bên test có r019.jpg). Ngoài ra model hay gán người đang đi xe đạp thành person, ví dụ hai người đạp xe bên phải ảnh r011.jpg phải xóa đi. Một số chỗ vật bị che thì model bỏ sót hoặc vẽ sai khung: ở r053.jpg thiếu chiếc xe tải trắng khuất sau bụi cây bên trái, còn ở r058.jpg có mấy người đi bộ sát nhau và bị che mờ nửa thân trên nên model sót 3 người và cắt thiếu chiều cao 1 người. Vài ảnh khác bị vẽ trùng 2 box lên cùng một xe như r032.jpg, hoặc box ôm cả phần bị hàng rào che như r067.jpg nên phải kéo gọn lại.

Ca khó quyết định nhất là người trên vỉa hè bên phải ở ảnh r029.jpg. Người này đang ngồi trên xe đạp nhưng dừng chống chân xuống đất, hơi phân vân không biết nên tính là người đứng (person) hay người đi xe đạp. Cuối cùng mình xóa box này vì họ vẫn đang ngồi trên yên và cầm ghi-đông, giữ cho thống nhất với các ảnh đi xe đạp khác như r011.jpg.

## 2. Baseline và domain gap

> Lấy số liệu từ hàng `synth_only` trong `compare`. Điền AP50 synth trừ AP50 thật vào dòng dưới, làm tròn đến một chữ số thập phân. Dẫn tên ảnh có vật bị bỏ sót và nêu một khác biệt giữa ảnh thật với ảnh mô phỏng.

Domain gap (điểm AP50): 65.8

| Baseline | AP50 thật | AP50 car (ảnh thật) | AP50 person (ảnh thật) | AP50 synth |
|---|---:|---:|---:|---:|
| real_only | 46.0 | 62.4 | 29.6 | 77.5 |
| synth_only | 29.7 | 38.4 | 21.0 | 95.5 |

Model train thuần ảnh mô phỏng (`synth_only`) làm rất tốt trên tập `test_synth` (95.5 AP50) nhưng đem sang ảnh thật thì tụt mạnh còn 29.7 (domain gap lên tới 65.8 điểm, recall chỉ còn 25.4%). Mở ảnh `results/synth_only_misses.jpg` thấy model bỏ sót hàng loạt vật thể trên đường thật: ở `r028.jpg` model sót sạch 17/17 vật, từ chiếc SUV trắng rất gần ở mép phải đến hàng xe đỗ xa và 4 người đi bộ; ở `r015.jpg` cũng bỏ sót 9/10 vật gồm cả chiếc xe bán tải đi ngay phía trước, hai ô tô trắng đỗ sát lề phải và 3 người đi bộ dưới bóng cây bên trái; còn ở `r011.jpg` model bỏ sót cả chiếc xe tải thùng trắng bên làn trái.

Lý do chủ yếu là hai bộ ảnh khác nhau khá xa. Ảnh mô phỏng CARLA có bề mặt 3D mịn, màu sắc và ánh sáng khá đều, đường vắng và mỗi khung hình thường chỉ có 1–2 vật thể tách biệt rõ (nhiều ảnh chỉ có 1 người đi ngang đường hoặc đứng cạnh xe buýt, lại chia một nửa là cảnh đêm, mưa, sương). Trong khi đó ảnh thật toàn là đường ban ngày nắng gắt, vùng trời chói và bóng cây tối đan xen, có bóng phản chiếu trên kính lái, xe cộ và người đi bộ đông hơn, kích thước nhỏ ở xa và hay bị che khuất một phần, đồng thời có nhiều kiểu xe như bán tải hay xe tải thùng khác hẳn xe trong simulator.

## 3. Quá trình thử nghiệm

> Với mỗi lượt, ghi giả thuyết, thay đổi, kết quả và quyết định cho lượt sau. Nêu cách lọc và số ảnh mô phỏng đã dùng. Dẫn ảnh để nhận xét vật thể và box sau biến đổi.

Mình chạy lần lượt 6 thử nghiệm, mỗi lượt đổi một yếu tố để dễ nhìn xem thay đổi nào thật sự có ích.

Ở lượt `thu1`, mình trộn 30 ảnh thật (`real = 1`) với 200 ảnh mô phỏng lấy ngẫu nhiên (không lọc thời tiết) và chưa bật augmentation, đoán rằng thêm nhiều ảnh mô phỏng sẽ giúp model học thêm dáng xe và người. Kết quả AP50 trên ảnh thật tăng từ 46.0 lên 51.1 (+5.1 điểm), trong đó `car` lên 70.5 và precision lên 83.5, nhưng `person` chỉ nhích nhẹ lên 31.8 còn AP50 trên tập synth lại lên tận 99.8. Mở `results/thu1_batch.jpg` thì thấy ảnh mô phỏng áp đảo ảnh thật (200 so với 30), lại có nhiều cảnh đêm, mưa, sương trong khi ảnh thật toàn ban ngày.

Vì vậy sang `thu2`, mình lọc bỏ hết ảnh đêm, mưa và sương (`night = 0`, `rain = 0`, `fog = 0`, trong 448 ảnh gốc còn 112 ảnh đạt điều kiện), lấy 100 ảnh mô phỏng và lặp ảnh thật 3 lần (`real = 3`, thành 90 lượt ảnh thật) cho cân hai bên. Kết quả hơi bất ngờ là AP50 thật lại giảm xuống 47.4 (`car` tụt còn 62.9, `person` giữ 31.9). Có vẻ khi cắt bớt một nửa ảnh mô phỏng mà không có augmentation thì dữ liệu kém đa dạng hơn và model học thuộc 30 ảnh thật quá nhanh. Dù điểm thấp hơn `thu1`, tỉ lệ 90 thật + 100 synth ban ngày hợp lý hơn về bối cảnh nên mình giữ tập này để thử riêng augmentation ở lượt sau.

Ở `thu3`, mình giữ nguyên dữ liệu của `thu2` và chỉ bật augmentation đơn giản lúc train gồm lật ngang (`fliplr = 0.5`), chỉnh nhẹ màu/độ sáng (`hsv_h = 0.015`, `hsv_s = 0.4`, `hsv_v = 0.3`), dịch (`translate = 0.1`) và thu phóng (`scale = 0.3`), kỳ vọng sẽ đỡ học thuộc 30 ảnh thật và giúp model quen nhiều kích thước vật hơn. Kết quả tăng khá rõ: AP50 thật nhảy từ 47.4 lên 53.4 (vượt cả `thu1`), `car` lên 72.0, `person` lên 34.7 và recall lên 60.3. Xem `results/thu3_batch.jpg` (như `r061.jpg`, `r057.jpg`, `m068.jpg`) thì vật thể vẫn rõ nét, màu sắc tự nhiên và box bám sát vật sau khi biến đổi.

Lượt `thu4`, mình bật thêm augmentation nâng cao `mosaic = 0.7` trên nền `thu3` với giả thuyết ghép nhiều khung cảnh sẽ giúp nhận diện vật nhỏ và vật bị che tốt hơn. AP50 thật đạt 52.7, giảm nhẹ 0.7 điểm so với `thu3`, nhưng precision tăng mạnh từ 67.3 lên 76.3. Soi `results/thu4_batch.jpg` thấy các ô ghép 4 ảnh (như `r061.jpg`, `r052.jpg`, `train-s-03-0029.jpg`) giữ box khớp với phần nhìn thấy, chỉ có vài ô ảnh mô phỏng bị lặp cùng góc nhìn (như `m068.jpg`) và số bước 400 có vẻ hơi ít để tận dụng hết ảnh ghép.

Sang `thu5`, mình giữ cấu hình `thu4` và bật thêm augmentation offline cho 100 ảnh mô phỏng (`copies = 1`, `apply_to = "synth"`): dùng `style = "fda"` để mượn tông màu từ ảnh train thật và dán thêm vật nhỏ (`paste_car = 2`, `paste_person = 2`), mong kéo lớp `person` lên. Tuy nhiên AP50 thật lại tụt còn 48.5 (`person` xuống 29.9). Lúc mở `results/thu5_augmented.jpg` so trước và sau biến đổi thì thấy ngay vấn đề: phép FDA làm nhiều ảnh bị loang màu xanh lam, vàng và tím rất gắt ở bầu trời và mặt đường, trông giả hơn cả ảnh CARLA gốc; ở cặp ảnh đầu còn có hai ô tô dán chồng sát nhau ngay trước thân xe buýt nhìn khá gượng. Dù box dán vẫn đặt đúng vị trí, nhiễu màu cùng việc nâng tổng số ảnh lên 290 mà giữ nguyên 400 bước và `freeze = 10` làm model chưa hội tụ tốt.

Ở `thu6`, mình muốn kiểm tra xem nút thắt có nằm ở độ phân giải nhỏ (480) và việc khóa backbone (`freeze = 10`) hay không, nên giữ nguyên dữ liệu và augmentation của `thu5` nhưng tăng `imgsz` lên 640, mở khóa toàn bộ backbone (`freeze = 0`) và chạy 800 bước. Kết quả cải thiện mạnh nhất từ đầu đến giờ: AP50 thật vọt từ 48.5 lên 58.0, riêng `person` tăng từ 29.9 lên 44.1 và recall đạt 61.1. Xem `results/thu6_batch.jpg` thì các bản sao FDA (`m068_c1.jpg`, `m087_c1.jpg`) vẫn bị loang màu nhưng ảnh thật (`r052.jpg`) và box rõ hơn hẳn ở cỡ 640. Đối chiếu `results/thu6_misses.jpg` cũng thấy số vật bị bỏ sót giảm rõ rệt: `r015.jpg` chỉ còn sót 4/10 (bắt gần hết ô tô), `r020.jpg` còn sót 3/12, và `r028.jpg` đã bắt được chiếc SUV trắng lớn bên phải cùng vài xe tầm trung, chủ yếu vẫn sót xe quá nhỏ ở xa hoặc bị che nhiều.

## 4. Kết quả và kết luận

> Dán bảng từ `python scripts/lab.py compare`. Ghi cấu hình đã chọn, chênh lệch AP50 so với `real_only` và một giới hạn của việc chọn cấu hình trên cùng 24 ảnh thật.

| Thử nghiệm | Thật+Synth+Aug | Bước | imgsz | freeze | AP50 thật | car | person | Recall | Precision | AP50 synth |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| real_only | 30+0+0 | 400 | 480 | 10 | 46.0 | 62.4 | 29.6 | 54.0 | 68.7 | 77.5 |
| synth_only | 0+448+0 | 400 | 480 | 10 | 29.7 | 38.4 | 21.0 | 25.4 | 76.2 | 95.5 |
| thu6 | 90+100+100 | 800 | 640 | 0 | 58.0 | 71.9 | 44.1 | 61.1 | 74.8 | 96.2 |
| thu3 | 90+100+0 | 400 | 480 | 10 | 53.4 | 72.0 | 34.7 | 60.3 | 67.3 | 99.8 |
| thu4 | 90+100+0 | 400 | 480 | 10 | 52.7 | 70.8 | 34.6 | 56.3 | 76.3 | 100.0 |
| thu1 | 30+200+0 | 400 | 480 | 10 | 51.1 | 70.5 | 31.8 | 52.4 | 83.5 | 99.8 |
| thu5 | 90+100+100 | 400 | 480 | 10 | 48.5 | 67.1 | 29.9 | 55.6 | 71.4 | 100.0 |
| thu2 | 90+100+0 | 400 | 480 | 10 | 47.4 | 62.9 | 31.9 | 55.6 | 68.6 | 99.7 |

Mình chọn cấu hình `thu6` vì đạt AP50 trên 24 ảnh thật cao nhất là 58.0, tăng 12.0 điểm so với baseline `real_only` (46.0). Cụ thể, `car` tăng 9.5 điểm (từ 62.4 lên 71.9), `person` tăng mạnh nhất là 14.5 điểm (từ 29.6 lên 44.1), kéo cả recall (54.0 lên 61.1) lẫn precision (68.7 lên 74.8) cùng tăng. Nhìn lại các lượt chạy thì augmentation đơn giản (`thu3`) và việc nâng `imgsz = 640`, mở khóa `freeze = 0`, tăng 800 bước (`thu6`) mang lại cải thiện rõ nhất, còn phép `fda` bị loang màu nên nếu có thời gian chạy thêm mình sẽ thử bỏ `fda` trên nền `thu6`.

Tuy nhiên, việc so sánh và chọn cấu hình lặp đi lặp lại trên đúng 24 ảnh `test_real` có giới hạn khá rõ. Số ảnh ít, riêng lớp `person` chỉ có 24 box nên chỉ cần model bắt thêm hay sót 1–2 người là AP50 đã dao động vài điểm. Chọn cấu hình điểm cao nhất trên cùng tập 24 ảnh này cũng dễ bị khớp quá mức vào bối cảnh riêng của tập chọn (toàn ảnh ban ngày nắng ở cùng khu vực), chưa chắc giữ nguyên mức tăng +12.0 điểm khi chấm trên tập ảnh riêng của Coach. Ngoài ra tất cả các lượt đều chạy ở một `seed = 0` nên chưa kiểm chứng được độ ổn định nếu đổi seed huấn luyện.
