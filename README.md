# YOLO + ByteTrack: KF, EKF, UKF và PF

Chương trình theo dõi phương tiện trong video, dùng YOLO để phát hiện và ByteTrack để duy trì ID. Có bốn lựa chọn bộ lọc chuyển động: KF, EKF, UKF và PF Cartesian 100 hạt.

## Cài đặt

Python 3.11, Windows hoặc Linux. Cài PyTorch phù hợp GPU/CPU của máy, sau đó:

```bash
pip install -r requirements.txt
```

## Chạy

```bash
python app.py --source video.mp4 --filter kf --frames 50
python app.py --source video.mp4 --filter ekf --frames 50
python app.py --source video.mp4 --filter ukf --frames 50
python app.py --source video.mp4 --filter pf --frames 50
```

Nếu chưa chỉ định `--weights`, lần chạy đầu tải YOLOv8n COCO vào `models/` và cần Internet. Muốn dùng mô hình riêng:

```bash
python app.py --source video.mp4 --weights models/custom.pt --filter ukf
```

`--classes` nhận ID lớp trong chính checkpoint; mặc định tự tìm lớp phương tiện theo tên, nên COCO và mô hình năm lớp có thể có ID khác nhau. `--device cpu` để chạy CPU; `--no-show` để chỉ xuất kết quả; `--fps 25` khi đầu vào là thư mục ảnh. Nhấn `q` để dừng hoặc `SPACE` để tạm dừng cửa sổ.

PF dùng kernel C float64: Windows cần Visual Studio C++ Build Tools, Linux cần `cc` hoặc `gcc`. Chương trình tự dựng kernel khi chạy PF lần đầu; KF/EKF/UKF không cần trình biên dịch. Không kèm binary phụ thuộc máy.

## Đầu ra

Mỗi lượt ghi một thư mục riêng trong `outputs/`: video có hộp và ID, `data/` chứa MOT, `data_cls/` chứa lớp, `timing/` và `pipeline/` chứa thời gian xử lý, `run_meta.json` ghi tham số và mã băm mô hình. Không ghi đè thư mục đã có.

## Mã nguồn

| Vị trí | Vai trò |
|---|---|
| app.py | Điểm vào và tham số chạy |
| src/track_video_file.py | Đọc video/ảnh, suy luận và hiển thị |
| src/run_tracking.py | Vòng lặp theo dõi dùng chung |
| src/tracker_ctrv.py | Tích hợp bộ lọc vào ByteTrack |
| src/ekf_ctrv.py, ukf_ctrv.py | EKF, UKF và mô hình CTRV |
| src/pf_ctrv.py, rbpf_ctrv.py, particle/ | Bộ lọc hạt và kernel C |
| src/association/ | Hàm chi phí liên kết tùy chọn |
| configs/ | Cấu hình của bốn bộ lọc |
| third_party/ | Phần tracker NumPy và giấy phép upstream |

Repo công khai chứa mã chạy hệ thống, không kèm luận văn, dữ liệu, checkpoint mixed5, bảng kết quả hoặc hồ sơ nghiên cứu. Tự cung cấp video và trọng số riêng nếu muốn dùng lại điều kiện thực nghiệm. Kết quả với YOLOv8n COCO mặc định không đại diện cho kết quả của checkpoint mixed5.

Môi trường Jetson/TensorRT không nằm trong bản ứng dụng PC này. Phần tracker NumPy được giữ trong `third_party/ultralytics_trackers`, kèm provenance và bản giấy phép AGPL-3.0-or-later đầy đủ. Thư viện cài qua pip có giấy phép riêng.

## Ghi chú cho người phát triển tiếp

README này là điểm đọc chung của repo. Các tệp Python/YAML là mã và cấu hình; các LICENSE/PROVENANCE giữ thông tin thư viện upstream.

Luồng chính: `app.py` kiểm đầu vào và chọn bộ lọc → `track_video_file.py` đọc ảnh/video và gọi YOLO → `det_cache.filter_dets` lọc hộp → `run_tracking.track_video` cập nhật tracker → bộ lọc dự đoán/hiệu chỉnh → ghi hộp, lớp và ID. `tracker_ctrv.py` cung cấp các lớp quỹ đạo; `ul_backend.py` chọn lớp ByteTrack nền. Các adapter dữ liệu trong `mot_datasets` cung cấp FrameRef và giao diện chuỗi ảnh, không mang theo dữ liệu.

Các bộ lọc nhận cùng dạng phép đo hộp tâm, tỷ lệ và chiều cao. KF dùng trạng thái tuyến tính; EKF/UKF dùng CTRV; PF lấy mẫu tốc độ quay và giữ các trạng thái Gaussian có điều kiện. `particle/gaussian.py` chuyển điểm tin cậy hiện tại vào nhiễu đo của KF/EKF/UKF. `particle/confidence.py` cùng `predicted_noise.py` làm phần tương ứng cho PF. Không bỏ các context manager này khi đổi điểm vào nếu muốn giữ cùng đường xử lý hiện tại.

Mặc định lọc detection có điểm **>0,25**, giữ tối đa 300 hộp; tracker high/low/new là 0,25/0,1/0,25 và match 0,8. Vì lọc trước tracker ở 0,25, vùng điểm 0,1–0,25 không được chuyển vào vòng ghép thấp của ByteTrack trong cấu hình này. Buffer hiệu lực quy đổi từ 1,2 giây theo FPS đầu vào; các khoảng thời gian đi qua được cập nhật theo bước. Các ngưỡng trong YAML và ngưỡng lọc đầu vào là hai vị trí khác nhau.

ID là cục bộ trong từng lượt chạy. Tạo tracker mới và reset bộ đếm cho mỗi video; không nối hai video bằng cùng instance. PF dùng `--seed` (mặc định 0); so sánh các biến thể bằng cùng đầu vào, mô hình và điều kiện lọc. Không đổi tên kết quả COCO thành mixed5 và không lấy điểm một đoạn ngắn để đại diện cho toàn tập.

MOT xuất 7 cột: `frame,id,left,top,width,height,conf`; frame bắt đầu 1. `data_cls` lưu lớp theo frame/ID. Các thông số thời gian nằm trong CSV và metadata; FPS có hoặc không khởi tạo/warm-up là hai phạm vi khác nhau. Dữ liệu đầu vào hoặc trọng số riêng không được commit; thư mục outputs là sản phẩm máy sinh.

Để thêm bộ lọc: viết lớp lọc/quỹ đạo tương thích, đăng ký `tracker_type` ở `run_tracking.tracker_registry` hoặc `tracker_ctrv.register`, thêm YAML và lựa chọn CLI trong app.py. Giữ hợp đồng hộp dự đoán và vòng đời liên kết. Kiểm số hữu hạn, reset ID, frame trống, bước thời gian và tính xác định khi cố định seed trước khi so điểm tracking. Chỉ thay tham số của phép so khi ghi rõ điều kiện mới.

Đường chạy được kiểm trên Windows/Python 3.11 với Ultralytics 8.4.141, PyTorch 2.6.0+cu124; Linux có nhánh dựng kernel C nhưng chưa được chạy trên máy Linux trong lượt công bố này. PF native cần thư viện phù hợp nền tảng; nếu compiler không có, dùng KF/EKF/UKF trước hoặc cài compiler. Lần khởi tạo CUDA đầu tiên thường chậm hơn các frame tiếp theo.

Phần mở rộng dataset, backend NumPy và các tùy chọn liên kết vẫn là mã hỗ trợ. Điểm vào công khai được hỗ trợ ở đây là `app.py` với video hoặc thư mục ảnh. Không có giao diện Jetson, bộ chạy huấn luyện hay công cụ chấm HOTA toàn tập trong bản runtime tối giản này.

## Kiểm tra sau khi sửa mã

```bash
python -m unittest discover -s tests -v
```

Bộ kiểm tra tạo chuỗi hộp tổng hợp, có hai frame trống; xác nhận ID liên tục, reset ID giữa hai lượt chạy, kết quả hữu hạn và tái lập khi cố định seed cho bốn bộ lọc. Không cần dataset hoặc trọng số. Test PF sẽ báo skip nếu không dựng được kernel C; khi cần kiểm PF, cài compiler rồi chạy lại. Bộ kiểm này xác minh hành vi phần mềm, không thay phép đánh giá HOTA toàn tập.
