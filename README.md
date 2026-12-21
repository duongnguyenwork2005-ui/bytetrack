# Khóa luận: theo dõi phương tiện với ByteTrack trên Jetson Nano

**Nguyễn Hữu Thái Dương · Đại học Công nghệ, ĐHQGHN · Hướng dẫn: TS. Hoàng Gia Hưng**
**Kết quả bảo vệ: 9,25/10.**

Tên đề tài: *Nghiên cứu đánh giá hiệu năng các bộ lọc ước lượng trạng thái phi tuyến trong bài toán theo dõi phương tiện giao thông trên nền tảng nhúng Jetson Nano*.

Hệ thống dùng YOLO phát hiện phương tiện, ByteTrack duy trì ID và bốn cấu hình ước lượng chuyển động: KF, EKF, UKF, PF Cartesian 100 hạt. Kho này cung cấp bản khóa luận bổ sung sau bảo vệ, mã chạy video và mã nghiên cứu.

## Bắt đầu bằng một liên kết

| Bạn muốn | Bấm vào đây |
|---|---|
| **Chạy thử trên trình duyệt, không cài trên máy** | **[▶ Mở Google Colab](https://colab.research.google.com/github/duongnguyenwork2005-ui/bytetrack/blob/main/notebooks/Chay_thu_ByteTrack.ipynb)** |
| Đọc khóa luận PDF | [Tải/mở PDF](https://github.com/duongnguyenwork2005-ui/bytetrack/releases/download/v1.2-structure-2026/Khoa_luan_Nguyen_Huu_Thai_Duong.pdf) |
| Xem slide bảo vệ | [Tải PowerPoint](https://github.com/duongnguyenwork2005-ui/bytetrack/releases/download/v1.2-structure-2026/Slide_bao_ve_Nguyen_Huu_Thai_Duong.pptx) |
| Cài và chạy trên Windows/Linux | [Hướng dẫn từng bước](docs/CAI_DAT.md) |
| Tải trọn bộ bản công bố | [Bản phát hành v1.2-structure-2026](https://github.com/duongnguyenwork2005-ui/bytetrack/releases/tag/v1.2-structure-2026) |

**Chạy bằng Colab:** mở link → đăng nhập Google → bấm ▶ từng ô từ trên xuống → dùng video mẫu hoặc chọn video của bạn → chọn KF/EKF/UKF/PF → chạy → xem và tải kết quả. GPU là tùy chọn; có thể dùng CPU. Ô cài đặt tự tải mã và thư viện; không cần Conda, Git hay C++ trên máy cá nhân. [Hướng dẫn Colab từng bước](docs/COLAB.md).

## Chạy trên máy cá nhân

Tải [mã nguồn ZIP](https://github.com/duongnguyenwork2005-ui/bytetrack/archive/refs/heads/main.zip), giải nén, cài Python 3.11 theo [hướng dẫn](docs/CAI_DAT.md).

Windows: bấm đúp **`setup_windows.bat`**, rồi **`run_windows.bat`** và chọn video. Linux: chạy `bash setup_linux.sh`, sau đó dùng lệnh dưới đây.

```bash
python scripts/download_assets.py --model
python app.py --source video.mp4 --weights models/yolov8n_mixed5_interp50.pt --filter kf --conf-min 0.10 --frames 300
```

Sau khi cài, hãy dùng Python trong `.venv` (Windows: `.venv\Scripts\python.exe`; Linux: `.venv/bin/python`). Đổi `kf` thành `ekf`, `ukf` hoặc `pf` để chọn bộ lọc. PF trên Windows cần thêm C++ Build Tools; dùng Colab nếu muốn chạy PF ngay. [Các lệnh, nơi lưu kết quả và cách xử lý lỗi](docs/CAI_DAT.md).

## Tài liệu và mô hình

| Thành phần | Vị trí |
|---|---|
| PDF, slide, gói LaTeX/PDF nguyên bản | [Releases](https://github.com/duongnguyenwork2005-ui/bytetrack/releases/tag/v1.2-structure-2026) |
| Nguồn LaTeX, bảng và hình của bản công bố | [thesis/latex](thesis/latex), [cách biên dịch](docs/KHOA_LUAN.md) |
| Checkpoint YOLOv8n mixed5 50/50 dùng trong quyển | [Tải checkpoint](https://github.com/duongnguyenwork2005-ui/bytetrack/releases/download/v1.2-structure-2026/yolov8n_mixed5_interp50.pt), SHA256 trong [manifest](publication/assets.json) |
| Mã huấn luyện, xử lý dữ liệu, chấm điểm, Jetson và các công cụ nghiên cứu | [research-source.zip](https://github.com/duongnguyenwork2005-ui/bytetrack/releases/download/v1.2-structure-2026/research-source.zip), [hướng dẫn nghiên cứu](docs/TAI_LAP.md) |
| Nguồn dữ liệu và phạm vi tái lập | [Dữ liệu/thực nghiệm](docs/TAI_LAP.md) |
| Mã chạy PC và kiểm thử | [Hướng dẫn mã nguồn](docs/DEVELOPER.md) |
| Các tệp đã công bố và mã SHA256 | [publication/assets.json](publication/assets.json) |

Video, ảnh và nhãn đầy đủ của các bộ dữ liệu được tải từ nguồn gốc theo điều kiện của từng bộ, không đi kèm Git clone. Bản công bố chứa hình minh họa trong khóa luận; quyền của nguồn hình/dữ liệu được giữ theo trích dẫn. Các tệp tạm, bản sao lưu cũ, môi trường máy và thông tin đăng nhập không thuộc bản công bố.

## Phạm vi của bản chạy thử

Notebook và ví dụ trên dùng checkpoint mixed5 đã công bố, tiền lọc `>0,10`, ngưỡng cao/thấp/tạo mới `0,25/0,10/0,25`. `app.py` giữ mặc định cũ `>0,25` để tương thích; muốn thực hiện đủ hai bước ghép như phép so chính trên PC, truyền **`--conf-min 0.10`**. Nếu bỏ `--weights`, chương trình tải YOLOv8n COCO; kết quả đó khác checkpoint của khóa luận.

Chạy một video cá nhân giúp kiểm tra hệ thống. Để chấm HOTA/IDF1 và so lại số liệu trong quyển cần đủ nhãn, split, cấu hình và giao thức đánh giá; xem [phạm vi tái lập](docs/TAI_LAP.md). Bản Colab/PC không phải phép đo tốc độ TensorRT trên Jetson Nano.

## Giấy phép và ghi nhận nguồn

Mã ứng dụng được công bố theo [AGPL-3.0](LICENSE), cùng các thông báo nguồn tại [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md). Tài liệu khóa luận, slide, checkpoint và dữ liệu bên thứ ba có phạm vi riêng được nêu tại đó. Khi sử dụng kết quả nghiên cứu, vui lòng trích dẫn [thông tin khóa luận](CITATION.cff).

## Bản bổ sung review v2

Đã bổ sung khảo sát sàn nhiễu 0,05/0,10/0,20, PF25/50/100 trên sáu tập và 720 lượt Nano, cùng 96 lượt đối chứng xung. [Hồ sơ kết quả](https://github.com/duongnguyenwork2005-ui/bytetrack/releases/download/v1.2-structure-2026/review-v2-evidence.zip). Các giới hạn và số liệu bất lợi được báo trong quyển. Slide giữ bản bảo vệ. [Bản v1.0 đã bảo vệ](https://github.com/duongnguyenwork2005-ui/bytetrack/releases/tag/v1.0-thesis-2026) vẫn được lưu.

**[Tải một ZIP chứa mã, mô hình, PDF, slide và hướng dẫn](https://github.com/duongnguyenwork2005-ui/bytetrack/releases/download/v1.2-structure-2026/ByteTrack_day_du_v1.2.zip)**. Giải nén, mở README rồi chạy setup; hoặc bấm link Colab ở trên. [SHA-256 các tệp](https://github.com/duongnguyenwork2005-ui/bytetrack/releases/download/v1.2-structure-2026/SHA256SUMS.txt). ZIP bản công bố không chứa toàn bộ dữ liệu nghiên cứu gốc.

## Bản trình bày v1.2

Quyển đã gộp và đổi tên các mục 5.4, 5.5 để dễ đọc: đánh giá Jetson Nano và ảnh hưởng tham số theo dõi. Một số nội dung chuyển về phần so sánh, kịch bản và phụ lục. Công thức, số đo, bảng kết quả, mã chạy và slide giữ bản v1.1. [Bản review v2 trước khi sắp xếp](https://github.com/duongnguyenwork2005-ui/bytetrack/releases/tag/v1.1-review-v2-2026) vẫn được lưu.
