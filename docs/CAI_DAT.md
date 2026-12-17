# Cài và chạy trên máy cá nhân

Nếu chỉ muốn thử ngay, [mở Colab](COLAB.md). Các bước dưới dành cho máy Windows 64 bit hoặc Linux x86_64. Cần Internet lúc cài và tải mô hình; CPU chạy được, GPU NVIDIA là tùy chọn. Dành vài GB trống cho Python, PyTorch và video đầu ra.

## Windows: thao tác bằng chuột

1. Cài [Python 3.11 64 bit](https://www.python.org/downloads/release/python-3119/). Trong bộ cài, chọn **Add python.exe to PATH**. Nếu đã có Python 3.11 thì bỏ qua.
2. [Tải ZIP của kho](https://github.com/duongnguyenwork2005-ui/bytetrack/archive/refs/heads/main.zip). Bấm chuột phải → **Extract All**, mở thư mục vừa giải nén. Không chạy trực tiếp bên trong ZIP.
3. Bấm đúp **setup_windows.bat**, đợi hiện `SETUP COMPLETE`. Script tạo `.venv`, cài bản CPU của PyTorch, thư viện và tải checkpoint có kiểm SHA256. Có thể mất vài phút tùy mạng. Nếu tải lỗi, chạy lại script.
4. Bấm đúp **run_windows.bat**. Hộp chọn tệp xuất hiện: chọn một video MP4/AVI/MOV của bạn, rồi nhập `kf`, `ekf`, `ukf` hoặc `pf`.
5. Video kết quả nằm trong thư mục mới ở **outputs/**. Cửa sổ có hộp, ID và quỹ đạo; `q` dừng, `SPACE` tạm dừng. Có thể mở video sau khi chương trình kết thúc.

`run_windows.bat` chạy tối đa 300 khung để thử nhanh, tiền lọc `>0,10`, dùng checkpoint mixed5. Muốn xử lý toàn bộ video hoặc chạy không mở cửa sổ, dùng các lệnh bên dưới.

PF cần compiler C. Cài [Visual Studio C++ Build Tools](https://visualstudio.microsoft.com/visual-cpp-build-tools/), chọn **Desktop development with C++**, MSVC x64/x86 và Windows SDK. Kernel tự được dựng khi chạy PF lần đầu. KF/EKF/UKF dùng được ngay; Colab có sẵn compiler.

## Linux

Cài Python 3.11, `venv` và compiler C bằng trình quản lý gói của hệ điều hành. Ví dụ với Ubuntu có gói Python 3.11:

```bash
sudo apt-get update
sudo apt-get install python3.11 python3.11-venv build-essential libgl1 libglib2.0-0
```

Tải ZIP ở bước Windows hoặc `git clone https://github.com/duongnguyenwork2005-ui/bytetrack.git`. Mở terminal trong thư mục chứa `app.py`:

```bash
bash setup_linux.sh
.venv/bin/python app.py --source /duong/dan/video.mp4 --weights models/yolov8n_mixed5_interp50.pt --filter kf --conf-min 0.10 --frames 300 --no-show
```

Script mặc định dùng `python3.11`; nếu Python 3.11 được đặt tên khác, chạy `PYTHON=python3 bash setup_linux.sh`. Script kiểm phiên bản trước khi cài.

## Chạy bằng lệnh và chọn bộ lọc

Windows PowerShell, từ thư mục gốc:

```powershell
.\.venv\Scripts\python.exe app.py --source "C:\Videos\giao thong.mp4" --weights models/yolov8n_mixed5_interp50.pt --filter ukf --conf-min 0.10 --frames 300
```

Linux dùng `.venv/bin/python` thay cho `.\.venv\Scripts\python.exe`. Giữ dấu ngoặc kép nếu đường dẫn có khoảng trắng.

| Tùy chọn | Công dụng |
|---|---|
| `--filter kf` / `ekf` / `ukf` / `pf` | Chọn bộ lọc |
| `--frames 300` | Chạy tối đa 300 khung; bỏ tùy chọn để xử lý hết |
| `--no-show` | Không mở cửa sổ, vẫn xuất video |
| `--device cpu` | Buộc CPU |
| `--device 0` | GPU CUDA số 0, cần bản PyTorch phù hợp |
| `--seed 0` | Seed PF; thí nghiệm trong quyển dùng 0, 1, 2 |
| `--output outputs/thu_ukf_01` | Tên thư mục đầu ra mới, không được tồn tại trước |
| `--conf-min 0.10` | Giữ hộp điểm thấp để ByteTrack ghép hai bước |
| `--conf-min 0.25` | Cấu hình tiền lọc cũ và phép đo Nano trong quyển |
| `--classes 0 1` | ID lớp theo checkpoint riêng; bình thường chương trình tự nhận theo tên |
| `--source thu_muc_anh --fps 25` | Chạy chuỗi ảnh theo FPS chỉ định |

Không có `--weights` thì chương trình tải YOLOv8n COCO trong lần đầu; không dùng kết quả đó thay cho checkpoint mixed5. Bộ lọc, hình học và liên kết không được chọn lại theo điểm của video đang xem.

## Đọc kết quả

Mỗi lượt ghi thư mục riêng **outputs/run_YYYYMMDD_HHMMSS/**, chứa video, `data/` (MOT), `data_cls/` (lớp), `timing/`, `pipeline/` và `run_meta.json` (tham số, hash mô hình). MOT có 7 cột: `frame,id,left,top,width,height,conf`; frame bắt đầu từ 1. ID chỉ có nghĩa trong từng lượt chạy.

Theo dõi video không tự sinh HOTA/IDF1: các chỉ số này cần nhãn chuẩn và bộ chấm. Xem [tái lập nghiên cứu](TAI_LAP.md).

## GPU NVIDIA và lỗi thường gặp

Bản cài bằng script dùng CPU cho dễ thiết lập. Để dùng GPU, cài PyTorch theo [bộ chọn chính thức](https://pytorch.org/get-started/locally/) vào chính `.venv`, với cặp torch/torchvision tương thích. Môi trường Windows đã kiểm cho bản runtime trước đó là Python 3.11, PyTorch 2.6.0+cu124, Ultralytics 8.4.141. Không chạy lệnh cài PyTorch PC trên Jetson.

| Hiện tượng | Cách xử lý |
|---|---|
| Không tìm thấy Python 3.11 | Cài Python 3.11 64 bit và tùy chọn PATH, mở lại terminal |
| Cài thư viện/tải model lỗi mạng | Kiểm tra Internet rồi chạy lại setup; SHA sai thì xóa riêng file mô hình tải hỏng và tải lại |
| PF báo thiếu `vswhere`, MSVC hoặc compiler | Cài C++ Build Tools hoặc dùng Colab |
| Không mở được video | Thử MP4/H.264; kiểm tra đường dẫn, tệp có đọc được bằng trình phát video không |
| Không có hộp/ID | Thử video thấy rõ phương tiện; kiểm tra checkpoint/lớp, không có bảo đảm phát hiện mọi cảnh |
| Chạy chậm trên CPU | Thử 50 khung hoặc dùng GPU/Colab |
| `Output already exists` | Chọn tên đầu ra mới hoặc bỏ `--output` |
| Linux báo thiếu `libGL.so.1` | Cài `libgl1`; dùng `--no-show` trên máy không có màn hình |

## Kiểm tra cài đặt

```bash
python -m unittest discover -s tests -v
```

Dùng Python trong `.venv`. Cả bốn test phải đạt để xác nhận đủ KF/EKF/UKF/PF; PF bị skip có nghĩa là chưa kiểm được kernel C, cần cài compiler. Bộ kiểm dùng hộp tổng hợp, không thay phép đánh giá chất lượng tracking trên dataset.
