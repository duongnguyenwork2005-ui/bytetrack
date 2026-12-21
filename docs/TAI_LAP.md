# Mã nghiên cứu, dữ liệu và phạm vi tái lập

## Chọn đúng mục tiêu

| Mục tiêu | Những gì cần |
|---|---|
| Chạy video và xem hộp/ID | [Colab](COLAB.md) hoặc [cài PC](CAI_DAT.md), video cá nhân, checkpoint phát hành |
| Đọc/biên dịch khóa luận | PDF hoặc nguồn trong `thesis/latex`, XeLaTeX + BibTeX |
| Đọc và phát triển phần huấn luyện, đánh giá, Jetson | [research-source.zip](https://github.com/duongnguyenwork2005-ui/bytetrack/releases/download/v1.2-structure-2026/research-source.zip), giải nén vào thư mục riêng |
| Chấm lại HOTA/IDF1 toàn tập | Mã nghiên cứu, toàn bộ dữ liệu/nhãn hợp lệ, đúng manifest/split, checkpoint, giao thức từng phép đo |
| Đo lại tốc độ Nano | Jetson Nano, stack tương ứng, ONNX/engine dựng trên thiết bị, ảnh và thứ tự/warm-up của phép đo |

Git clone cung cấp mã chạy PC, notebook và nguồn quyển. Release bổ sung checkpoint và snapshot mã nghiên cứu. **Không gọi đây là bản sao toàn bộ dữ liệu thực nghiệm:** ảnh/video/nhãn đầy đủ, cache phát hiện, kết quả MOT thô toàn tập và môi trường hệ điều hành không nằm trong bản công bố. Không thể chỉ chạy notebook trên video riêng để thu lại các điểm trong luận văn.

## Nội dung gói nghiên cứu

`research-source.zip` giữ đường dẫn tương đối của mã và cấu hình hiện có: `src/`, `configs/`, `scripts/`, `third_party/`; các tệp nguồn hỗ trợ trong `handoff/logs/` được giữ để lần theo các import lịch sử. Gói có `requirements.txt`, danh sách thư viện môi trường đã sử dụng và `SOURCE_MANIFEST.json` ghi hash từng tệp. Các bản sao lưu, nhật ký tài khoản, tệp sinh, dataset và binary phụ thuộc thiết bị được loại khỏi gói. Các công cụ cũ có default và đường dẫn máy gốc; đây là snapshot nghiên cứu, không phải điểm vào cài đặt tự động.

| Phần | Điểm đọc trong ZIP |
|---|---|
| Huấn luyện | `src/train_detector.py`, `src/prepare_mixed_yolo_dataset.py`, `configs/phase2/detector/` |
| Xuất detector | `src/export_detector.py` |
| Chấm tracking | `src/run_trackeval.py`, `src/trackeval_ext.py`, `src/boot_stats.py` |
| Runtime Jetson | `src/nano_live.py`, `src/nano_detector.py`, `src/nano_detect_stream.py` |
| Mã tracker gốc | `src/run_tracking.py`, `src/tracker_ctrv.py`, `src/ekf_ctrv.py`, `src/ukf_ctrv.py`, `src/rbpf_ctrv.py` |
| Cấu hình cuối và số liệu có nguồn | Phụ lục quyển, `thesis/latex/tai-lieu/`, `publication/research_manifest.json` |

Một số script được viết cho từng vòng thí nghiệm, cần checkpoint/dataset/cache theo manifest của vòng đó. Không chạy training dài, script SSH hoặc script triển khai hàng loạt chỉ để thử hệ thống. Đường chạy video độc lập được hỗ trợ là `app.py` ở gốc repo công khai.

## Checkpoint và thiết lập PC

Checkpoint phát hành `yolov8n_mixed5_interp50.pt`, SHA256 **2f064d00ea7a58d860e14b55181edeba6706c6d499a0034b2fb739e5ec418ced**, là checkpoint chung YOLOv8n 50/50. Tên lớp nằm trong chính checkpoint; không dùng ID lớp COCO cho mô hình năm lớp. Công cụ tải xác minh nội dung với [manifest](../publication/assets.json).

Phép so chính giữ chung detector và đầu vào, dùng tiền lọc `>0,10`, ngưỡng cao/thấp/tạo mới `0,25/0,10/0,25`, chi phí ghép 0,8, tối đa 300 hộp; KF/EKF/UKF mỗi cấu hình một lượt, PF 100 hạt với seed 0/1/2. Bộ đệm theo FPS từng tập; FastTracker và RoundaboutHD có quy đổi riêng, xem Phụ lục A. Tham số mặc định của CLI không tự chọn đúng giao thức mọi bộ dữ liệu.

Các điểm HOTA/IDF1 trong quyển dùng thống kê gộp toàn tập bằng TrackEval 1.3.0; với PF chấm từng seed rồi lấy trung bình điểm, không lấy trung bình trực tiếp HOTA các clip. Các tập đánh giá đã được quan sát trong quá trình phát triển; không coi là kiểm thử mù mới. Bootstrap ghép cặp 5.000 mẫu theo video được mô tả trong Chương 5.

## Tải dữ liệu từ nguồn

Các liên kết sau là nguồn được trích trong quyển; đọc điều kiện truy cập và sử dụng tại nguồn. Một số bộ yêu cầu đăng ký hoặc xin quyền. Trạng thái link và điều kiện có thể thay đổi.

| Nguồn | Vai trò trong nghiên cứu |
|---|---|
| [BDD100K](https://bdd-data.berkeley.edu/), [bài báo](https://arxiv.org/abs/1805.04687) | Huấn luyện/phát triển theo video từ train, đánh giá tracking BDD200 |
| [UA-DETRAC](https://arxiv.org/abs/1511.04136) | Dữ liệu phát triển và đánh giá test40; các split giữ riêng |
| [RideSafe-400](https://huggingface.co/datasets/DeepBug/RideSafe-400) | Bổ sung góc nhìn và phương tiện hai bánh cho detector |
| [RoundaboutHD](https://doi.org/10.15125/BATH-01574) | Kịch bản đổi hướng |
| [FastTracker Benchmark](https://huggingface.co/datasets/Hamidreza-Hashemp/FastTracker-Benchmark) | Kịch bản che khuất |
| [SVMOT](https://doi.org/10.5281/zenodo.19468203) | Che khuất và tỷ lệ khả kiến |
| [HELMET, bài báo/dữ liệu được dẫn](https://doi.org/10.1109/ACCESS.2020.3021357) | Xe máy, 182 clip test trong phép so của quyển |

Không trộn train/dev/test, đổi nhãn hay ngưỡng rồi gọi là tái lập số liệu cũ. Snapshot giữ mã xử lý và cấu hình; để khôi phục nguyên đầu vào còn cần các manifest dữ liệu và tài nguyên mà script cụ thể chỉ tới. Quyền sử dụng dữ liệu không được cấp lại bởi repo này.

## Jetson Nano

Thiết bị trong quyển: Nano 4 GB, Ubuntu 18.04/JetPack 4.6, CUDA 10.2, TensorRT 8.2.1.9; ngăn xếp phát hiện dùng Python 3.6.9/OpenCV 3.2.0. Phần tracker ở một số lượt bổ sung dùng môi trường Python riêng trên thiết bị, không suy ra rằng mọi mã PC Python 3.11 chạy trực tiếp trên Python 3.6. Xem Chương 4 và snapshot mã cho cách chia tiến trình.

Các mốc tối ưu dùng ONNX/engine FP16, đầu vào tĩnh 640×640 (gốc) hoặc 384×640 (tối ưu), cùng 80 đoạn BDD+UA, 150 ảnh/đoạn, bỏ 25 khung đầu, tắt hiển thị. Cấu hình tiền lọc Nano `>0,25` được báo riêng với phép so hai bước PC `>0,10`.

Engine TensorRT phụ thuộc thiết bị và phiên bản, không có engine dùng chung cho mọi máy. Dựng lại từ checkpoint/ONNX trên đúng stack; không dùng script cài PC để cài đè các thư viện JetPack. Tài liệu trong `scripts/nano/` phản ánh các thời điểm triển khai cũ; đối chiếu cấu hình và mốc tối ưu với quyển cuối. Gói nguồn giúp đọc mã; bản phát hành này chưa được cài mới và đo lại trên một Nano khác.

## Bổ sung review v2

Hồ sơ đo và chấm bổ sung: [review-v2-evidence.zip](https://github.com/duongnguyenwork2005-ui/bytetrack/releases/download/v1.2-structure-2026/review-v2-evidence.zip). Nano PF25/50/100: 720 lượt, 80 đoạn, ba seed; 96 lượt xung là tập con tám đoạn khác. PC: 8.046 lượt tracking mới, 108 nhóm chấm. Cấu hình chính và notebook thử vẫn giữ; PF100 mới chỉ đối chứng ngân sách, không phải đo lại KF trong cùng chiến dịch. Cần tải dữ liệu/nhãn gốc và sửa đường dẫn để tái lập nghiên cứu. Bản công bố chưa phải bản sao lưu toàn dự án.

## Bản trình bày v1.2

Quyển đã gộp và đổi tên các mục 5.4, 5.5 để dễ đọc: đánh giá Jetson Nano và ảnh hưởng tham số theo dõi. Một số nội dung chuyển về phần so sánh, kịch bản và phụ lục. Công thức, số đo, bảng kết quả, mã chạy và slide giữ bản v1.1. [Bản review v2 trước khi sắp xếp](https://github.com/duongnguyenwork2005-ui/bytetrack/releases/tag/v1.1-review-v2-2026) vẫn được lưu.
