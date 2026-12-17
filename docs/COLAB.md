# Chạy ngay trên Google Colab

1. Bấm **[Mở notebook ByteTrack](https://colab.research.google.com/github/duongnguyenwork2005-ui/bytetrack/blob/main/notebooks/Chay_thu_ByteTrack.ipynb)**. Đăng nhập Google nếu được yêu cầu. Nếu Colab hỏi có chạy notebook từ GitHub không, kiểm tra chủ kho là `duongnguyenwork2005-ui/bytetrack` rồi tiếp tục.
2. Tùy chọn: **Runtime → Change runtime type → T4 GPU**. Không có GPU vẫn chạy CPU được; thời gian và khả năng cấp GPU phụ thuộc Colab.
3. Bấm ▶ ở **ô 1 — Cài đặt**. Đợi cài xong. Notebook tải đúng bản phát hành và checkpoint, kiểm SHA256.
4. Bấm ▶ ở **ô 2 — Chọn video**. Mặc định `demo` tải video giao thông mẫu 2,8 MB và kiểm nội dung theo bản nguồn cố định. Không cần chọn tệp. Nếu muốn dùng video cá nhân, đổi `nguon_video` sang `upload`, chạy ô, bấm **Choose Files** và chọn một video MP4/AVI/MOV ngắn. Video cá nhân được đưa lên máy chạy Google Colab; chỉ dùng nội dung bạn có quyền tải lên.
5. Chọn `kf`, `ekf`, `ukf`, `pf` hoặc `all` trong **ô 3 — Chạy**. Mặc định 300 khung, seed 0. Bấm ▶ và đợi kết thúc.
6. Bấm ▶ ở **ô 4 — Xem và tải**. Notebook đổi video sang H.264 để xem trong trình duyệt và tải ZIP gồm video, MOT, lớp, timing và metadata.

Không cần cài Python hoặc compiler trên máy cá nhân. Nếu phiên Colab bị ngắt, mở lại notebook, chạy các ô theo thứ tự và tải lại video. Kết quả sẽ mất khi máy chạy bị thu hồi, vì vậy hãy tải ZIP trước khi đóng phiên. Chọn `all` chạy tuần tự cả bốn bộ lọc và dùng cùng video/checkpoint; FPS Colab không đại diện cho Jetson Nano.

Notebook tự động cài thư viện trong máy chạy Colab và dùng `--no-show`. Nếu Colab yêu cầu khởi động lại runtime sau cài, thực hiện rồi chạy lại từ ô 1. Nếu muốn so PF theo ba seed trong quyển, chạy lại ô 3 với seed 0, 1, 2; notebook thử nghiệm không tự chấm HOTA.

[Cơ chế mở notebook GitHub của Google Colab](https://github.com/googlecolab/open_in_colab). [Quay về trang chính](../README.md).

## Nguồn video mẫu

`car-detection.mp4` từ [intel-iot-devkit/sample-videos](https://github.com/intel-iot-devkit/sample-videos), commit `57978890822836f2b4743852f04f62fc511757e4`, giấy phép [CC BY 4.0](https://github.com/intel-iot-devkit/sample-videos/blob/master/LICENSE). Notebook tải trực tiếp từ nguồn, không đóng gói lại dataset. Video kết quả thêm hộp, ID và quỹ đạo; thông tin nguồn/giấy phép được lưu trong `INPUT_CREDIT.json` của ZIP. Đây là dữ liệu minh họa đường chạy, không thuộc phép đánh giá khóa luận.
