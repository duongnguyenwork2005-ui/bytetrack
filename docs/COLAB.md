# Chạy ngay trên Google Colab

1. Bấm **[Mở notebook ByteTrack](https://colab.research.google.com/github/duongnguyenwork2005-ui/bytetrack/blob/main/notebooks/Chay_thu_ByteTrack.ipynb)**. Đăng nhập Google nếu được yêu cầu. Nếu Colab hỏi có chạy notebook từ GitHub không, kiểm tra chủ kho là `duongnguyenwork2005-ui/bytetrack` rồi tiếp tục.
2. Tùy chọn: **Runtime → Change runtime type → T4 GPU**. Không có GPU vẫn chạy CPU được; thời gian và khả năng cấp GPU phụ thuộc Colab.
3. Bấm ▶ ở **ô 1 — Cài đặt**. Đợi cài xong. Notebook tải đúng bản phát hành và checkpoint, kiểm SHA256.
4. Bấm ▶ ở **ô 2 — Chọn video**. Bấm **Choose Files**, tải lên một video MP4/AVI/MOV có phương tiện. Video được đưa lên máy chạy của Google Colab; chỉ dùng nội dung bạn có quyền đưa lên dịch vụ này.
5. Chọn `kf`, `ekf`, `ukf`, `pf` hoặc `all` trong **ô 3 — Chạy**. Mặc định 300 khung, seed 0. Bấm ▶ và đợi kết thúc.
6. Bấm ▶ ở **ô 4 — Xem và tải**. Notebook đổi video sang H.264 để xem trong trình duyệt và tải ZIP gồm video, MOT, lớp, timing và metadata.

Không cần cài Python hoặc compiler trên máy cá nhân. Nếu phiên Colab bị ngắt, mở lại notebook, chạy các ô theo thứ tự và tải lại video. Kết quả sẽ mất khi máy chạy bị thu hồi, vì vậy hãy tải ZIP trước khi đóng phiên. Chọn `all` chạy tuần tự cả bốn bộ lọc và dùng cùng video/checkpoint; FPS Colab không đại diện cho Jetson Nano.

Notebook tự động cài thư viện trong máy chạy Colab và dùng `--no-show`. Nếu Colab yêu cầu khởi động lại runtime sau cài, thực hiện rồi chạy lại từ ô 1. Nếu muốn so PF theo ba seed trong quyển, chạy lại ô 3 với seed 0, 1, 2; notebook thử nghiệm không tự chấm HOTA.

[Cơ chế mở notebook GitHub của Google Colab](https://github.com/googlecolab/open_in_colab). [Quay về trang chính](../README.md).
