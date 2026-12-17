# Quyển và slide đã bảo vệ

Tác giả: **Nguyễn Hữu Thái Dương**, mã sinh viên **23021789**, ngành Công nghệ kỹ thuật điện tử – viễn thông, Trường Đại học Công nghệ, Đại học Quốc gia Hà Nội. Người hướng dẫn: **TS. Hoàng Gia Hưng**. Kết quả bảo vệ do tác giả cung cấp: **9,25/10**.

- [Quyển PDF nguyên bản](https://github.com/duongnguyenwork2005-ui/bytetrack/releases/download/v1.0-thesis-2026/Khoa_luan_Nguyen_Huu_Thai_Duong.pdf).
- [Gói nguồn LaTeX và PDF nguyên bản](https://github.com/duongnguyenwork2005-ui/bytetrack/releases/download/v1.0-thesis-2026/LaTeX_PDF.zip).
- [Slide PowerPoint nguyên bản](https://github.com/duongnguyenwork2005-ui/bytetrack/releases/download/v1.0-thesis-2026/Slide_bao_ve_Nguyen_Huu_Thai_Duong.pptx), gồm cả các slide dự phòng ẩn.
- [Nguồn LaTeX duyệt ngay trên GitHub](../thesis/latex/main.tex).

PDF, ZIP và PowerPoint được sao chép nguyên byte từ sản phẩm cuối trong workspace; không biên tập nội dung hoặc thay số liệu khi đưa lên GitHub. SHA256 và kích thước tải về nằm trong [manifest](../publication/assets.json). Nguồn `thesis/latex` được trích từ chính ZIP công bố, không lấy bản nháp từ lịch sử.

## Biên dịch lại

Cần XeLaTeX và BibTeX, ví dụ [TeX Live](https://www.tug.org/texlive/) hoặc [MiKTeX](https://miktex.org/). Gói dùng Times New Roman khi máy có sẵn; nếu thiếu sẽ dùng TeX Gyre Termes. Thay phông hoặc phiên bản TeX có thể làm thay đổi ngắt trang. PDF phát hành là bản dùng để đọc và đối chiếu.

Windows PowerShell, từ `thesis/latex`:

```powershell
.\build.ps1
```

Linux/macOS, từ `thesis/latex`:

```bash
mkdir -p build
xelatex -interaction=nonstopmode -halt-on-error -output-directory=build main.tex
bibtex build/main
xelatex -interaction=nonstopmode -halt-on-error -output-directory=build main.tex
bibtex build/main
xelatex -interaction=nonstopmode -halt-on-error -output-directory=build main.tex
xelatex -interaction=nonstopmode -halt-on-error -output-directory=build main.tex
```

Đầu ra ở `build/main.pdf`. Không cần chạy các công cụ tổng hợp số liệu để biên dịch: bảng và hình cuối đã nằm trong gói. Các script tái sinh bảng là công cụ nghiên cứu có thể phụ thuộc hồ sơ thí nghiệm ngoài gói LaTeX; đọc [tái lập](TAI_LAP.md) trước khi dùng.
