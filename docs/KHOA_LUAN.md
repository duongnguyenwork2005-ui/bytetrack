# Quyển bổ sung sau bảo vệ và slide bảo vệ

Tác giả: **Nguyễn Hữu Thái Dương**, mã sinh viên **23021789**, ngành Công nghệ kỹ thuật điện tử – viễn thông, Trường Đại học Công nghệ, Đại học Quốc gia Hà Nội. Người hướng dẫn: **TS. Hoàng Gia Hưng**. Kết quả bảo vệ do tác giả cung cấp: **9,25/10**.

- [Quyển PDF bổ sung](https://github.com/duongnguyenwork2005-ui/bytetrack/releases/download/v1.2-structure-2026/Khoa_luan_Nguyen_Huu_Thai_Duong.pdf).
- [Gói nguồn LaTeX và PDF bổ sung](https://github.com/duongnguyenwork2005-ui/bytetrack/releases/download/v1.2-structure-2026/LaTeX_PDF.zip).
- [Slide PowerPoint bổ sung](https://github.com/duongnguyenwork2005-ui/bytetrack/releases/download/v1.2-structure-2026/Slide_bao_ve_Nguyen_Huu_Thai_Duong.pptx), gồm cả các slide dự phòng ẩn.
- [Nguồn LaTeX duyệt ngay trên GitHub](../thesis/latex/main.tex).

PDF và LaTeX là bản bổ sung review v2: thêm khảo sát độ nhạy và số đo Nano; slide giữ nguyên bản bảo vệ. Nguồn `thesis/latex` khớp ZIP phát hành. [Bản v1.0 đã bảo vệ](https://github.com/duongnguyenwork2005-ui/bytetrack/releases/tag/v1.0-thesis-2026) được giữ làm đối chiếu. SHA256 và kích thước nằm trong [manifest](../publication/assets.json).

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

## Bản trình bày v1.2

Quyển đã gộp và đổi tên các mục 5.4, 5.5 để dễ đọc: đánh giá Jetson Nano và ảnh hưởng tham số theo dõi. Một số nội dung chuyển về phần so sánh, kịch bản và phụ lục. Công thức, số đo, bảng kết quả, mã chạy và slide giữ bản v1.1. [Bản review v2 trước khi sắp xếp](https://github.com/duongnguyenwork2005-ui/bytetrack/releases/tag/v1.1-review-v2-2026) vẫn được lưu.
