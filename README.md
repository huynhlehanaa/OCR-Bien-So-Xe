# BienSoXe: nhận dạng biển số xe Việt Nam

Pipeline gồm 2 bước, mỗi bước dùng một dataset riêng:

```
ảnh toàn cảnh ─► detector (archive) ─► cắt & nắn biển ─► OCR (lp_ocr_dataset_vi) ─► "51F 590.11"
```

## Cấu trúc
```
BienSoXe/
├── ocr/                        bài toán OCR
│   ├── 01_analyze.ipynb          phân tích các vấn đề của dữ liệu gốc
│   ├── 02_clean.ipynb            quy trình làm sạch: từng bước có trực quan hoá, cuối cùng ghi lp_ocr_dataset_vi_clean/
│   ├── 03_eda.ipynb              phân phối dữ liệu, so sánh train ↔ val
│   ├── manual_review.json        quyết định từ việc duyệt bằng mắt (02_clean dùng file này)
│   ├── 04_ocr_control_setup.ipynb  control setup CHUNG cho các mô hình OCR được so sánh
│   ├── 05_crnn_baseline_scratch.ipynb · 06_resattn_scratch.ipynb   huấn luyện Mô hình 1 / Mô hình 2 (Kaggle)
│   ├── 07_error_analysis.ipynb   phân tích lỗi: theo số dòng, loại biển, độ phân giải, ma trận nhầm lẫn, ảnh nghi nhãn sai
│   └── recognizer/               khung OCR CTC dùng chung: configs, splits, src (xem README trong đó)
├── det/                        bài toán phát hiện biển số, cấu trúc giống ocr/ (+ yolov3/)
├── utils/
│   ├── lp_utils.py               đọc nhãn, tính số đo ảnh, vẽ lưới ảnh, style biểu đồ
│   └── det_utils.py              xử lý polygon 4 góc: sắp thứ tự góc, cắt & nắn biển, vẽ box
├── lp_ocr_dataset_vi/          dữ liệu OCR gốc, không chỉnh sửa
├── lp_ocr_dataset_vi_clean/    dữ liệu OCR đã làm sạch (README + reports/)
├── archive/                    dữ liệu detection gốc, không chỉnh sửa
└── archive_clean/              dữ liệu detection đã làm sạch (README + reports/ + dataset.yaml)
```

Mỗi thư mục `ocr/` và `det/` đánh số notebook theo thứ tự chạy: `01–03` dữ liệu (phân tích, làm sạch, EDA), `04` control setup, `05–06` huấn luyện các mô hình, `07` phân tích lỗi.
Notebook chạy được ở mọi thư mục con: thư mục gốc dự án được xác định bằng cách tìm `utils/lp_utils.py`.
