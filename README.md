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
│   ├── 04_split_train_val.ipynb  chia train_sub / val_sub / test (split chung của nhóm)
│   ├── 05_resattn_scratch.ipynb  Mô hình 2: dò siêu tham số → huấn luyện 3 seed → chấm test (Kaggle)
│   ├── 06_resattn_error_analysis.ipynb  Mô hình 2: phân tích lỗi
│   ├── crnn_baseline/            Mô hình 1 (CRNN baseline, của nhóm): mã, notebook train/test, outputs
│   └── resattn/                  mã nguồn Mô hình 2: configs, annotations, src (xem README trong đó)
├── det/                        bài toán phát hiện biển số, cấu trúc giống ocr/ (+ yolov3/)
├── utils/
│   ├── lp_utils.py               đọc nhãn, tính số đo ảnh, vẽ lưới ảnh, style biểu đồ
│   └── det_utils.py              xử lý polygon 4 góc: sắp thứ tự góc, cắt & nắn biển, vẽ box
├── lp_ocr_dataset_vi/          dữ liệu OCR gốc, không chỉnh sửa
├── lp_ocr_dataset_vi_clean/    dữ liệu OCR đã làm sạch (README + reports/)
├── archive/                    dữ liệu detection gốc, không chỉnh sửa
└── archive_clean/              dữ liệu detection đã làm sạch (README + reports/ + dataset.yaml)
```

Notebook đánh số theo thứ tự chạy. `ocr/`: `01–03` dữ liệu (phân tích, làm sạch, EDA), `04` chia tập, `05` huấn luyện Mô hình 2, `06` phân tích lỗi Mô hình 2; Mô hình 1 nằm trong `crnn_baseline/`. `det/`: `01–03` dữ liệu, `04–06` YOLOv3.
Notebook chạy được ở mọi thư mục con: thư mục gốc dự án được xác định bằng cách tìm `utils/lp_utils.py`.
