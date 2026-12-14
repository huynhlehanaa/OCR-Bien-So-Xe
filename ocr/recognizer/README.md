# OCR biển số (CTC): khung thí nghiệm dùng chung

Thư mục này là khung chung để so sánh **2 mô hình OCR viết từ đầu bằng PyTorch thuần** (`pretrained=False`) trên `lp_ocr_dataset_vi_clean/`:

| | Mô hình | File | Notebook |
|---|---|---|---|
| 1 | **Baseline**: Plain CNN + BiLSTM + CTC | `src/models/crnn.py` · `configs/crnn.yaml` | `ocr/05_crnn_baseline_scratch.ipynb` |
| 2 | **Cải tiến**: ResNet + SE/CBAM + BiLSTM + CTC | `src/models/resattn.py` · `configs/resattn_cbam.yaml` | `ocr/06_resattn_scratch.ipynb` |

Để phép so sánh công bằng, **hai mô hình chỉ khác nhau ở phần `model:`**. Mọi thứ khác lấy chung từ `configs/base.yaml`, gồm dữ liệu, cách chia, tiền xử lý, tăng cường, lịch huấn luyện, seed và cách chấm điểm. Nếu file YAML của một mô hình ghi đè các mục dùng chung, `load_config()` sẽ báo lỗi. Mọi lựa chọn đều được giải thích và kiểm chứng trong `ocr/04_ocr_control_setup.ipynb`.

## Cấu trúc
```text
ocr/recognizer/
├── configs/
│   ├── base.yaml            # CONTROL SETUP CHUNG: không sửa riêng cho một mô hình
│   ├── crnn.yaml            # Mô hình 1: experiment + model
│   ├── resattn_cbam.yaml    # Mô hình 2: experiment + model
│   └── resnet_noattn.yaml   # thí nghiệm tách thành phần của Mô hình 2 (chỉ Residual, không attention)
├── splits/                  # tạo/kiểm tra bởi ocr/04: KHÔNG sửa tay
│   ├── train_sub.txt        # ~85% train gốc, chia theo nhóm biển số
│   ├── val_sub.txt          # ~15% train gốc: dò siêu tham số, chọn best.pt
│   └── test_lines.csv       # số dòng (1/2) gán tay cho 1.302 ảnh test, dùng để tính 2-Line EM
├── src/
│   ├── utils.py             # tìm dataset, đọc config, chia nhóm, khoá SHA-256, seed
│   ├── charset.py           # 36 ký tự + CTC blank, giải mã greedy
│   ├── preprocess.py        # resize 64×128 + tăng cường dữ liệu (chỉ dùng OpenCV/NumPy)
│   ├── dataset.py           # Dataset PyTorch (nạp ảnh vào RAM) + collate cho CTC
│   ├── metrics.py           # 6 KPI chính + đo số tham số & độ trễ
│   ├── train.py             # train_one(): vòng huấn luyện chung · evaluate_checkpoint(): chấm test
│   ├── hpo.py               # dò siêu tham số bằng Optuna (cùng không gian & ngân sách cho mọi mô hình)
│   └── models/
│       ├── __init__.py      # GIAO DIỆN CHUNG + unfold_rows()
│       ├── crnn.py          # Mô hình 1 (khung mẫu, cần điền)
│       └── resattn.py       # Mô hình 2
└── results/<EXP_NAME>/      # kết quả từng thí nghiệm: hpo/ (study.db, trials.csv, best_params.json), seed_*/, bảng tổng hợp
```

## Dữ liệu & cách chia
```
train gốc (4.966) ── chia theo NHÓM biển số ──► train_sub (4.218) : huấn luyện
                                               val_sub   (748)   : dò siêu tham số, chọn best.pt
val gốc (1.302)   ───────────────────────────► test              : ĐÓNG BĂNG, chỉ chấm 1 lần cuối cho mọi mô hình
```
Không có biển số nào nằm ở hai tập. Mọi lần huấn luyện đều so sánh SHA-256 của split với `base.yaml`, và dừng ngay nếu khác.

## Giao diện mô hình (bắt buộc)
```python
build(model_cfg: dict, num_classes: int, input_cfg: dict) -> nn.Module
forward(x: Tensor[B, 3, 64, 128]) -> logits: Tensor[T=64, B, 37]      # chưa softmax, lớp 0 = blank
```
Mô hình **không cắt biển 2 dòng**. Backbone giảm chiều cao 64 → **2 hàng** và chiều ngang 128 → 32, rồi gọi `unfold_rows()` để nối hàng trên với hàng dưới thành chuỗi 64 bước. Nhờ vậy mô hình tự đọc được cả biển 1 dòng lẫn 2 dòng. Lý do chọn cách này: tỉ lệ khung ảnh xác định sai số dòng ở 10,9% ảnh test (xem `ocr/04`, phần 3).

Thêm mô hình mới: viết `src/models/<ten>.py` có hàm `build()`, đăng ký vào `REGISTRY` trong `src/models/__init__.py`, rồi tạo `configs/<ten>.yaml` chỉ gồm `experiment:` và `model:`.

## Quy trình: dò siêu tham số → huấn luyện cuối → chấm test
| Giai đoạn | Nội dung | Dữ liệu |
|---|---|---|
| A · HPO | Optuna TPE, **30 lần thử × 50 epoch** (cắt sớm lần thử kém bằng MedianPruner), seed 42 | train_sub → val_sub |
| B · Huấn luyện cuối | bộ siêu tham số tốt nhất × **3 seed × 100 epoch** | train_sub, chọn best.pt trên val_sub |
| C · Chấm test | **1 lần duy nhất**, sau khi chốt mô hình | test |

Không gian tìm kiếm **chung** cho mọi mô hình nằm trong `base.yaml → hpo.space`: `lr`, `weight_decay`, `batch_size`, `warmup_epochs`, `ema_decay`, `augment.strength`, `augment.p_apply`. Mỗi mô hình có thể khai báo thêm không gian riêng trong `hpo_space:` của file YAML của nó (ví dụ `model.dropout`). **Mọi mô hình dùng cùng số lần thử**, nên mỗi mô hình được so sánh ở bộ siêu tham số tốt nhất của chính nó. Không giảm số lần thử riêng cho một mô hình. HPO lưu tiến độ vào `hpo/study.db`, nên bị ngắt thì chạy lại sẽ tiếp tục từ chỗ dừng.

## Bảng KPI chính (chấm trên test, mean ± std qua 3 seed)
**Strict EM (%) · No-Space EM (%) · CER (%) · 1-NED (%) · 2-Line EM (%) · Params (M) / Latency (ms)**

Định nghĩa chi tiết nằm ở đầu `src/metrics.py`. Phần phân tích theo loại biển, độ phân giải và ma trận nhầm lẫn nằm trong `ocr/07` (phân tích lỗi).

## Chạy trên Kaggle (`GPU T4`)
1. Đưa `lp_ocr_dataset_vi_clean/` lên Kaggle thành một Dataset (~30 MB).
2. Import notebook `ocr/05_…` hoặc `ocr/06_…`. Notebook đã đóng gói sẵn `src/`, `configs/` và `splits/`, không cần upload mã riêng.
3. Gắn Dataset, chọn **GPU T4**, rồi **Save & Run All (Commit)**.

Khi chạy trên máy Windows: nếu môi trường trộn NumPy của Anaconda với PyTorch cài bằng pip và DataLoader báo `libiomp5md.dll already initialized`, hãy đặt `workers = 0`.
