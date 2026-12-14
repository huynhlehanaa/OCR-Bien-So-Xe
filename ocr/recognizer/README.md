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
├── annotations/             # nhãn bổ sung KHÔNG có trong dataset
│   ├── test_lines.csv       # số dòng (1/2) gán tay cho 1.302 ảnh test → 2-Line EM
│   └── val_sub_lines.csv    # số dòng (1/2) gán tay cho 746 ảnh val_sub → phân tích lỗi khi phát triển
├── src/
│   ├── utils.py             # tìm dataset, đọc config, đọc & kiểm tra split, khoá SHA-256, seed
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
Dùng **split do nhóm chốt**, nằm sẵn trong `lp_ocr_dataset_vi_clean/labels/` (cách tạo: xem README của dataset):
```
train gốc (4.966) ── StratifiedGroupKFold ──► train_sub.txt (4.220) : huấn luyện
                     nhóm = biển số           val_sub.txt   (746)   : dò siêu tham số, chọn best.pt
                     phân tầng = type
val gốc (1.302)   ──────────────────────────► test.txt      (1.302) : ĐÓNG BĂNG, chỉ chấm 1 lần cuối cho mọi mô hình
```
Mỗi lần huấn luyện đều chạy `verify_split()` (train_sub ∪ val_sub = train, test = val, không biển số nào nằm ở hai tập, mọi ảnh tồn tại), rồi so SHA-256 của 3 file split với `base.yaml`; khác là dừng ngay.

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
2. Import notebook `ocr/05_…` hoặc `ocr/06_…`. Notebook đã đóng gói sẵn `src/`, `configs/`, `annotations/` và dataset kèm split của nhóm, không cần upload mã riêng.
3. Gắn Dataset, chọn **GPU T4**, rồi **Save & Run All (Commit)**.
4. Phân tích lỗi (`ocr/07`): Import notebook → **Add Input → Notebook Output** của lần chạy 05/06 → Save & Run All (không cần GPU). Không cần tải checkpoint (~100 MB) về máy; chỉ tải kết quả nhỏ trong `/kaggle/working/error_analysis/`.

Khi chạy trên máy Windows: nếu môi trường trộn NumPy của Anaconda với PyTorch cài bằng pip và DataLoader báo `libiomp5md.dll already initialized`, hãy đặt `workers = 0`.

## Nhật ký thí nghiệm

### Lần 1: Mô hình 2 (`resattn_cbam`), commit `cb60adf`, Kaggle T4
- HPO: 30 lần thử × 50 epoch, mất 2,5 giờ (19 lần hoàn tất, 11 lần bị cắt sớm). Lần thử tốt nhất (#12) đạt 40,2% Strict EM trên val_sub.
- Huấn luyện cuối với 3 seed × 100 epoch (~6 giây/epoch), kết quả trên **val_sub**: Strict EM **62,57 ± 2,54%** · No-Space EM 62,57 ± 2,54% · CER **8,71 ± 0,62%** · 1-NED 91,25 ± 0,62%. Chưa chấm test.
- Nhận xét:
  1. Strict EM bằng No-Space EM: mô hình không bao giờ đặt sai khoảng trắng; cách đọc 2 hàng không cắt ảnh hoạt động đúng.
  2. **10 lần thử tốt nhất đều nằm sát cận dưới** của `augment.strength` (0,5–1,5) và `augment.p_apply` (0,5–0,95): mức tối ưu có thể nằm ngoài khoảng tìm kiếm.
  3. CTC đứng yên khoảng 18–20 epoch đầu (loss ≈ 2,0), trong khi pruner bắt đầu cắt đúng từ epoch 20, nên 14/30 lần thử kết thúc với điểm dưới 3%.
  4. Lỗi: EMA khởi động trong 2.000 bước cố định trên tổng khoảng 6.500 bước, nên decay thực chỉ đạt khoảng 0,8–0,96 và `ema_decay` gần như không có tác dụng (mức ảnh hưởng fANOVA ≈ 0).
  5. Theo fANOVA, các siêu tham số ảnh hưởng nhiều nhất là weight_decay (0,48), p_apply (0,25) và dropout (0,17); lr gần như không ảnh hưởng.
  6. Mô hình học thuộc dữ liệu train: loss train ≈ 0,05, còn Strict EM trên val_sub dừng ở khoảng 60% từ epoch 60.

### Lần 2: sửa theo kết quả lần 1 (áp dụng cho mọi mô hình)
- Mở rộng khoảng tìm kiếm: `augment.strength` 0,0–1,0 và `augment.p_apply` 0,0–0,8. `strength = 0` nghĩa là không tăng cường (xác suất của từng phép biến đổi cũng nhân với strength).
- Pruner chỉ bắt đầu cắt từ epoch 35.
- EMA khởi động bằng 5% tổng số bước (`training.ema_warmup_ratio`), nên decay đạt giá trị cấu hình từ khoảng giữa quá trình huấn luyện.
- Thư mục kết quả có dạng `<EXP>__<mã config>`: đổi config thì tự tạo thư mục mới, không tiếp tục nhầm study của lần chạy trước.
- **Chuyển sang split chung của nhóm** (`lp_ocr_dataset_vi_clean/labels/train_sub|val_sub|test.txt`, 4.220 / 746 / 1.302) thay cho split md5 riêng (4.218 / 748). Tập test không đổi; train_sub/val_sub khác nên **kết quả lần 1 (val_sub cũ) không so trực tiếp được với lần 2**.

**Kết quả lần 2** (commit `52fe0fe`, Kaggle T4):
- HPO: 30 lần thử, 3,1 giờ (24 hoàn tất, 6 cắt sớm). Lần thử tốt nhất #18 đạt **54,0%** Strict EM val_sub sau 50 epoch (lần 1: 40,2%): lr 7,9e-4 · wd 4,4e-3 · batch 32 · warmup 5 · EMA 0,999 · strength 0,68 · p_apply 0,23 · dropout 0,18.
- Huấn luyện cuối, 3 seed × 100 epoch, **val_sub**: Strict EM **60,72 ± 1,33%** · No-Space EM 60,72 ± 1,33% · CER **9,37 ± 0,40%** · 1-NED 90,56 ± 0,37%. Chưa chấm test.
- Nhận xét:
  1. Mức tăng cường tối ưu nằm **giữa** khoảng tìm kiếm mới; learning rate thành siêu tham số quan trọng nhất (fANOVA 0,74).
  2. `batch_size = 32` và `warmup_epochs = 5` đều ở biên lựa chọn: batch 64/128 cho quá ít bước cập nhật trong 50 epoch, chưa thoát giai đoạn CTC đứng yên (khoảng 15 epoch đầu).
  3. HPO tốt hơn rõ ở 50 epoch nhưng sau 100 epoch kết quả vẫn quanh 60%, loss train ≈ 0,03: **siêu tham số không còn là điểm nghẽn**. Bước tiếp theo là phân tích lỗi trên val_sub (`ocr/07`) trước khi đổi mô hình.

### Chuẩn bị phân tích lỗi
- Gán tay số dòng cho 746 ảnh val_sub (`annotations/val_sub_lines.csv`: 493 biển 2 dòng, 253 biển 1 dòng; ngưỡng tỉ lệ khung 2,2 gán sai 78 ảnh), để tách lỗi theo biển 1/2 dòng ngay khi phát triển mà không đụng tới test.
- Chỉ lưu `best.pt` (bỏ `last.pt` không dùng tới): output Kaggle nhẹ đi một nửa.
