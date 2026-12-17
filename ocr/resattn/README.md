# Mô hình 2: ResNet + BiLSTM + Self-attention + CTC (OCR biển số)

Mô hình OCR **viết từ đầu bằng PyTorch thuần** (`pretrained = False`), huấn luyện trên `lp_ocr_dataset_vi_clean/`.

- **Thống nhất với nhóm:** cách chia dữ liệu (`lp_ocr_dataset_vi_clean/labels/train_sub|val_sub|test.txt`) và **6 KPI đánh giá** (`src/metrics.py`).
- **Giống hệt Mô hình 1 (để so sánh công bằng):** tiền xử lý, tăng cường, lấy mẫu ký tự hiếm, 120 epoch (dùng chung mã `ocr/crnn_baseline/dataset.py`).
- **Thiết kế riêng của Mô hình 2:** kiến trúc (khối residual), lịch lr theo bước (warmup + cosine), dò siêu tham số (`configs/`).

| Notebook | Nội dung |
|---|---|
| `01_train_resattn.ipynb` | A · dò siêu tham số → B · huấn luyện cuối 3 seed → C · chấm test 1 lần cuối (Kaggle T4) |
| `02_error_analysis_resattn.ipynb` | phân tích lỗi: theo số dòng, loại biển, độ phân giải, dạng & vị trí lỗi, ma trận nhầm lẫn, ảnh nghi nhãn sai |
| `03_diagnose_resattn.ipynb` | chẩn đoán vì sao Mô hình 2 học chậm hơn Mô hình 1: 8 biến thể (EMA, khởi tạo, CRNN đối chứng), cùng siêu tham số Mô hình 1, 40 epoch (~40–60 phút T4) |
| `04_attention_screen_resattn.ipynb` | sàng lọc attention: SE, CBAM, Transformer encoder, BiLSTM + self-attention so với ResNet + BiLSTM; 3 seed × 40 epoch (~1 giờ T4) |

## Cấu trúc
```text
ocr/resattn/
├── 01_train_resattn.ipynb            # A · HPO → B · huấn luyện cuối 3 seed → C · chấm test (Kaggle T4)
├── 02_error_analysis_resattn.ipynb   # phân tích lỗi trên val_sub (hoặc test sau lần chấm cuối)
├── 03_diagnose_resattn.ipynb         # chẩn đoán học chậm: EMA / khởi tạo / CRNN đối chứng (chỉ train_sub, val_sub)
├── 04_attention_screen_resattn.ipynb # sàng lọc SE / CBAM / self-attention, 3 seed (chỉ train_sub, val_sub)
├── configs/
│   ├── resnet_bilstm_sa.yaml    # config chính, đầy đủ: dữ liệu, đầu vào, tăng cường, kiến trúc, huấn luyện, HPO, đánh giá
│   └── resnet_transformer.yaml  # đối chứng: `extends: resnet_bilstm_sa.yaml`, Transformer encoder 4 lớp thay BiLSTM + self-attention
├── annotations/             # nhãn bổ sung KHÔNG có trong dataset
│   ├── test_lines.csv       # số dòng (1/2) gán tay cho 1.302 ảnh test → phân tích lỗi trên test
│   └── val_sub_lines.csv    # số dòng (1/2) gán tay cho 746 ảnh val_sub → phân tích lỗi khi phát triển
├── src/
│   ├── utils.py             # tìm dataset, đọc config, đọc & kiểm tra split của nhóm, seed
│   ├── charset.py           # 36 ký tự + CTC blank, giải mã greedy
│   ├── preprocess.py        # import tiền xử lý, tăng cường, bộ lấy mẫu ký tự hiếm của Mô hình 1 (ocr/crnn_baseline)
│   ├── dataset.py           # Dataset PyTorch (nạp ảnh vào RAM), collate CTC
│   ├── metrics.py           # 6 KPI của nhóm + đo số tham số & độ trễ + căn chỉnh lỗi (edit_ops)
│   ├── train.py             # train_one(): vòng huấn luyện · evaluate_checkpoint(): chấm 1 checkpoint
│   ├── hpo.py               # dò siêu tham số bằng Optuna
│   └── models/
│       ├── __init__.py      # giao diện build()
│       ├── resattn.py       # ResNet + SE/CBAM → BiLSTM/BiGRU/Transformer (+ self-attention) → CTC
│       └── crnn_m1.py       # đối chứng: CRNN của Mô hình 1 trong vòng huấn luyện này (chỉ notebook 03)
└── results/<EXP>__<mã config>/   # chạy trên máy: hpo/, seed_*/ (best.pt, results.csv, summary.json), bảng tổng hợp
```

## Dữ liệu & cách chia (theo nhóm)
```
train gốc (4.966) ── StratifiedGroupKFold ──► train_sub.txt (4.220) : huấn luyện
                     nhóm = biển số           val_sub.txt   (746)   : dò siêu tham số, chọn best.pt
                     phân tầng = type
val gốc (1.302)   ──────────────────────────► test.txt      (1.302) : ĐÓNG BĂNG, chỉ chấm 1 lần cuối
```
Mỗi lần huấn luyện đều chạy `verify_split()`: train_sub ∪ val_sub = train, test = val, không biển số nào nằm ở hai tập, mọi ảnh tồn tại. SHA-256 của 3 file split được ghi vào `summary.json` để biết kết quả chạy trên phiên bản split nào.

## Dữ liệu vào mô hình: dùng chung mã với Mô hình 1
Để so sánh công bằng với Mô hình 1 (CRNN baseline), `src/preprocess.py` **import trực tiếp** pipeline của Mô hình 1 (`ocr/crnn_baseline/dataset.py`), không chép lại, nên hai mô hình chỉ khác phần kiến trúc:

| Phần | Giống hệt Mô hình 1 |
|---|---|
| Tiền xử lý (`preprocess_plate`) | biển có w/h < 2,2 → cắt nửa trên/dưới (chồng lấn 5%) → ghép ngang 1 dải → 48×192, chuẩn hoá [-1, 1] |
| Tăng cường (`augment_plate`) | xoay ±4° · thu nhỏ-phóng lại hoặc mờ · nén JPEG · sáng/tương phản · nhiễu; cố định, không dò |
| Lấy mẫu ký tự hiếm (`build_rare_char_sampler`) | trọng số (trung vị tần suất / tần suất ký tự hiếm nhất)^0,35, chặn ở 4 |
| Số epoch bản cuối | 120 |

Đã kiểm tra: tensor đầu vào của 746 ảnh val_sub, ảnh tăng cường (cùng bộ sinh ngẫu nhiên) và trọng số lấy mẫu **trùng khớp tuyệt đối** với Mô hình 1.

Vẫn khác Mô hình 1 ngoài kiến trúc: lr đổi theo từng bước (warmup + cosine; Mô hình 1 đổi theo epoch), HPO 30 lần thử (Mô hình 1: lưới 6 cấu hình), 3 seed (Mô hình 1: 1 seed), latency tính cả giải mã CTC. Từ lần 2, Mô hình 2 không dùng EMA và khởi tạo LSTM/Linear giống Mô hình 1.

## Kiến trúc
```
ảnh 3×48×192 (biển 2 dòng đã cắt ghép) ─► ResNet (7 khối residual): 48×192 → 256 × 1 hàng × 48   (backbone)
                                       ─► chuỗi T = 48 ─► BiLSTM 2 tầng ─► 1 lớp self-attention (4 đầu, residual + LayerNorm) ─► CTC (37 lớp)
```
Tổng 9,01M tham số (Mô hình 1: 8,46M; bản không self-attention: 7,96M; bản Transformer: 7,49M). Self-attention cho mỗi bước của chuỗi nhìn toàn bộ 48 bước, vd nối hàng trên ↔ hàng dưới của biển 2 dòng đã cắt ghép. Khởi tạo: conv kaiming, LSTM/Linear xavier + orthogonal (như Mô hình 1), không zero-init nhánh residual.

```python
forward(x: Tensor[B, 3, 48, 192]) -> logits: Tensor[T=48, B, 37]      # chưa softmax, lớp 0 = blank
```

## Quy trình: dò siêu tham số → huấn luyện cuối → chấm test
| Giai đoạn | Nội dung | Dữ liệu |
|---|---|---|
| A · HPO | Optuna TPE, **30 lần thử × 50 epoch**, cắt sớm (MedianPruner, từ epoch 35), seed 42 | train_sub → val_sub |
| B · Huấn luyện cuối | bộ siêu tham số tốt nhất × **3 seed × 120 epoch** | train_sub, chọn best.pt trên val_sub |
| C · Chấm test | **1 lần duy nhất**, sau khi chốt mô hình | test |

Không gian tìm kiếm (`hpo.space`): `lr`, `weight_decay`, `batch_size`, `warmup_epochs`, `model.dropout`. HPO lưu tiến độ vào `hpo/study.db`, bị ngắt thì chạy lại sẽ tiếp tục. Thư mục kết quả có dạng `<EXP>__<mã config>`: đổi config thì tự sang thư mục mới.

## 6 KPI (theo thống nhất của nhóm; chấm trên test, mean ± std qua 3 seed)
**Strict EM (%) · No-Space EM (%) · CER (%) · 1-NED (%) · 2-Line EM (%) · Params (M) / Latency (ms)**

Định nghĩa chi tiết ở đầu `src/metrics.py`. 2-Line EM xác định biển 2 dòng **theo tỉ lệ khung w/h < 2.2**, lấy trực tiếp từ mã Mô hình 1 (`load_split_dataframe`), nên KPI này so được trực tiếp với Mô hình 1. Tỉ lệ khung xếp sai số dòng ở 10,9% ảnh test so với nhãn gán tay (`annotations/`); sai lệch này như nhau cho cả hai mô hình. Nhãn gán tay chỉ dùng trong notebook phân tích lỗi để xem riêng các biển bị cắt sai.

## Chạy trên Kaggle (`GPU T4`)
1. Import `ocr/resattn/01_train_resattn.ipynb` → **GPU T4**, **Internet On** → **Save & Run All**. Notebook tự `git clone` repo (đã gồm dataset, split của nhóm và mã Mô hình 1 dùng chung cho tiền xử lý).
2. Phân tích lỗi: Import `ocr/resattn/02_error_analysis_resattn.ipynb` → **Add Input → Notebook Output** của lần chạy 01 → Save & Run All (không cần GPU, không cần tải checkpoint về máy).
3. Chấm test lần cuối: Add Input → Notebook Output của lần chạy trước, đặt `RUN_FINAL_TEST = True` → notebook bỏ qua HPO/seed đã xong, chỉ chấm test.

Khi chạy trên máy Windows: nếu DataLoader báo `libiomp5md.dll already initialized` (NumPy của Anaconda trộn PyTorch cài bằng pip), đặt `workers = 0`.

## Nhật ký thí nghiệm

### Lần 1: ResNet + CBAM, EMA bật (commit 28731c3)
Kết quả val_sub, 3 seed (test chưa chấm). Mô hình 1 (1 seed): Strict EM 68,36 · CER 8,17 · 1-NED 91,72 · 2-Line EM 64,10.

| Config | Strict EM | CER | 1-NED | 2-Line EM |
|---|---|---|---|---|
| ResNet + CBAM | 56,34 ± 1,12 | 12,34 ± 0,49 | 87,54 ± 0,44 | 53,24 ± 0,43 |
| ResNet, không attention | 60,72 ± 0,22 | 11,24 ± 0,14 | 88,62 ± 0,13 | 56,28 ± 0,17 |

Mô hình 2 đứng ở EM = 0 tới epoch 15–20, trong khi Mô hình 1 thoát ở epoch 6. Mọi lần thử HPO với batch 64 đều gần 0%. HPO 50 epoch/lần thử vì vậy bị lệch.

### Chẩn đoán: notebook 03 (commit 8ce9fa3)
Cùng siêu tham số Mô hình 1, 1 seed, 40 epoch, val_sub:

| Biến thể | Thoát đứng yên (epoch) | EM @20 | EM tốt nhất |
|---|---|---|---|
| CRNN Mô hình 1 trong vòng huấn luyện Mô hình 2 (đối chứng) | 7 | 60,2 | 65,9 |
| ResNet như lần 1 (EMA, khởi tạo LSTM mặc định, zero-init) | 37 | 0 | 23,3 |
| … tắt EMA | 20 | 17,2 | 45,2 |
| … tắt EMA + khởi tạo LSTM như Mô hình 1 | 12 | 43,8 | 57,2 |
| … tắt EMA + bỏ zero-init | 12 | 46,0 | 61,1 |
| … tắt EMA + cả hai (= lần 2) | 8 | 55,4 | 63,5 |
| … như trên + CBAM | 11 | 49,5 | 60,9 |

Vòng huấn luyện không lỗi (đối chứng tái tạo được Mô hình 1). Nguyên nhân học chậm là EMA (số đo val trễ ~17 epoch) và khởi tạo. CBAM vẫn kém 2,7 điểm sau khi sửa.

### Sàng lọc attention: notebook 04 (commit 9cdea77)
CBAM chỉ là một trong các loại attention dự tính. Cùng siêu tham số Mô hình 1, không EMA, khởi tạo như Mô hình 1, **3 seed** × 40 epoch, val_sub. Δ EM so với mốc, so từng cặp cùng seed; "rõ" = |Δ trung bình| ≥ 2 và cùng chiều ở cả 3 seed.

| Biến thể | Tham số | Strict EM | CER | Δ EM (từng seed) | Thoát đứng yên (epoch) | Kết luận |
|---|---|---|---|---|---|---|
| ResNet + BiLSTM (mốc) | 7,96M | 62,78 ± 1,88 | 9,99 | — | 8,0 | — |
| + SE trong khối residual | 8,00M | 64,21 ± 1,19 | 9,92 | +4,6 / +1,2 / −1,5 | 7,3 | không khác biệt rõ |
| + CBAM trong khối residual | 8,00M | 61,48 ± 1,40 | 10,78 | +0,9 / 0,0 / −4,8 | 9,7 | không khác biệt rõ, chậm hơn 30% |
| Transformer encoder 4 lớp thay BiLSTM | 7,49M | 67,07 ± 1,95 | 9,18 | +6,7 / +6,0 / +0,1 | 7,3 | **tốt hơn rõ** |
| BiLSTM + 1 lớp self-attention | 9,01M | **67,29 ± 0,94** | 9,25 | +5,2 / +5,4 / +3,0 | **5,3** | **tốt hơn rõ** |

Attention trong backbone (SE, CBAM) không giúp; self-attention trên chuỗi giúp khoảng +4,5 điểm. Transformer ít tham số hơn mốc mà vẫn thắng, nên phần thắng không chỉ do dung lượng mô hình. Chọn **BiLSTM + self-attention** làm config chính: ngang Transformer về EM nhưng ổn định hơn giữa các seed và thoát đứng yên sớm nhất (có lợi cho HPO 50 epoch/lần thử). Lịch cosine 40 epoch hội tụ nhanh hơn lịch 120 epoch, nên chưa so được với Mô hình 1 ở bước này.

### Lần 2: ResNet + BiLSTM + self-attention, không EMA, khởi tạo như Mô hình 1
Config `resnet_bilstm_sa.yaml` (đối chứng `resnet_transformer.yaml`). Chưa có kết quả.

**Ghi chú về pipeline dùng chung (đúng cho cả hai mô hình):** so với số dòng gán tay, ngưỡng tỉ lệ khung 2.2 **cắt đôi 141 biển 1 dòng** trên test (78 trên val_sub) và chỉ bỏ sót 1 biển 2 dòng. Mô hình 1 đọc đúng 19,9% nhóm biển 1 dòng bị cắt đôi, so với 81,2% ở biển 1 dòng được xử lý đúng (test). Notebook `02_error_analysis_resattn` có bảng riêng cho nhóm này.
