# Mô hình 2: ResNet + CBAM + BiLSTM + CTC (OCR biển số)

Mô hình OCR **viết từ đầu bằng PyTorch thuần** (`pretrained = False`), huấn luyện trên `lp_ocr_dataset_vi_clean/`.

- **Thống nhất với nhóm:** cách chia dữ liệu (`lp_ocr_dataset_vi_clean/labels/train_sub|val_sub|test.txt`) và **6 KPI đánh giá** (`src/metrics.py`).
- **Giống hệt Mô hình 1 (từ lần 4, để so sánh công bằng):** tiền xử lý, tăng cường, lấy mẫu ký tự hiếm, 120 epoch (dùng chung mã `ocr/crnn_baseline/dataset.py`).
- **Thiết kế riêng của Mô hình 2:** kiến trúc, lịch huấn luyện (EMA, warmup/cosine theo bước), dò siêu tham số (`configs/`).

| Notebook | Nội dung |
|---|---|
| `ocr/05_resattn_scratch.ipynb` | A · dò siêu tham số → B · huấn luyện cuối 3 seed → C · chấm test 1 lần cuối (Kaggle T4) |
| `ocr/06_resattn_error_analysis.ipynb` | phân tích lỗi: theo số dòng, loại biển, độ phân giải, dạng & vị trí lỗi, ma trận nhầm lẫn, ảnh nghi nhãn sai |

## Cấu trúc
```text
ocr/resattn/
├── configs/
│   ├── resattn_cbam.yaml        # config đầy đủ: dữ liệu, đầu vào, tăng cường, kiến trúc, huấn luyện, HPO, đánh giá
│   ├── resattn_cbam_stn.yaml    # ablation: `extends: resattn_cbam.yaml`, bật STN (model.stn = homography)
│   └── resnet_noattn.yaml       # ablation: `extends: resattn_cbam.yaml`, bỏ CBAM (model.attention = none)
├── annotations/             # nhãn bổ sung KHÔNG có trong dataset
│   ├── test_lines.csv       # số dòng (1/2) gán tay cho 1.302 ảnh test → 2-Line EM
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
│       ├── __init__.py      # giao diện build() + unfold_rows()
│       ├── stn.py           # khối nắn ảnh: dự đoán 4 góc biển → nắn phối cảnh (homography)
│       └── resattn.py       # [STN] → ResNet + SE/CBAM → BiLSTM/BiGRU/Transformer → CTC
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

## Dữ liệu vào mô hình: dùng chung mã với Mô hình 1 (từ lần 4)
Để so sánh công bằng với Mô hình 1 (CRNN baseline), `src/preprocess.py` **import trực tiếp** pipeline của Mô hình 1 (`ocr/crnn_baseline/dataset.py`), không chép lại, nên hai mô hình chỉ khác phần kiến trúc:

| Phần | Giống hệt Mô hình 1 |
|---|---|
| Tiền xử lý (`preprocess_plate`) | biển có w/h < 2,2 → cắt nửa trên/dưới (chồng lấn 5%) → ghép ngang 1 dải → 48×192, chuẩn hoá [-1, 1] |
| Tăng cường (`augment_plate`) | xoay ±4° · thu nhỏ-phóng lại hoặc mờ · nén JPEG · sáng/tương phản · nhiễu; cố định, không dò |
| Lấy mẫu ký tự hiếm (`build_rare_char_sampler`) | trọng số (trung vị tần suất / tần suất ký tự hiếm nhất)^0,35, chặn ở 4 |
| Số epoch bản cuối | 120 |

Đã kiểm tra: tensor đầu vào của 746 ảnh val_sub, ảnh tăng cường (cùng bộ sinh ngẫu nhiên) và trọng số lấy mẫu **trùng khớp tuyệt đối** với Mô hình 1.

## Kiến trúc
```
ảnh 3×48×192 (biển 2 dòng đã cắt ghép) ─► ResNet + CBAM: 48×192 → 256 × 1 hàng × 48   (backbone)
                                       ─► chuỗi T = 48 ─► BiLSTM 2 tầng ─► CTC (37 lớp)
```
Tổng 8,00M tham số (Mô hình 1: 8,46M). Khối nắn ảnh STN (lần 3, `stn.py`) tắt mặc định vì đầu vào là 2 nửa biển ghép lại; bật lại bằng `configs/resattn_cbam_stn.yaml`. Lần 1–3 dùng đầu vào 64×128 nguyên ảnh, backbone gộp còn 2 hàng rồi nối hàng trên + hàng dưới (`input.rows: 2`, vẫn hỗ trợ).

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

Định nghĩa chi tiết ở đầu `src/metrics.py`. 2-Line EM dùng **số dòng gán tay** (`annotations/test_lines.csv`: 837 biển 2 dòng, 465 biển 1 dòng). Để so được với mô hình của thành viên khác, cả nhóm cần dùng cùng một nguồn số dòng cho KPI này.

## Chạy trên Kaggle (`GPU T4`)
1. Import `ocr/05_resattn_scratch.ipynb` → **GPU T4**, **Internet On** → **Save & Run All**. Notebook tự `git clone` repo (đã gồm dataset, split của nhóm và mã Mô hình 1 dùng chung cho tiền xử lý).
2. Phân tích lỗi: Import `ocr/06_resattn_error_analysis.ipynb` → **Add Input → Notebook Output** của lần chạy 05 → Save & Run All (không cần GPU, không cần tải checkpoint về máy).
3. Chấm test lần cuối: Add Input → Notebook Output của lần chạy trước, đặt `RUN_FINAL_TEST = True` → notebook bỏ qua HPO/seed đã xong, chỉ chấm test.

Khi chạy trên máy Windows: nếu DataLoader báo `libiomp5md.dll already initialized` (NumPy của Anaconda trộn PyTorch cài bằng pip), đặt `workers = 0`.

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

### Lần 2: sửa theo kết quả lần 1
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
  3. HPO tốt hơn rõ ở 50 epoch nhưng sau 100 epoch kết quả vẫn quanh 60%, loss train ≈ 0,03: **siêu tham số không còn là điểm nghẽn**. Bước tiếp theo là phân tích lỗi trên val_sub (`ocr/06_resattn_error_analysis`) trước khi đổi mô hình.

### Chuẩn bị phân tích lỗi
- Gán tay số dòng cho 746 ảnh val_sub (`annotations/val_sub_lines.csv`: 493 biển 2 dòng, 253 biển 1 dòng; ngưỡng tỉ lệ khung 2,2 gán sai 78 ảnh), để tách lỗi theo biển 1/2 dòng ngay khi phát triển mà không đụng tới test.
- Chỉ lưu `best.pt` (bỏ `last.pt` không dùng tới): output Kaggle nhẹ đi một nửa.

### Phân tích lỗi lần 2 (val_sub, 3 seed)
- Strict EM: biển 1 dòng 59,0% · 2 dòng 61,6% → cách đọc 2 hàng không cắt ảnh **không** phải điểm nghẽn.
- 89% lỗi ký tự là đọc nhầm, bỏ sót/thêm chỉ 11% → CTC canh hàng tốt.
- 50,8% ảnh đúng ở mọi seed, 29,6% sai ở mọi seed; bỏ phiếu 3 seed chỉ lên 61,9% → lỗi chủ yếu có hệ thống.
- **Biển nghiêng/méo phối cảnh:** type2 chỉ 37% (ảnh không nhỏ, cao trung vị 42 px, nhưng nghiêng 15–30°), trong khi mb cùng định dạng đạt 77%. Tăng cường hiện chỉ xoay ≤ ~5° trên ~23% ảnh.
- **Ảnh nhỏ:** cao < 20 px (22% val_sub) đạt 45%; biển 2 dòng < 20 px đạt 28%.
- **Chữ cái hiếm ở phần seri:** U, X, Y, Z, R chỉ 15–39 lần trong train_sub (mỗi chữ số ~2.900 lần) → nhầm có hệ thống D→U, N→V, X→K.
- val_sub có 3 biển lặp 10–11 ảnh mỗi biển (4,3% val_sub); hai biển `89A 07379`, `29V 1910` sai ở mọi seed.
- Nhãn sạch: trong 21 ảnh "nghi nhãn sai" chỉ 1 nhãn sai thật (`imgs/train/type2_146.jpg`: `29Z2 6430` → ảnh ghi `29Z2 6340`).

### Tách khỏi khung chung
Nhóm thống nhất mỗi người tự xây mô hình, chỉ dùng chung split và 6 KPI. Bỏ control setup chung (`ocr/04_ocr_control_setup`, `base.yaml`, khung Mô hình 1); thư mục `ocr/recognizer/` đổi thành `ocr/resattn/`, notebook `06`/`07` thành `04_resattn_scratch`/`05_resattn_error_analysis`. Config gộp vào `configs/resattn_cbam.yaml` (mã config đổi, kết quả lần 3 sẽ ở thư mục mới).

### Lần 3: sửa theo phân tích lỗi lần 2
- **STN nắn ảnh** (`model.stn: homography`): mạng định vị dự đoán độ dịch 4 góc (chặn bởi `0,5·tanh`), giải homography 8 ẩn, lấy mẫu lại ảnh trước backbone. Lớp cuối khởi tạo 0 → ban đầu giữ nguyên ảnh; lr × 0,1. Thêm 0,51M tham số.
- **Tăng cường tách 2 nhóm**: hình học (`p_geom`: box lệch, xoay ±20°, phối cảnh 10%, khung nới rộng để không cắt ký tự) và chất lượng ảnh (`p_photo`, `strength`). Bản cũ chỉ xoay ≤ ~5° trên ~23% ảnh.
- **Lấy mẫu lại chữ cái hiếm** (`training.rare_char_power`): ảnh có chữ hiếm (U, X, Y, Z, R…) được lấy nhiều hơn; power = 1 nâng tỉ lệ các ảnh này từ 3,3% lên 13,4% mỗi epoch.
- HPO: batch {16, 32, 64}, warmup {3, 5, 8} (lần 2 tốt nhất ở biên 32 / 5); cố định `ema_decay = 0.999`; thêm `p_geom`, `p_photo`, `rare_char_power`.
- Ablation: `resattn_cbam_nostn.yaml` (bỏ STN) để đo riêng đóng góp của STN.
- Lần 3 không chạy trên Kaggle: chuyển thẳng sang lần 4.

### Lần 4: so sánh công bằng với Mô hình 1 (CRNN baseline)
Mô hình 1 đạt Strict EM 68,36% trên val_sub (Mô hình 2 lần 2: 60,72%). Hai mô hình khác nhau ở cả dữ liệu vào lẫn kiến trúc, nên chưa biết khoảng cách đến từ đâu. Lần 4 đưa mọi thứ trước khi ảnh vào mạng về **giống hệt Mô hình 1**, chỉ còn khác kiến trúc:
- `src/preprocess.py` import trực tiếp `preprocess_plate`, `augment_plate`, `build_rare_char_sampler` từ `ocr/crnn_baseline/dataset.py`. Kiểm tra: tensor 746 ảnh val_sub, ảnh tăng cường (cùng bộ sinh ngẫu nhiên), trọng số lấy mẫu trùng khớp tuyệt đối.
- Đầu vào 48×192 (biển 2 dòng cắt ghép thành 1 dải), `input.rows: 1` → chuỗi 48 bước như CRNN. 120 epoch.
- Bỏ khỏi HPO: `p_geom`, `p_photo`, `strength`, `rare_char_power` (dữ liệu đã cố định). Còn dò: lr, weight_decay, batch, warmup, dropout.
- STN tắt mặc định (đầu vào là 2 nửa biển ghép lại); ablation `resattn_cbam_stn.yaml` bật lại. `resattn_cbam_nostn.yaml` bỏ.
- Vẫn khác Mô hình 1 ngoài kiến trúc: EMA, lr theo bước, HPO 30 lần thử (Mô hình 1: lưới 6 cấu hình), 3 seed (Mô hình 1: 1 seed), 2-Line EM chấm theo số dòng gán tay (Mô hình 1: theo tỉ lệ khung).
- Đổi số notebook cho khớp với notebook chia tập của nhóm (`ocr/04_split_train_val.ipynb`): `05_resattn_scratch` (huấn luyện), `06_resattn_error_analysis` (phân tích lỗi).
