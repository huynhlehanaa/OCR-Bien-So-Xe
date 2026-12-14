"""MÔ HÌNH 1 (BASELINE) — Custom CRNN: Plain CNN + BiLSTM + CTC.   ← phần của thành viên làm Mô hình 1

Khung mẫu: điền `CRNN` theo đặc tả rồi chạy ocr/05_crnn_baseline_scratch.ipynb. KHÔNG sửa giao diện `build()`.

Đặc tả đã thống nhất (đầu vào B×C×64×128, xem src/models/__init__.py):
- Backbone CNN thuần: 4–5 block [Conv2d 3×3 + BatchNorm2d + ReLU] + MaxPool. Tổng cộng giảm chiều cao 64 → 2
  (÷32) và chiều ngang 128 → 32 (÷4): ví dụ MaxPool (2,2), (2,2), rồi MaxPool BẤT ĐỐI XỨNG (2,1) ×3
  để chỉ giảm chiều cao, giữ độ dài chuỗi theo chiều ngang.
- Đặc trưng còn C × 2 × 32 → `unfold_rows()` → chuỗi T = 64 bước (hàng trên rồi hàng dưới) để đọc được biển 2 dòng.
- BiLSTM 2 tầng (hidden 256, giống Mô hình 2) → Linear(2·hidden → num_classes).
- Đầu ra logits T×B×num_classes. Khởi tạo ngẫu nhiên (pretrained = False).
"""
import torch.nn as nn

from . import unfold_rows  # noqa: F401  (dùng trong forward khi cài đặt)


class CRNN(nn.Module):
    def __init__(self, cfg, num_classes, input_cfg):
        super().__init__()
        raise NotImplementedError("Mô hình 1 (CRNN baseline) chưa được cài đặt - xem đặc tả ở đầu file.")

    def forward(self, x):  # x: B×C×H×W → T×B×K
        raise NotImplementedError


def build(model_cfg, num_classes, input_cfg):
    return CRNN(model_cfg, num_classes, input_cfg)
