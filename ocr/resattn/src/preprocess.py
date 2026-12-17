"""Tiền xử lý, tăng cường dữ liệu và lấy mẫu lại ký tự hiếm: DÙNG CHUNG MÃ VỚI MÔ HÌNH 1 (ocr/crnn_baseline/dataset.py).

Từ lần 4, Mô hình 2 không còn pipeline dữ liệu riêng: để so sánh công bằng với Mô hình 1 (CRNN baseline), hai mô hình
dùng ĐÚNG MỘT đoạn mã cho mọi thứ trước khi ảnh vào mạng, chỉ khác phần kiến trúc. Mã được import trực tiếp (không
chép lại) nên nếu nhóm sửa pipeline của Mô hình 1 thì Mô hình 2 cũng đổi theo.

- preprocess_plate: biển 2 dòng (w/h < 2.2) được cắt nửa trên/dưới (chồng lấn 5%) rồi ghép ngang thành 1 dải
  → resize 48×192 → tensor 3×48×192 chuẩn hoá [-1, 1].
- augment_plate: xoay ±4°, thu nhỏ-phóng lại / mờ, nén JPEG, sáng-tương phản, nhiễu (trên ảnh gốc, trước khi cắt ghép).
- build_rare_char_sampler: trọng số mỗi ảnh = (trung vị tần suất ký tự / tần suất ký tự hiếm nhất)^0.35, chặn ở 4.
"""
import sys
import unicodedata

import pandas as pd

from .utils import find_repo_root

_ROOT = find_repo_root(__file__)
if _ROOT is None:
    raise ImportError("Không tìm thấy thư mục gốc repo (cần utils/lp_utils.py) để import pipeline của Mô hình 1")
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from ocr.crnn_baseline import config as m1_config  # noqa: E402
from ocr.crnn_baseline.dataset import (  # noqa: E402,F401
    augment_plate,
    build_rare_char_sampler,
    merge_two_line_plate,
    preprocess_plate,
)


def normalize_label(lab):
    """Chuẩn hoá nhãn như Mô hình 1 (NFC, gộp khoảng trắng)."""
    return " ".join(unicodedata.normalize("NFC", lab).split())


def rare_char_sampler(labels, max_weight, seed):
    """WeightedRandomSampler của Mô hình 1 trên danh sách nhãn train_sub."""
    return build_rare_char_sampler(pd.DataFrame({"label": [normalize_label(s) for s in labels]}), max_weight, seed)
