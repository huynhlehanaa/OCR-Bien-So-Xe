"""Danh mục mô hình OCR. GIAO DIỆN CHUNG mọi mô hình phải tuân theo (để train/đánh giá dùng chung):

    build(model_cfg: dict, num_classes: int, input_cfg: dict) -> nn.Module
        input_cfg = {height: 64, width: 128, channels: 3, rows: 2}   (lấy từ base.yaml → input)
    forward(x: FloatTensor[B, C, H, W]) -> logits: FloatTensor[T, B, num_classes]   (chưa softmax)

ĐỌC 2 DÒNG KHÔNG CẮT ẢNH: backbone giảm chiều cao H → `rows` (= 2) hàng và chiều ngang W → W/4, rồi
NỐI THEO HÀNG (hàng trên trước, hàng dưới sau) thành chuỗi T = rows × W/4 = 64 bước:
    feat[B, C, rows, W'] → feat.permute(2, 3, 0, 1).reshape(rows · W', B, C)
Biển 2 dòng: hàng trên đọc dòng trên, hàng dưới đọc dòng dưới. Biển 1 dòng: mô hình tự học phát ký tự ở một
hàng và blank ở hàng còn lại. Dùng `unfold_rows()` bên dưới để mọi mô hình nối giống hệt nhau.

- num_classes đã gồm lớp 0 = CTC blank.
- Viết từ đầu bằng PyTorch (nn.Conv2d, nn.LSTM, ...), KHÔNG dùng backbone torchvision/timm hay trọng số pretrained.
"""
from importlib import import_module

REGISTRY = {
    "crnn": "crnn",          # Mô hình 1 (baseline): Plain CNN + BiLSTM + CTC
    "resattn": "resattn",    # Mô hình 2 (cải tiến): ResNet + SE/CBAM + BiLSTM/BiGRU/Transformer + CTC
}


def unfold_rows(feat):
    """B×C×R×W' → (R·W')×B×C, hàng trên trước rồi hàng dưới."""
    b, c, r, w = feat.shape
    return feat.permute(2, 3, 0, 1).reshape(r * w, b, c)


def build_model(model_cfg, num_classes, input_cfg):
    name = model_cfg["name"]
    if name not in REGISTRY:
        raise KeyError(f"Mô hình '{name}' chưa đăng ký. Có: {list(REGISTRY)}")
    mod = import_module(f".{REGISTRY[name]}", __name__)
    return mod.build(model_cfg, num_classes, input_cfg)
