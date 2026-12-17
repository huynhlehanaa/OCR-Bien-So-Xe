"""Danh mục kiến trúc. Giao diện mọi kiến trúc tuân theo (để train.py / hpo.py dùng chung):

    build(model_cfg: dict, num_classes: int, input_cfg: dict) -> nn.Module
        input_cfg = {height: 48, width: 192, channels: 3, rows: 1, ...}   (lấy từ config → input)
    forward(x: FloatTensor[B, C, H, W]) -> logits: FloatTensor[T, B, num_classes]   (chưa softmax)

Lần 4 (mặc định): tiền xử lý của Mô hình 1 đã cắt ghép biển 2 dòng thành 1 dải → rows = 1, T = W/4 = 48.
Tuỳ chọn rows = 2 (lần 1–3, đọc 2 dòng không cắt ảnh): backbone giảm chiều cao H → `rows` hàng và chiều ngang W → W/4, rồi
NỐI THEO HÀNG (hàng trên trước, hàng dưới sau) thành chuỗi T = rows × W/4 = 64 bước:
    feat[B, C, rows, W'] → feat.permute(2, 3, 0, 1).reshape(rows · W', B, C)
Biển 2 dòng: hàng trên đọc dòng trên, hàng dưới đọc dòng dưới. Biển 1 dòng: mô hình tự học phát ký tự ở một
hàng và blank ở hàng còn lại. Dùng `unfold_rows()` bên dưới.

- num_classes đã gồm lớp 0 = CTC blank.
- Viết từ đầu bằng PyTorch (nn.Conv2d, nn.LSTM, ...), KHÔNG dùng backbone torchvision/timm hay trọng số pretrained.
"""
from importlib import import_module

REGISTRY = {
    "resattn": "resattn",    # ResNet + SE/CBAM + BiLSTM/BiGRU/Transformer + CTC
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
