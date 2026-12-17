"""MÔ HÌNH 2 (CẢI TIẾN) — Custom ResNet-Attention + BiLSTM/BiGRU/Transformer + CTC (PyTorch thuần, không pretrained).

Khối nắn ảnh (tuỳ chọn, `stn: homography`): dự đoán 4 góc biển → nắn phối cảnh về C×H×W (xem stn.py).

Backbone (lần 4: đầu vào C×48×192 do tiền xử lý của Mô hình 1 tạo ra - biển 2 dòng đã cắt ghép thành 1 dải, rows = 1):
    stem    Conv3×3(C→32) BN ReLU                                   → 32 × 48 × 192
    stage1  1 block (32→64,   stride 2×2)                           → 64 × 24 × 96
    stage2  2 block (64→128,  stride 2×2)                           → 128 × 12 × 48
    stage3  2 block (128→256, stride 2×1)  giữ chiều ngang          → 256 × 6 × 48
    stage4  2 block (256→256, stride 2×1)                           → 256 × 3 × 48
    collapse Conv(3×1, stride 3×1) BN ReLU                           → 256 × 1 × 48  (`rows` hàng)
    unfold_rows                                                      → chuỗi T = rows × W/4 = 48
(Lần 1–3: đầu vào 64×128 nguyên ảnh, rows = 2 → hàng trên rồi hàng dưới, T = 64.)
Mỗi block: Conv3×3 BN ReLU Conv3×3 BN → [Attention SE | CBAM] → (+ skip nếu residual) → ReLU
Đầu chuỗi: BiLSTM 2 tầng (mặc định) | BiGRU | Transformer-Encoder.

Các công tắc trong config dùng cho thí nghiệm tách thành phần (ablation):
    stn: none/homography   residual: true/false   attention: none/se/cbam   sequence: bilstm/bigru/transformer
"""
import torch
import torch.nn as nn

from . import unfold_rows
from .stn import CornerSTN


# ---------------------------------------------------------------- attention
class SE(nn.Module):
    """Squeeze-and-Excitation (Hu et al., 2018): trọng số theo kênh từ trung bình toàn cục."""

    def __init__(self, ch, reduction=16):
        super().__init__()
        mid = max(8, ch // reduction)
        self.fc = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Conv2d(ch, mid, 1), nn.ReLU(inplace=True),
                                nn.Conv2d(mid, ch, 1), nn.Sigmoid())

    def forward(self, x):
        return x * self.fc(x)


class CBAM(nn.Module):
    """Convolutional Block Attention Module (Woo et al., 2018): attention kênh (avg + max) rồi attention không gian."""

    def __init__(self, ch, reduction=16, spatial_kernel=7):
        super().__init__()
        mid = max(8, ch // reduction)
        self.mlp = nn.Sequential(nn.Conv2d(ch, mid, 1), nn.ReLU(inplace=True), nn.Conv2d(mid, ch, 1))
        self.spatial = nn.Conv2d(2, 1, spatial_kernel, padding=spatial_kernel // 2, bias=False)

    def forward(self, x):
        ca = torch.sigmoid(self.mlp(x.mean((2, 3), keepdim=True)) + self.mlp(x.amax((2, 3), keepdim=True)))
        x = x * ca
        sa = torch.sigmoid(self.spatial(torch.cat([x.mean(1, keepdim=True), x.amax(1, keepdim=True)], 1)))
        return x * sa


def make_attention(kind, ch):
    return {"none": nn.Identity, "se": SE, "cbam": CBAM}[kind](ch) if kind != "none" else nn.Identity()


# ---------------------------------------------------------------- backbone
class Block(nn.Module):
    def __init__(self, cin, cout, stride, residual=True, attention="cbam"):
        super().__init__()
        self.conv1 = nn.Conv2d(cin, cout, 3, stride, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(cout)
        self.conv2 = nn.Conv2d(cout, cout, 3, 1, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(cout)
        self.attn = make_attention(attention, cout)
        self.act = nn.ReLU(inplace=True)
        self.residual = residual
        self.short = None
        if residual and (stride != (1, 1) or cin != cout):
            self.short = nn.Sequential(nn.Conv2d(cin, cout, 1, stride, bias=False), nn.BatchNorm2d(cout))

    def forward(self, x):
        y = self.act(self.bn1(self.conv1(x)))
        y = self.attn(self.bn2(self.conv2(y)))
        if self.residual:
            y = y + (x if self.short is None else self.short(x))
        return self.act(y)


class Backbone(nn.Module):
    def __init__(self, in_ch, img_h, rows=2, widths=(64, 128, 256, 256), depths=(1, 2, 2, 2), residual=True,
                 attention="cbam", stem=32):
        super().__init__()
        strides = [(2, 2), (2, 2), (2, 1), (2, 1)]
        layers = [nn.Conv2d(in_ch, stem, 3, 1, 1, bias=False), nn.BatchNorm2d(stem), nn.ReLU(inplace=True)]
        cin = stem
        for w, d, s in zip(widths, depths, strides):
            for k in range(d):
                layers.append(Block(cin, w, s if k == 0 else (1, 1), residual, attention))
                cin = w
        self.features = nn.Sequential(*layers)
        k = (img_h // 16) // rows                 # 64 → 4 hàng sau stage4 → gộp về `rows` hàng
        self.collapse = nn.Sequential(nn.Conv2d(cin, cin, (k, 1), (k, 1), bias=False), nn.BatchNorm2d(cin), nn.ReLU(inplace=True))
        self.out_channels = cin

    def forward(self, x):
        return unfold_rows(self.collapse(self.features(x)))   # B×C×rows×W' → (rows·W')×B×C


# ---------------------------------------------------------------- sequence head
class SeqHead(nn.Module):
    def __init__(self, kind, d_in, hidden=256, layers=2, dropout=0.1, nhead=4, max_t=256):
        super().__init__()
        self.kind = kind
        if kind in ("bilstm", "bigru"):
            rnn = nn.LSTM if kind == "bilstm" else nn.GRU
            self.rnn = rnn(d_in, hidden, num_layers=layers, bidirectional=True, dropout=dropout if layers > 1 else 0.0)
            self.d_out = 2 * hidden
        elif kind == "transformer":
            self.pos = nn.Parameter(torch.zeros(max_t, 1, d_in))
            nn.init.trunc_normal_(self.pos, std=0.02)
            layer = nn.TransformerEncoderLayer(d_in, nhead, dim_feedforward=2 * d_in, dropout=dropout, norm_first=True)
            self.enc = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
            self.d_out = d_in
        else:
            raise ValueError(f"sequence '{kind}' không hỗ trợ")

    def forward(self, s):  # T×B×C
        if self.kind == "transformer":
            return self.enc(s + self.pos[: s.shape[0]])
        return self.rnn(s)[0]


class ResAttnOCR(nn.Module):
    def __init__(self, cfg, num_classes, input_cfg):
        super().__init__()
        stn = cfg.get("stn", "none")
        if stn not in ("none", "homography"):
            raise ValueError(f"stn '{stn}' không hợp lệ (none | homography)")
        self.stn = (CornerSTN(input_cfg["channels"], (input_cfg["height"], input_cfg["width"]), cfg.get("stn_max_shift", 0.5))
                    if stn == "homography" else None)
        self.stn_lr_scale = float(cfg.get("stn_lr_scale", 1.0))
        self.backbone = Backbone(input_cfg["channels"], input_cfg["height"], input_cfg.get("rows", 2),
                                 tuple(cfg.get("widths", (64, 128, 256, 256))),
                                 tuple(cfg.get("depths", (1, 2, 2, 2))), cfg.get("residual", True),
                                 cfg.get("attention", "cbam"), cfg.get("stem", 32))
        self.drop = nn.Dropout(cfg.get("dropout", 0.1))
        self.seq = SeqHead(cfg.get("sequence", "bilstm"), self.backbone.out_channels, cfg.get("hidden", 256),
                           cfg.get("seq_layers", 2), cfg.get("dropout", 0.1), cfg.get("nhead", 4))
        self.fc = nn.Linear(self.seq.d_out, num_classes)
        self._init(cfg.get("residual", True))

    def _init(self, residual):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
        if residual:  # zero-init BN cuối mỗi nhánh residual: block bắt đầu ~ hàm đồng nhất → train từ đầu ổn định hơn
            for m in self.modules():
                if isinstance(m, Block):
                    nn.init.zeros_(m.bn2.weight)

    def forward(self, x):
        if self.stn is not None:
            x = self.stn(x)                                      # nắn ảnh trước khi đọc
        return self.fc(self.seq(self.drop(self.backbone(x))))   # T×B×K

    def param_groups(self):
        """Nhóm tham số cho optimizer: khối nắn ảnh học với lr × stn_lr_scale (train.py đọc khoá lr_scale)."""
        if self.stn is None:
            return [{"params": list(self.parameters()), "lr_scale": 1.0}]
        stn_ids = {id(p) for p in self.stn.parameters()}
        return [{"params": [p for p in self.parameters() if id(p) not in stn_ids], "lr_scale": 1.0},
                {"params": list(self.stn.parameters()), "lr_scale": self.stn_lr_scale}]


def build(model_cfg, num_classes, input_cfg):
    h, rows = input_cfg["height"], input_cfg.get("rows", 2)
    assert h % 16 == 0 and (h // 16) % rows == 0, "chiều cao đầu vào phải chia hết cho 16 × rows"
    return ResAttnOCR(model_cfg, num_classes, input_cfg)
