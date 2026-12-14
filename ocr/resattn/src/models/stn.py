"""Khối nắn ảnh (Spatial Transformer) theo 4 góc — PyTorch thuần, học từ đầu cùng mô hình (không cần nhãn góc).

Một mạng định vị nhỏ nhìn ảnh thu nhỏ 32×64 và dự đoán độ dịch của 4 góc biển so với 4 góc ảnh. Từ 4 cặp điểm
(góc khung đầu ra → góc biển trong ảnh vào) giải ra phép chiếu phối cảnh H (homography, 8 ẩn), rồi lấy mẫu lại ảnh
để biển nghiêng / méo phối cảnh thành khung chữ nhật thẳng trước khi đưa vào backbone.

- Độ dịch mỗi góc = max_shift · tanh(·) → bị chặn, 4 góc không thể vượt qua tâm ảnh (max_shift < 1).
- Lớp cuối khởi tạo bằng 0 → lúc đầu H = đồng nhất (ảnh giữ nguyên), mô hình học từ trạng thái giống hệt bản không STN.
- Giải hệ 8×8 và tính lưới lấy mẫu ở FP32 (tắt autocast) để ổn định số học khi train AMP.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

_BASE = torch.tensor([[-1.0, -1.0], [1.0, -1.0], [1.0, 1.0], [-1.0, 1.0]])   # (x, y): trên-trái, trên-phải, dưới-phải, dưới-trái


def homography_from_corners(dst):
    """dst: B×4×2 (vị trí 4 góc biển trong ảnh vào, toạ độ chuẩn hoá) → H: B×3×3 sao cho [x, y, 1] ~ H·[u, v, 1]
    với (u, v) là 4 góc khung đầu ra (_BASE)."""
    b = dst.shape[0]
    src = _BASE.to(dst).expand(b, 4, 2)
    u, v = src[..., 0], src[..., 1]
    x, y = dst[..., 0], dst[..., 1]
    one, zero = torch.ones_like(u), torch.zeros_like(u)
    rows_x = torch.stack([u, v, one, zero, zero, zero, -u * x, -v * x], -1)
    rows_y = torch.stack([zero, zero, zero, u, v, one, -u * y, -v * y], -1)
    A = torch.cat([rows_x, rows_y], 1)                                  # B×8×8
    rhs = torch.cat([x, y], 1)                                          # B×8
    h = torch.linalg.solve(A, rhs)
    return torch.cat([h, torch.ones(b, 1, device=h.device, dtype=h.dtype)], 1).view(b, 3, 3)


class CornerSTN(nn.Module):
    def __init__(self, in_ch, out_hw, max_shift=0.5, loc_hw=(32, 64)):
        super().__init__()
        self.out_hw, self.max_shift, self.loc_hw = tuple(out_hw), float(max_shift), tuple(loc_hw)

        def cbr(ci, co):
            return [nn.Conv2d(ci, co, 3, 1, 1, bias=False), nn.BatchNorm2d(co), nn.ReLU(inplace=True)]

        self.loc = nn.Sequential(*cbr(in_ch, 32), nn.MaxPool2d(2),     # 16×32
                                 *cbr(32, 64), nn.MaxPool2d(2),        # 8×16
                                 *cbr(64, 128), nn.MaxPool2d(2),       # 4×8
                                 *cbr(128, 128), nn.AdaptiveAvgPool2d((2, 4)),
                                 nn.Flatten(), nn.Linear(128 * 8, 256), nn.ReLU(inplace=True))
        self.head = nn.Linear(256, 8)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)
        h, w = self.out_hw
        ys = (torch.arange(h, dtype=torch.float32) * 2 + 1) / h - 1    # tâm điểm ảnh (align_corners=False)
        xs = (torch.arange(w, dtype=torch.float32) * 2 + 1) / w - 1
        gy, gx = torch.meshgrid(ys, xs, indexing="ij")
        self.register_buffer("grid_uv", torch.stack([gx, gy, torch.ones_like(gx)], -1).view(-1, 3), persistent=False)

    def corners(self, x):
        """Vị trí 4 góc biển dự đoán trong ảnh vào: B×4×2 (toạ độ chuẩn hoá [-1, 1])."""
        small = F.interpolate(x, size=self.loc_hw, mode="bilinear", align_corners=False)
        off = self.max_shift * torch.tanh(self.head(self.loc(small)).float().view(-1, 4, 2))
        return _BASE.to(off) + off

    def forward(self, x):
        dst = self.corners(x)
        with torch.autocast(device_type=x.device.type, enabled=False):
            H = homography_from_corners(dst.float())
            p = self.grid_uv @ H.transpose(1, 2)                         # B×(h·w)×3
            grid = (p[..., :2] / p[..., 2:].clamp(min=1e-6)).view(-1, *self.out_hw, 2)
            out = F.grid_sample(x.float(), grid, mode="bilinear", padding_mode="border", align_corners=False)
        return out.to(x.dtype)
