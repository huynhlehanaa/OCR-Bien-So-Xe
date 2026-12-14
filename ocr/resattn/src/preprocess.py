"""Tiền xử lý & tăng cường dữ liệu cho ảnh biển số (chỉ dùng OpenCV/NumPy, không cần PyTorch).

KHÔNG cắt biển 2 dòng: ảnh được resize nguyên về H×W. Mô hình gộp chiều cao còn `rows` (= 2) hàng rồi nối
hàng trên + hàng dưới thành một chuỗi cho CTC, nên tự đọc được cả biển 1 dòng lẫn 2 dòng mà không cần biết
trước số dòng (tỉ lệ khung ảnh xác định sai số dòng ở 10,9% ảnh test).
"""
import cv2
import numpy as np


def to_model_input(img, height=64, width=128):
    """Ảnh biển (H0×W0×3, RGB uint8) → ảnh đầu vào mô hình height×width×3 uint8."""
    interp = cv2.INTER_AREA if img.shape[0] > height else cv2.INTER_LINEAR
    return cv2.resize(img, (width, height), interpolation=interp)


def normalize(x, mean=0.5, std=0.5):
    """uint8 H×W×C → float32 C×H×W đã chuẩn hoá."""
    return ((x.astype(np.float32) / 255.0 - mean) / std).transpose(2, 0, 1)


class PlateAugment:
    """Tăng cường mô phỏng ảnh biển thật, gồm 2 nhóm độc lập, mỗi nhóm có xác suất riêng (dò bằng HPO):

    A. Hình học (p_geom): box detector lệch (nới/co từng cạnh), xoay tới ±rotate_deg, méo phối cảnh. Phân tích lỗi
       lần 2 cho thấy biển nghiêng 15–30° (type2) chỉ đọc đúng 37%, trong khi bản cũ chỉ xoay ≤ ~5°. Khung ảnh được
       NỚI RỘNG theo phép biến đổi để không cắt mất ký tự ở hai đầu biển.
    B. Chất lượng ảnh (p_photo): thu nhỏ rồi phóng lại, mờ, sáng/tối, nhiễu. `strength` nhân độ lớn và xác suất
       của từng phép (0 = tắt). Không lật ngang/dọc (làm đổi nghĩa ký tự)."""

    def __init__(self, cfg, rng=None):
        self.c = cfg
        self.rng = rng or np.random.default_rng()

    def set_rng(self, rng):
        self.rng = rng

    def __call__(self, img):
        c, r = self.c, self.rng
        if not c.get("enabled", True):
            return img
        if r.random() < c.get("p_geom", 0.0):
            img = self._bbox_jitter(img, c["bbox_jitter"])
            img = self._geometric(img, c["rotate_deg"], c["perspective"])
        if r.random() < c.get("p_photo", 0.0):
            img = self._photometric(img, c.get("strength", 1.0))
        return img

    def _photometric(self, img, k):
        c, r = self.c, self.rng
        if r.random() < min(1.0, c["p_downscale"] * k):
            f = r.uniform(*c["downscale_range"])
            h, w = img.shape[:2]
            small = cv2.resize(img, (max(4, int(w * f)), max(4, int(h * f))), interpolation=cv2.INTER_AREA)
            img = cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)
        if r.random() < min(1.0, c["p_blur"] * k):
            img = cv2.GaussianBlur(img, (3, 3), r.uniform(0.3, 1.2))
        ct, br = min(0.9, c["contrast"] * k), min(0.9, c["brightness"] * k)
        a = 1.0 + r.uniform(-ct, ct)
        b = 255.0 * r.uniform(-br, br) * 0.5
        img = np.clip(img.astype(np.float32) * a + b + (128 * (1 - a)), 0, 255)
        if r.random() < min(1.0, c["p_noise"] * k):
            img = img + r.normal(0, r.uniform(1, max(1.0, c["noise_std"] * k)), img.shape)
        return np.clip(img, 0, 255).astype(np.uint8)

    def _bbox_jitter(self, img, j):
        """Nới tối đa j, co tối đa j/2 mỗi cạnh (co ít hơn để không cắt vào ký tự sát mép)."""
        if j <= 0:
            return img
        h, w = img.shape[:2]
        dl, dr = (self.rng.uniform(-j / 2, j, 2) * w).astype(int)
        dt, db = (self.rng.uniform(-j / 2, j, 2) * h).astype(int)
        pad = [max(0, dt), max(0, db), max(0, dl), max(0, dr)]
        if any(pad):
            img = cv2.copyMakeBorder(img, *pad, cv2.BORDER_REPLICATE)
        h2, w2 = img.shape[:2]
        y0, y1 = max(0, -dt), h2 - max(0, -db)
        x0, x1 = max(0, -dl), w2 - max(0, -dr)
        if (y1 - y0) < 0.6 * h or (x1 - x0) < 0.6 * w:
            return img
        return img[y0:y1, x0:x1]

    def _geometric(self, img, deg, persp):
        """Phối cảnh (lệch ngẫu nhiên 4 góc) rồi xoay; khung đầu ra bao trọn ảnh sau biến đổi."""
        h, w = img.shape[:2]
        src = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
        dst = src + self.rng.uniform(-persp, persp, (4, 2)).astype(np.float32) * np.float32([w, h])
        M = cv2.getPerspectiveTransform(src, dst).astype(np.float64)
        R = cv2.getRotationMatrix2D((w / 2, h / 2), self.rng.uniform(-deg, deg), 1.0)
        M = np.vstack([R, [0, 0, 1]]) @ M
        pts = cv2.perspectiveTransform(src[None].astype(np.float64), M)[0]
        x0, y0 = np.floor(pts.min(0)).astype(int)
        x1, y1 = np.ceil(pts.max(0)).astype(int)
        M = np.array([[1, 0, -x0], [0, 1, -y0], [0, 0, 1]], np.float64) @ M
        ow, oh = max(4, int(x1 - x0)), max(4, int(y1 - y0))
        return cv2.warpPerspective(img, M, (ow, oh), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
