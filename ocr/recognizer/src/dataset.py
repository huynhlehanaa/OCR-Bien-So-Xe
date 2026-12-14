"""Dataset PyTorch cho OCR biển số + collate cho CTC. Nạp toàn bộ ảnh vào RAM (~30 MB)."""
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from .preprocess import PlateAugment, normalize, to_model_input
from .utils import SPLITS_DIR, load_line_labels, read_split


def _read_rgb(path):
    im = cv2.imdecode(np.fromfile(str(path), np.uint8), cv2.IMREAD_COLOR)
    if im is None:
        raise IOError(f"Không đọc được ảnh {path}")
    return cv2.cvtColor(im, cv2.COLOR_BGR2RGB)


class PlateOCRDataset(Dataset):
    """split: 'train_sub' | 'val_sub' | 'test'. `lines` = 1/2 nếu đã gán tay, -1 nếu chưa biết."""

    def __init__(self, ds_dir, split, cfg, charset, train=False, splits_dir=SPLITS_DIR):
        self.ds_dir, self.split, self.train = Path(ds_dir), split, train
        self.inp, self.charset = cfg["input"], charset
        rows = read_split(ds_dir, splits_dir, split)
        self.paths = [p for p, _ in rows]
        self.labels = [lab for _, lab in rows]
        self.images = [_read_rgb(self.ds_dir / p) for p in self.paths]
        known = load_line_labels(splits_dir)
        self.lines = [known.get(p, -1) for p in self.paths]
        self.targets = [charset.encode(lab) for lab in self.labels]
        self.aug = PlateAugment(cfg["augment"]) if train else None

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, i):
        img = self.images[i]
        if self.aug is not None:
            img = self.aug(img)
        x = to_model_input(img, self.inp["height"], self.inp["width"])
        if self.inp["channels"] == 1:
            x = cv2.cvtColor(x, cv2.COLOR_RGB2GRAY)[..., None]
        x = normalize(x, self.inp["normalize_mean"], self.inp["normalize_std"])
        return torch.from_numpy(x), torch.tensor(self.targets[i], dtype=torch.long), i


def ctc_collate(batch):
    xs, ts, idx = zip(*batch)
    return (torch.stack(xs), torch.cat(ts), torch.tensor([len(t) for t in ts], dtype=torch.long),
            torch.tensor(idx, dtype=torch.long))


def worker_init_fn(worker_id):
    """Mỗi worker một bộ sinh số ngẫu nhiên riêng cho tăng cường (tái lập được theo seed của torch)."""
    info = torch.utils.data.get_worker_info()
    ds = info.dataset
    if getattr(ds, "aug", None) is not None:
        ds.aug.set_rng(np.random.default_rng(info.seed % (2 ** 32)))
