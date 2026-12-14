"""Tiện ích dùng chung: tìm thư mục, đọc config, seed, khoá split (SHA-256), đọc nhãn."""
import copy
import csv
import hashlib
import json
import os
import random
from pathlib import Path

import numpy as np
import yaml

DATASET_NAME = "lp_ocr_dataset_vi_clean"


def find_repo_root(start=None):
    """Thư mục gốc dự án = thư mục cha gần nhất chứa utils/lp_utils.py (None nếu không chạy trong repo)."""
    p = Path(start or Path.cwd()).resolve()
    for q in [p, *p.parents]:
        if (q / "utils" / "lp_utils.py").exists():
            return q
    return None


def _is_dataset_dir(p):
    return (p / "labels" / "train.txt").exists() and (p / "labels" / "val.txt").exists() and (p / "imgs").exists()


def resolve_dataset_dir(override=None, name=DATASET_NAME):
    """Tìm lp_ocr_dataset_vi_clean: override → repo local → /kaggle/input/** → Google Drive."""
    cands = []
    if override:
        cands.append(Path(override))
    for root in {find_repo_root(), find_repo_root(Path(__file__).parent)} - {None}:   # từ thư mục chạy & từ vị trí mã nguồn
        cands.append(root / name)
    kin = Path("/kaggle/input")
    if kin.exists():
        cands += sorted(p.parent.parent for p in kin.glob("**/labels/train.txt"))
    cands.append(Path("/content/drive/MyDrive") / name)
    for c in cands:
        if c.exists() and _is_dataset_dir(c):
            return c.resolve()
    raise FileNotFoundError(f"Không tìm thấy {name}/ (cần labels/train.txt, labels/val.txt, imgs/). Đã thử: {cands}")


SPLITS = ("train_sub", "val_sub", "test")
# Cách chia do nhóm chốt, nằm sẵn trong dataset: labels/train_sub.txt, val_sub.txt, test.txt
# (StratifiedGroupKFold theo biển số, phân tầng theo type - xem lp_ocr_dataset_vi_clean/README.md).
# Nhãn bổ sung không có trong dataset: số dòng (1/2) gán tay, dùng tính 2-Line EM & phân tích lỗi theo số dòng.
# annotations/test_lines.csv (1.302 ảnh test) · annotations/val_sub_lines.csv (746 ảnh val_sub)
LINES_DIR = Path(__file__).resolve().parents[1] / "annotations"


def _split_files(ds_dir):
    return [Path(ds_dir) / "labels" / f"{s}.txt" for s in SPLITS]


def split_sha256(ds_dir):
    """Mã băm của 3 file split của nhóm (train_sub/val_sub/test) - mọi mô hình phải dùng đúng split này.
    Chuẩn hoá xuống dòng (CRLF → LF) để không lệch khi git trên Windows tự đổi line ending."""
    h = hashlib.sha256()
    for f in _split_files(ds_dir):
        h.update(f.read_bytes().replace(b"\r\n", b"\n"))
        h.update(b"\n--split--\n")
    return h.hexdigest()


def _read_tsv(path):
    rows = []
    with open(path, encoding="utf-8-sig") as f:
        for line in f:
            line = line.rstrip("\r\n")
            if line:
                p, lab = line.split("\t")
                rows.append((p, lab))
    return rows


def read_labels(ds_dir, split):
    """Nhãn gốc của dataset: split = 'train' | 'val'."""
    return _read_tsv(Path(ds_dir) / "labels" / f"{split}.txt")


def read_split(ds_dir, name):
    """name = 'train_sub' | 'val_sub' | 'test' (đóng băng, = val gốc) - đọc từ <dataset>/labels/<name>.txt."""
    if name not in SPLITS:
        raise ValueError(f"split '{name}' không hợp lệ, chọn trong {SPLITS}")
    return _read_tsv(Path(ds_dir) / "labels" / f"{name}.txt")


def verify_split(ds_dir):
    """Kiểm tra split của nhóm: train_sub ∪ val_sub = train (không trùng, không thiếu), test = val,
    không biển số nào nằm ở 2 tập, mọi ảnh tồn tại. Trả về dict các kiểm tra (True = đạt); raise nếu có lỗi."""
    sp = {s: read_split(ds_dir, s) for s in SPLITS}
    train, val = read_labels(ds_dir, "train"), read_labels(ds_dir, "val")
    plates = {s: {lab for _, lab in r} for s, r in sp.items()}
    paths = [p for r in sp.values() for p, _ in r]
    checks = {
        "train_sub ∪ val_sub = train": sorted(sp["train_sub"] + sp["val_sub"]) == sorted(train),
        "test = val gốc": sorted(sp["test"]) == sorted(val),
        "không ảnh trùng giữa các tập": len(paths) == len(set(paths)),
        "0 biển số chung train_sub/val_sub": not (plates["train_sub"] & plates["val_sub"]),
        "0 biển số chung train_sub/test": not (plates["train_sub"] & plates["test"]),
        "0 biển số chung val_sub/test": not (plates["val_sub"] & plates["test"]),
        "mọi ảnh tồn tại": all((Path(ds_dir) / p).exists() for p in paths),
    }
    bad = [k for k, v in checks.items() if not v]
    if bad:
        raise RuntimeError(f"Split của nhóm không hợp lệ: {bad}")
    return checks


def load_line_labels(lines_dir=LINES_DIR):
    """Số dòng gán tay từ mọi file annotations/*_lines.csv: {đường_dẫn: 1 | 2}. Ảnh không có nhãn → không có khoá."""
    out = {}
    for f in sorted(Path(lines_dir).glob("*_lines.csv")):
        with open(f, encoding="utf-8") as fh:
            out.update({r["path"]: int(r["lines"]) for r in csv.DictReader(fh)})
    return out


def _deep_merge(a, b):
    out = copy.deepcopy(a)
    for k, v in (b or {}).items():
        out[k] = _deep_merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else copy.deepcopy(v)
    return out


def load_config(model_cfg_path, base_cfg_path=None):
    """base.yaml (control setup chung) + YAML của mô hình (experiment, model, hpo_space). Mô hình KHÔNG được ghi đè
    data/input/augment/training/evaluation/hpo - kiểm tra để giữ phép so sánh công bằng."""
    model_cfg_path = Path(model_cfg_path)
    base_cfg_path = Path(base_cfg_path or model_cfg_path.parent / "base.yaml")
    base = yaml.safe_load(base_cfg_path.read_text(encoding="utf-8"))
    mcfg = yaml.safe_load(model_cfg_path.read_text(encoding="utf-8"))
    shared = {"data", "input", "augment", "training", "evaluation", "hpo"}
    overridden = shared & set(mcfg)
    if overridden and not mcfg.get("allow_override_shared", False):
        raise ValueError(f"{model_cfg_path.name} ghi đè mục dùng chung {sorted(overridden)} - phá vỡ so sánh công bằng. "
                         "Nếu chỉ là thí nghiệm phụ, đặt allow_override_shared: true và ghi rõ trong báo cáo.")
    return _deep_merge(base, mcfg)


def seed_everything(seed, deterministic=False):
    import torch
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    torch.backends.cudnn.deterministic = deterministic
    torch.backends.cudnn.benchmark = not deterministic


def save_json(obj, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(obj, ensure_ascii=False, indent=2, default=float), encoding="utf-8")


def config_fingerprint(cfg, n=8):
    """Mã băm ngắn của mọi thiết lập ảnh hưởng tới kết quả (dữ liệu, tiền xử lý, tăng cường, huấn luyện, HPO, mô hình).
    Dùng đặt tên thư mục kết quả: đổi config → thư mục mới, không bao giờ trộn/tiếp tục nhầm kết quả của config cũ."""
    keep = {k: copy.deepcopy(cfg[k]) for k in ("data", "input", "augment", "training", "hpo", "model", "hpo_space") if k in cfg}
    keep.get("training", {}).pop("workers", None)
    return hashlib.sha256(json.dumps(keep, sort_keys=True, ensure_ascii=False, default=str).encode("utf-8")).hexdigest()[:n]
