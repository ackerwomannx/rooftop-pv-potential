"""
Datasets in the Ultralytics YOLO segmentation layout.

    <root>/data.yaml
    <root>/images/<split>/<name>.<ext>
    <root>/labels/<split>/<name>.txt     one polygon per line: "0 x1 y1 x2 y2 ...", normalized to [0, 1]
    <root>/masks/<split>/<name>.png      optional binary masks (0/255), used by the U-Nets if present

YOLO reads the folders through data.yaml. The U-Nets need a binary mask per image: it is read
from masks/ when that folder exists, otherwise rasterized from the polygons. Images without a
label file, or with an empty one, are negative examples (all-background mask).
"""
import os

import albumentations as A
import cv2
import numpy as np
import torch
import yaml
from torch.utils.data import Dataset

IMAGE_EXTENSIONS = (".png", ".jpg", ".jpeg", ".tif", ".tiff")


def load_data_yaml(path: str) -> dict:
    """Read data.yaml and return absolute image folders per split ("train", "val", "test")."""
    with open(path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    root = cfg.get("path", ".")
    if not os.path.isabs(root):
        root = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(path)), root))
    splits = {}
    for split in ("train", "val", "test"):
        if cfg.get(split):
            splits[split] = os.path.normpath(os.path.join(root, cfg[split]))
    return {"root": root, "splits": splits, "names": cfg.get("names")}


def split_dirs(data_yaml: str, split: str) -> tuple[str, str, str]:
    """(images, labels, masks) folders of one split. labels/masks mirror images/ (Ultralytics rule)."""
    image_dir = load_data_yaml(data_yaml)["splits"][split]
    parts = image_dir.split(os.sep)
    i = len(parts) - 1 - parts[::-1].index("images")

    def sibling(name):
        return os.sep.join(parts[:i] + [name] + parts[i + 1:])

    return image_dir, sibling("labels"), sibling("masks")


def list_images(image_dir: str) -> list[str]:
    return sorted(f for f in os.listdir(image_dir) if f.lower().endswith(IMAGE_EXTENSIONS))


def read_polygons(label_path: str, width: int, height: int) -> list[np.ndarray]:
    """Polygons of a label file in pixel coordinates (float, shape (n, 2))."""
    if not os.path.exists(label_path):
        return []
    polygons = []
    with open(label_path, encoding="utf-8") as f:
        for line in f:
            values = line.split()
            if len(values) < 7:
                continue
            coords = np.array(values[1:], dtype=np.float64).reshape(-1, 2) * [width, height]
            polygons.append(coords)
    return polygons


def polygon_mask(polygon: np.ndarray, height: int, width: int) -> np.ndarray:
    mask = np.zeros((height, width), dtype=np.uint8)
    cv2.fillPoly(mask, [polygon.astype(np.int32)], 1)
    return mask


def transforms(train: bool, imgsz: int) -> A.Compose:
    """Resize + ImageNet normalization; flips and 90-degree rotations for training."""
    ops = [A.Resize(imgsz, imgsz)]
    if train:
        ops += [A.HorizontalFlip(p=0.5), A.VerticalFlip(p=0.5), A.RandomRotate90(p=0.5)]
    return A.Compose(ops + [A.Normalize()])


def read_rgb(path: str) -> np.ndarray:
    image = cv2.imread(path, cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(path)
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


class BinaryMaskDataset(Dataset):
    """Image + rooftop/background mask, for the U-Nets."""

    def __init__(self, data_yaml: str, split: str, imgsz: int, train: bool | None = None):
        self.image_dir, self.label_dir, self.mask_dir = split_dirs(data_yaml, split)
        self.files = list_images(self.image_dir)
        self.use_masks = os.path.isdir(self.mask_dir)
        self.transform = transforms(split == "train" if train is None else train, imgsz)

    def __len__(self) -> int:
        return len(self.files)

    def mask(self, name: str, height: int, width: int) -> np.ndarray:
        stem = os.path.splitext(name)[0]
        if self.use_masks:
            mask = cv2.imread(os.path.join(self.mask_dir, stem + ".png"), cv2.IMREAD_GRAYSCALE)
            return (mask > 127).astype(np.float32)
        mask = np.zeros((height, width), dtype=np.float32)
        for polygon in read_polygons(os.path.join(self.label_dir, stem + ".txt"), width, height):
            cv2.fillPoly(mask, [polygon.astype(np.int32)], 1.0)
        return mask

    def __getitem__(self, idx: int):
        name = self.files[idx]
        image = read_rgb(os.path.join(self.image_dir, name))
        mask = self.mask(name, *image.shape[:2])
        out = self.transform(image=image, mask=mask)
        return (torch.from_numpy(out["image"].transpose(2, 0, 1)).float(),
                torch.from_numpy(out["mask"]).float().unsqueeze(0))
