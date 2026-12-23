"""
Model loading and inference for the three architectures, all returning rooftop instances as
binary masks at the original image size:

- "yolo": YOLO26n-seg (Ultralytics), native instance masks;
- "unet-mobilenet_v2", "unet-resnet50": U-Nets (segmentation_models_pytorch) with a single
  rooftop/background output; instances are the connected components of the thresholded mask.
"""
import os

import cv2
import numpy as np
import torch
from scipy import ndimage

from .data import transforms

ARCHITECTURES = ("yolo", "unet-mobilenet_v2", "unet-resnet50")
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

UNET_THRESHOLD = 0.5      # probability threshold of the binary mask
MIN_COMPONENT_PX = 16     # connected components smaller than this are thresholding noise
YOLO_CONF = 0.25          # Ultralytics default inference confidence


def encoder_of(arch: str) -> str:
    return arch.removeprefix("unet-")


def build_unet(encoder: str, pretrained: bool = True) -> torch.nn.Module:
    import segmentation_models_pytorch as smp
    return smp.Unet(encoder_name=encoder, encoder_weights="imagenet" if pretrained else None,
                    in_channels=3, classes=1)


class Segmenter:
    """Loads one trained model and returns rooftop instances for an image."""

    def __init__(self, arch: str, weights: str, imgsz: int):
        if arch not in ARCHITECTURES:
            raise ValueError(f"unknown architecture {arch!r}; choose from {ARCHITECTURES}")
        if not os.path.exists(weights):
            raise FileNotFoundError(weights)
        self.arch, self.imgsz = arch, imgsz
        if arch == "yolo":
            from ultralytics import YOLO
            self.model = YOLO(weights)
        else:
            self.model = build_unet(encoder_of(arch), pretrained=False).to(DEVICE)
            self.model.load_state_dict(torch.load(weights, map_location=DEVICE))
            self.model.eval()
            self.transform = transforms(False, imgsz)

    def instances(self, path: str, image_rgb: np.ndarray, conf: float = YOLO_CONF) -> tuple[list[np.ndarray], list[float]]:
        """(masks, scores). YOLO score = confidence; U-Net score = mean probability of the component."""
        h, w = image_rgb.shape[:2]
        if self.arch == "yolo":
            r = self.model.predict(path, imgsz=self.imgsz, conf=conf, device=0 if DEVICE == "cuda" else "cpu",
                                   verbose=False)[0]
            if r.masks is None:
                return [], []
            masks = []
            for polygon in r.masks.xy:
                m = np.zeros((h, w), dtype=np.uint8)
                cv2.fillPoly(m, [polygon.astype(np.int32)], 1)
                masks.append(m)
            return masks, [float(c) for c in r.boxes.conf]
        prob = self.probability(image_rgb)
        comps = components(prob)
        return [m for m, _ in comps], [s for _, s in comps]

    @torch.no_grad()
    def probability(self, image_rgb: np.ndarray) -> np.ndarray:
        """U-Net rooftop probability, resized back to the original image size."""
        h, w = image_rgb.shape[:2]
        x = self.transform(image=image_rgb)["image"]
        tensor = torch.from_numpy(x.transpose(2, 0, 1)).float().unsqueeze(0).to(DEVICE)
        prob = torch.sigmoid(self.model(tensor))[0, 0].cpu().numpy()
        return cv2.resize(prob, (w, h), interpolation=cv2.INTER_LINEAR)

    def semantic(self, path: str, image_rgb: np.ndarray) -> np.ndarray:
        """Rooftop/background mask: U-Net threshold, or union of YOLO masks with conf >= 0.25."""
        if self.arch == "yolo":
            h, w = image_rgb.shape[:2]
            out = np.zeros((h, w), dtype=np.uint8)
            for m in self.instances(path, image_rgb, conf=YOLO_CONF)[0]:
                out |= m
            return out
        return (self.probability(image_rgb) >= UNET_THRESHOLD).astype(np.uint8)


def components(prob: np.ndarray, threshold: float = UNET_THRESHOLD,
               min_px: int = MIN_COMPONENT_PX) -> list[tuple[np.ndarray, float]]:
    """Connected components of the thresholded probability map, scored by mean probability."""
    labeled, n = ndimage.label(prob >= threshold)
    out = []
    for i in range(1, n + 1):
        comp = labeled == i
        if comp.sum() >= min_px:
            out.append((comp.astype(np.uint8), float(prob[comp].mean())))
    return out


def merge_duplicates(masks: list[np.ndarray], scores: list[float], overlap: float = 0.5) -> list[np.ndarray]:
    """
    YOLO26 is end-to-end (no NMS) and sometimes returns two overlapping instances for one roof,
    e.g. the whole roof and part of it. For area and energy, instances are visited in decreasing
    score and merged (mask union) into the first group they overlap by more than `overlap` of
    the smaller one; each group is one roof. Not used for mAP, where a duplicate is a false
    positive by design.
    """
    groups = []
    for k in np.argsort(scores)[::-1]:
        m = masks[k].astype(bool)
        area = m.sum()
        if not area:
            continue
        for g in groups:
            if (m & g).sum() > overlap * min(area, g.sum()):
                g |= m
                break
        else:
            groups.append(m.copy())
    return [g.astype(np.uint8) for g in groups]
