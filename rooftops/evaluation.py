"""
Common evaluation protocol for the three architectures:

- per instance: COCO mask mAP50 and mAP50-95 (faster-coco-eval). YOLO predictions are kept down
  to conf 0.001, as in the Ultralytics mAP; U-Net instances are connected components;
- per pixel (rooftop vs background): precision, recall, IoU and Dice over the whole split. For
  YOLO, the union of the masks with conf >= 0.25.

The same protocol scores every architecture, so the numbers are comparable. The YOLO mAP from
`model.val()` uses Ultralytics' own evaluator and differs slightly (about 0.01).
"""
import os

import numpy as np
from faster_coco_eval import COCO, COCOeval_faster
from faster_coco_eval import mask as mask_utils

from .data import list_images, polygon_mask, read_polygons, read_rgb


def coco_ground_truth(image_dir: str, label_dir: str) -> tuple[dict, list[str]]:
    """COCO-format ground truth (polygon segmentations) of one split."""
    files = list_images(image_dir)
    images, annotations = [], []
    for img_id, name in enumerate(files, start=1):
        h, w = read_rgb(os.path.join(image_dir, name)).shape[:2]
        images.append({"id": img_id, "file_name": name, "height": h, "width": w})
        for poly in read_polygons(os.path.join(label_dir, os.path.splitext(name)[0] + ".txt"), w, h):
            x0, y0 = poly.min(axis=0)
            x1, y1 = poly.max(axis=0)
            annotations.append({
                "id": len(annotations) + 1, "image_id": img_id, "category_id": 1,
                "segmentation": [poly.flatten().tolist()],
                "area": float(polygon_mask(poly, h, w).sum()),
                "bbox": [float(x0), float(y0), float(x1 - x0), float(y1 - y0)], "iscrowd": 0,
            })
    return {"images": images, "annotations": annotations, "categories": [{"id": 1, "name": "rooftop"}]}, files


def ground_truth_masks(coco_gt: dict) -> dict[int, list[np.ndarray]]:
    """Instance masks of each image, by image id."""
    out = {im["id"]: [] for im in coco_gt["images"]}
    sizes = {im["id"]: (im["height"], im["width"]) for im in coco_gt["images"]}
    for ann in coco_gt["annotations"]:
        poly = np.array(ann["segmentation"][0]).reshape(-1, 2)
        out[ann["image_id"]].append(polygon_mask(poly, *sizes[ann["image_id"]]))
    return out


def rle(mask: np.ndarray) -> dict:
    r = mask_utils.encode(np.asfortranarray(mask.astype(np.uint8)))
    if isinstance(r["counts"], bytes):
        r["counts"] = r["counts"].decode("utf-8")
    return r


def coco_map(coco_gt: dict, predictions: list[dict]) -> dict:
    if not predictions:
        return {"mAP50": 0.0, "mAP50_95": 0.0}
    gt = COCO(coco_gt)
    ev = COCOeval_faster(gt, gt.loadRes(predictions), iouType="segm")
    ev.evaluate()
    ev.accumulate()
    ev.summarize()
    return {"mAP50": float(ev.stats[1]), "mAP50_95": float(ev.stats[0])}


def pixel_metrics(gt: dict[int, np.ndarray], pred: dict[int, np.ndarray]) -> dict:
    tp = fp = fn = 0
    for img_id, g in gt.items():
        p = pred[img_id]
        tp += int((p & g).sum())
        fp += int((p & (1 - g)).sum())
        fn += int(((1 - p) & g).sum())
    return {
        "precision_px": tp / (tp + fp) if tp + fp else 0.0,
        "recall_px": tp / (tp + fn) if tp + fn else 0.0,
        "iou_px": tp / (tp + fp + fn) if tp + fp + fn else 0.0,
        "dice_px": 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else 0.0,
    }


def evaluate(segmenter, image_dir: str, label_dir: str) -> dict:
    """mAP per instance and pixel metrics of one model on one split."""
    coco_gt, files = coco_ground_truth(image_dir, label_dir)
    gt_px = {}
    for img_id, masks in ground_truth_masks(coco_gt).items():
        im = coco_gt["images"][img_id - 1]
        union = np.zeros((im["height"], im["width"]), dtype=np.uint8)
        for m in masks:
            union |= m
        gt_px[img_id] = union

    predictions, pred_px = [], {}
    for img_id, name in enumerate(files, start=1):
        path = os.path.join(image_dir, name)
        image = read_rgb(path)
        masks, scores = segmenter.instances(path, image, conf=0.001)
        for m, s in zip(masks, scores):
            predictions.append({"image_id": img_id, "category_id": 1, "segmentation": rle(m), "score": s})
        if segmenter.arch == "yolo":
            union = np.zeros(image.shape[:2], dtype=np.uint8)
            for m, s in zip(masks, scores):
                if s >= 0.25:
                    union |= m
            pred_px[img_id] = union
        else:
            pred_px[img_id] = segmenter.semantic(path, image)

    return {"images": len(files), "instances": len(coco_gt["annotations"]),
            **coco_map(coco_gt, predictions), **pixel_metrics(gt_px, pred_px)}
