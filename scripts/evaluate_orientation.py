"""
Check the roof-orientation routine (rooftops/orientation.py) against independent annotations
(orientation_annotations.json in the dataset): ridge lines and points inside flat roofs.

It runs twice, on the masks predicted by the model and on the annotated polygons. The
difference isolates the effect of mask quality, since the routine is the same.

- Ridge axis: for each roof classified as gable that contains an annotated ridge (midpoint
  inside the mask, the longest if several), the axial error in degrees. The rule used (axis of
  larger brightness contrast) is compared with the simpler "ridge along the longer side".
- Flat-roof detector: roofs containing a flat-roof point are "flat", roofs with an annotated
  ridge are "pitched", the rest are left out. Reports the balanced accuracy at the current
  threshold and the threshold that maximizes it on this split.

To calibrate the flat threshold for new imagery, read `best_threshold` on one split (e.g. test),
then check it on another (e.g. val) with --flat-threshold, without adjusting it again.

    python scripts/evaluate_orientation.py --weights runs/finetune/yolo/seed0/weights/best.pt \
        --data data/porto-alegre-rooftops-maxar/data.yaml \
        --annotations data/porto-alegre-rooftops-maxar/orientation_annotations.json --split val
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from rooftops.data import read_rgb, split_dirs  # noqa: E402
from rooftops.evaluation import coco_ground_truth, ground_truth_masks  # noqa: E402
from rooftops.models import Segmenter  # noqa: E402
from rooftops.orientation import (FLAT_THRESHOLD, axial_error_deg, estimate_roof, major_axis_deg,  # noqa: E402
                                  segment_axis_deg)
from rooftops.training import save_json  # noqa: E402


def inside(mask: np.ndarray, x: float, y: float) -> bool:
    h, w = mask.shape
    xi, yi = int(round(x)), int(round(y))
    return 0 <= xi < w and 0 <= yi < h and bool(mask[yi, xi])


def ridge_of(mask: np.ndarray, ridges: list) -> list | None:
    ok = [r for r in ridges if inside(mask, (r[0] + r[2]) / 2, (r[1] + r[3]) / 2)]
    return max(ok, key=lambda r: np.hypot(r[2] - r[0], r[3] - r[1])) if ok else None


def error_stats(errors: list) -> dict:
    e = np.array(errors)
    if not e.size:
        return {"n": 0}
    return {"n": int(e.size), "mae_deg": round(float(e.mean()), 1), "median_deg": round(float(np.median(e)), 1),
            "share_within_15deg": round(float((e <= 15).mean()), 3),
            "share_swapped_axis": round(float((e > 45).mean()), 3)}


def best_threshold(flat: list, pitched: list) -> dict | None:
    values = sorted(set(flat + pitched))
    best = None
    for a, b in zip(values, values[1:]):
        t = round((a + b) / 2, 2)
        ba = (sum(c < t for c in flat) / len(flat) + sum(c >= t for c in pitched) / len(pitched)) / 2
        if best is None or ba > best["balanced_accuracy"]:
            best = {"threshold": t, "balanced_accuracy": round(ba, 3)}
    return best


def summarize(records: list) -> dict:
    gable = [r for r in records if r["roof_type"] == "gable" and r["error_deg"] is not None]
    flat = [r for r in records if r["label"] == "flat"]
    pitched = [r for r in records if r["label"] == "pitched"]
    out = {"roofs": len(records),
           "roof_types": {t: sum(r["roof_type"] == t for r in records) for t in ("flat", "gable", "compound")},
           "ridge_axis": {"contrast_rule": error_stats([r["error_deg"] for r in gable]),
                          "longer_side_rule": error_stats([r["error_longer_side_deg"] for r in gable])}}
    if flat and pitched:
        tp = sum(r["roof_type"] == "flat" for r in flat)
        fp = sum(r["roof_type"] == "flat" for r in pitched)
        out["flat_detector"] = {
            "flat_roofs": len(flat), "pitched_roofs": len(pitched),
            "flat_recall": round(tp / len(flat), 3),
            "flat_precision": round(tp / (tp + fp), 3) if tp + fp else None,
            "pitched_correct": round(1 - fp / len(pitched), 3),
            "balanced_accuracy": round((tp / len(flat) + 1 - fp / len(pitched)) / 2, 3),
            "best_threshold": best_threshold([r["contrast"] for r in flat], [r["contrast"] for r in pitched])}
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--weights", required=True, help="YOLO weights (.pt)")
    ap.add_argument("--data", required=True)
    ap.add_argument("--annotations", required=True, help="orientation_annotations.json")
    ap.add_argument("--split", default="val", choices=["val", "test"])
    ap.add_argument("--imgsz", type=int, default=384)
    ap.add_argument("--flat-threshold", type=float, default=FLAT_THRESHOLD)
    ap.add_argument("--out", help="JSON file for the results")
    a = ap.parse_args()

    tiles = json.load(open(a.annotations, encoding="utf-8"))["tiles"]
    image_dir, label_dir, _ = split_dirs(a.data, a.split)
    coco_gt, files = coco_ground_truth(image_dir, label_dir)
    gt = ground_truth_masks(coco_gt)
    model = Segmenter("yolo", a.weights, a.imgsz)

    records = {"model": [], "annotation": []}
    for img_id, name in enumerate(files, start=1):
        path = os.path.join(image_dir, name)
        image = read_rgb(path)
        ann = tiles.get(os.path.splitext(name)[0], {"ridges": [], "flat_roof_points": []})
        for source, masks in (("model", model.instances(path, image)[0]), ("annotation", gt[img_id])):
            for m in masks:
                roof = estimate_roof(m, image, a.flat_threshold)
                ridge = ridge_of(m, ann["ridges"])
                err = err_long = None
                if ridge is not None and roof.ridge_axis_deg is not None:
                    ref = segment_axis_deg(*ridge)
                    err = round(axial_error_deg(roof.ridge_axis_deg, ref), 1)
                    err_long = round(axial_error_deg(major_axis_deg(m), ref), 1)
                is_flat = any(inside(m, x, y) for x, y in ann["flat_roof_points"])
                records[source].append({"tile": name, "roof_type": roof.roof_type, "contrast": roof.contrast,
                                        "error_deg": err, "error_longer_side_deg": err_long,
                                        "label": "flat" if is_flat else ("pitched" if ridge is not None else None)})

    result = {"split": a.split, "flat_threshold": a.flat_threshold, **{s: summarize(r) for s, r in records.items()}}
    for source in records:
        r = result[source]
        print(f"\n{source}: {r['roofs']} roofs {r['roof_types']}")
        print(f"  ridge axis, contrast rule:    {r['ridge_axis']['contrast_rule']}")
        print(f"  ridge axis, longer-side rule: {r['ridge_axis']['longer_side_rule']}")
        print(f"  flat detector: {r.get('flat_detector')}")
    if a.out:
        save_json(result, a.out)
        print(f"-> {a.out}")


if __name__ == "__main__":
    main()
