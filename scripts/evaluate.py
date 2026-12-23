"""
Score trained models on one split with the common protocol: per-instance COCO mask mAP50 and
mAP50-95, and per-pixel precision, recall, IoU and Dice (rooftops/evaluation.py).

    python scripts/evaluate.py --arch yolo --weights runs/finetune/yolo/seed0/weights/best.pt \
        --data data/porto-alegre-rooftops-maxar/data.yaml --split test --imgsz 384

--weights also takes a folder of seed runs (as written by train.py): every
<folder>/seed<N>/weights/best.pt is scored and the mean and standard deviation are reported.
Use it to measure what fine-tuning gains: score the base weights and the fine-tuned weights on
the same test split.
"""
import argparse
import glob
import os
import re
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from rooftops.data import split_dirs  # noqa: E402
from rooftops.evaluation import evaluate  # noqa: E402
from rooftops.models import ARCHITECTURES, Segmenter  # noqa: E402
from rooftops.training import aggregate, save_json  # noqa: E402


def weight_files(path: str) -> dict:
    if path.endswith(".pt"):
        return {"0": path}
    found = sorted(glob.glob(os.path.join(path, "seed*", "weights", "best.pt")))
    if not found:
        raise FileNotFoundError(f"no seed*/weights/best.pt under {path}")
    return {re.search(r"seed(\d+)", f).group(1): f for f in found}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--arch", required=True, choices=ARCHITECTURES)
    ap.add_argument("--weights", required=True, help="a .pt file or a folder of seed runs")
    ap.add_argument("--data", required=True)
    ap.add_argument("--split", default="test", choices=["train", "val", "test"])
    ap.add_argument("--imgsz", type=int, default=384)
    ap.add_argument("--out", help="JSON file for the results")
    a = ap.parse_args()

    image_dir, label_dir, _ = split_dirs(a.data, a.split)
    runs = {}
    for seed, path in weight_files(a.weights).items():
        print(f"\n{a.arch} {path}")
        runs[seed] = evaluate(Segmenter(a.arch, path, a.imgsz), image_dir, label_dir)

    keys = ("mAP50", "mAP50_95", "iou_px", "precision_px", "recall_px", "dice_px")
    print(f"\n{a.split}: {runs[next(iter(runs))]['images']} images, {runs[next(iter(runs))]['instances']} rooftops")
    for seed, m in runs.items():
        print(f"  seed {seed}: " + "  ".join(f"{k} {m[k]:.3f}" for k in keys))
    result = {"arch": a.arch, "split": a.split, "imgsz": a.imgsz, "seeds": runs}
    if len(runs) > 1:
        result["summary"] = aggregate(list(runs.values()))
        print("  mean +/- SD: " + "  ".join(f"{k} {result['summary'][k]['mean']:.3f}+/-{result['summary'][k]['std']:.3f}"
                                            for k in keys))
    if a.out:
        save_json(result, a.out)
        print(f"-> {a.out}")


if __name__ == "__main__":
    main()
