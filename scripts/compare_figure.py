"""
Side-by-side figure: annotation and the instances predicted by each model, on the tiles of a
split with the most annotated roofs (a fixed rule, not hand-picked). Each instance gets its own
colour, which shows whether adjoining roofs are separated.

    python scripts/compare_figure.py --data data/porto-alegre-rooftops-maxar/data.yaml --split test \
        --model yolo runs/finetune/yolo/seed0/weights/best.pt \
        --model unet-mobilenet_v2 runs/finetune/unet-mobilenet_v2/seed0/weights/best.pt \
        --out figures/comparison_test.png
"""
import argparse
import os
import sys

import matplotlib.pyplot as plt

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from rooftops.data import read_rgb, split_dirs  # noqa: E402
from rooftops.evaluation import coco_ground_truth, ground_truth_masks  # noqa: E402
from rooftops.models import ARCHITECTURES, YOLO_CONF, Segmenter  # noqa: E402
from rooftops.viz import draw_instances, upscale  # noqa: E402

LABELS = {"yolo": "YOLO26n-seg", "unet-mobilenet_v2": "U-Net MobileNetV2", "unet-resnet50": "U-Net ResNet50"}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True)
    ap.add_argument("--split", default="test", choices=["train", "val", "test"])
    ap.add_argument("--model", nargs=2, action="append", metavar=("ARCH", "WEIGHTS"), required=True)
    ap.add_argument("--tiles", type=int, default=4)
    ap.add_argument("--imgsz", type=int, default=384)
    ap.add_argument("--out", default="figures/comparison.png")
    a = ap.parse_args()

    for arch, _ in a.model:
        if arch not in ARCHITECTURES:
            ap.error(f"unknown architecture {arch}")
    image_dir, label_dir, _ = split_dirs(a.data, a.split)
    coco_gt, files = coco_ground_truth(image_dir, label_dir)
    gt = ground_truth_masks(coco_gt)
    chosen = sorted(gt, key=lambda i: (-len(gt[i]), i))[:a.tiles]
    models = [(LABELS[arch], Segmenter(arch, w, a.imgsz)) for arch, w in a.model]

    cols = ["Annotation"] + [name for name, _ in models]
    fig, axes = plt.subplots(len(chosen), len(cols), figsize=(3 * len(cols), 3 * len(chosen) + 0.3), squeeze=False)
    for row, img_id in enumerate(chosen):
        path = os.path.join(image_dir, files[img_id - 1])
        image = read_rgb(path)
        panels = [gt[img_id]] + [seg.instances(path, image, conf=YOLO_CONF)[0] for _, seg in models]
        for col, masks in enumerate(panels):
            big, big_masks, _ = upscale(image, masks)
            ax = axes[row, col]
            ax.imshow(draw_instances(big, big_masks))
            ax.set_xticks([]), ax.set_yticks([])
            ax.set_xlabel(f"{len(masks)} instances", fontsize=9)
            if row == 0:
                ax.set_title(cols[col], fontsize=11)
            if col == 0:
                ax.set_ylabel(os.path.splitext(files[img_id - 1])[0], fontsize=10)
    fig.tight_layout()
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    fig.savefig(a.out, dpi=150)
    print(f"-> {a.out}")


if __name__ == "__main__":
    main()
