"""
Prepare the source dataset of the base models: aerial images of Christchurch, New Zealand, with
binary rooftop masks (Kaggle, "Aerial/Satellite Images of Rooftops with Labels",
slyveinweeb/aerialsatellite-images-of-rooftops-with-labels, Apache 2.0). 400 x 400 px tiles at
0.075 m per pixel (30 x 30 m), from three source mosaics: tile_, tile1_ and tile2_.

Writes the YOLO layout (images, polygon labels, and the masks for the U-Nets) with the
spatial split of the thesis: mosaics tile_ and tile1_, and the first 130 tiles of tile2_ in
row-major order, for training; the other 495 tiles of tile2_ for validation. Neighbouring
tiles of one area never fall on both sides.

    python scripts/prepare_source_dataset.py --images <kaggle>/images/images --masks <kaggle>/label/label \
        --out data/christchurch-rooftops
"""
import argparse
import os
import re
import shutil

os.environ.setdefault("OPENCV_LOG_LEVEL", "SILENT")   # GeoTIFF tags are not errors

import cv2  # noqa: E402
import numpy as np  # noqa: E402

TRAIN_TILES_OF_TILE2 = 130


def polygons(mask: np.ndarray) -> list[str]:
    h, w = mask.shape
    contours, _ = cv2.findContours((mask == 255).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    lines = []
    for c in contours:
        if len(c) >= 3:
            p = c.reshape(-1, 2) / [w, h]
            lines.append("0 " + " ".join(f"{v:.6f}" for v in p.flatten()))
    return lines


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--images", required=True, help="folder with tile*_R_C.tif")
    ap.add_argument("--masks", required=True, help="folder with tile*_R_C_label.tif")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    names = sorted(f for f in os.listdir(a.images) if f.endswith(".tif"))
    pattern = re.compile(r"^(tile\d*)_(\d+)_(\d+)\.tif$")
    tile2 = sorted((int(m.group(2)), int(m.group(3)), f) for f in names
                   if (m := pattern.match(f)) and m.group(1) == "tile2")
    val = {f for _, _, f in tile2[TRAIN_TILES_OF_TILE2:]}

    counts = {"train": [0, 0], "val": [0, 0]}
    for name in names:
        if not pattern.match(name):
            continue
        split = "val" if name in val else "train"
        stem = name[:-4]
        mask = cv2.imread(os.path.join(a.masks, f"{stem}_label.tif"), cv2.IMREAD_GRAYSCALE)
        if mask is None:
            print(f"no mask for {name}, skipped")
            continue
        for sub in ("images", "labels", "masks"):
            os.makedirs(os.path.join(a.out, sub, split), exist_ok=True)
        shutil.copyfile(os.path.join(a.images, name), os.path.join(a.out, "images", split, name))
        cv2.imwrite(os.path.join(a.out, "masks", split, stem + ".png"), np.where(mask > 127, 255, 0).astype(np.uint8))
        lines = polygons(mask)
        with open(os.path.join(a.out, "labels", split, stem + ".txt"), "w", encoding="utf-8", newline="\n") as f:
            f.write("\n".join(lines))
        counts[split][0] += 1
        counts[split][1] += len(lines)

    with open(os.path.join(a.out, "data.yaml"), "w", encoding="utf-8", newline="\n") as f:
        f.write("# Christchurch rooftops (Kaggle, slyveinweeb), spatial split of the thesis\n"
                "train: images/train\nval: images/val\n\nnc: 1\nnames: ['rooftop']\n")
    for split, (n, k) in counts.items():
        print(f"{split}: {n} images, {k} polygons")
    print(f"-> {os.path.join(a.out, 'data.yaml')}")


if __name__ == "__main__":
    main()
