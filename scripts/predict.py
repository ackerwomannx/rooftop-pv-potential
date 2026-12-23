"""
Rooftops, orientation and photovoltaic potential of a local image. No API keys, no geocoding.

Put a north-up aerial or satellite image in input/ and give its ground sampling distance
(metres per pixel):

    python scripts/predict.py --image input/my_tile.png --gsd 0.305 \
        --weights runs/finetune/yolo/seed0/weights/best.pt --site configs/porto_alegre.yaml

--image also takes a folder: every image in it is processed with the same GSD, and the totals
are summed. Output goes to output/<image name>/: an annotated PNG (roof outlines, ridge axis in
red, F = flat) and a JSON with every roof and the totals.

To single out one building, give a pixel inside or near it with --point X Y (e.g. the centre of
a crop around an address). The roof containing it, or the nearest one within --max-distance
metres, is highlighted and reported separately.

Input size: the model should see roofs at the scale it was trained at. With --imgsz auto
(default), the image is resized so that 50 m of ground spans 384 pixels, the scale of the
fine-tuning in the thesis. If you fine-tuned at another scale, set --imgsz yourself.

Results assume the image is north-up; roofs that touch the image border are flagged, since part
of their area may be outside.
"""
import argparse
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from rooftops.data import IMAGE_EXTENSIONS, read_rgb  # noqa: E402
from rooftops.energy import load_site, projected_area_m2, roof_potential  # noqa: E402
from rooftops.models import YOLO_CONF, Segmenter, merge_duplicates  # noqa: E402
from rooftops.orientation import FLAT_THRESHOLD, estimate_roof  # noqa: E402
from rooftops.training import save_json  # noqa: E402
from rooftops.viz import draw_prediction  # noqa: E402

BORDER_PX = 3


def auto_imgsz(width_px: int, gsd: float) -> int:
    side_m = width_px * gsd
    return max(320, int(round(384 * side_m / 50.0 / 32)) * 32)


def touches_border(m: np.ndarray, tol: int = BORDER_PX) -> bool:
    return bool(m[:tol].any() or m[-tol:].any() or m[:, :tol].any() or m[:, -tol:].any())


def select(masks: list, point: tuple[int, int], gsd: float, max_m: float) -> tuple[int | None, float | None]:
    x, y = point
    best, best_d = None, None
    for k, m in enumerate(masks):
        if m[y, x]:
            return k, 0.0
        ys, xs = np.nonzero(m)
        d = float(np.min(np.hypot(xs - x, ys - y))) * gsd
        if best_d is None or d < best_d:
            best, best_d = k, d
    return (best, best_d) if best_d is not None and best_d <= max_m else (None, best_d)


def process(path: str, a, site, segmenters: dict) -> dict:
    image = read_rgb(path)
    h, w = image.shape[:2]
    imgsz = a.imgsz if a.imgsz != "auto" else auto_imgsz(w, a.gsd)
    if imgsz not in segmenters:
        segmenters[imgsz] = Segmenter("yolo", a.weights, imgsz)
    masks, scores = segmenters[imgsz].instances(path, image, conf=a.conf)
    masks = merge_duplicates(masks, scores)

    roofs = [estimate_roof(m, image, a.flat_threshold) for m in masks]
    results = []
    for i, (m, roof) in enumerate(zip(masks, roofs)):
        p = roof_potential(site, projected_area_m2(m, a.gsd), roof, a.roof_tilt)
        ys, xs = np.nonzero(m)
        results.append({"id": i, "centroid_px": [round(float(xs.mean()), 1), round(float(ys.mean()), 1)],
                        "ridge_axis_deg": None if roof.ridge_axis_deg is None else round(roof.ridge_axis_deg, 1),
                        "touches_border": touches_border(m), **p})

    selected, distance = (None, None)
    if a.point:
        selected, distance = select(masks, tuple(a.point), a.gsd, a.max_distance)

    stem = os.path.splitext(os.path.basename(path))[0]
    out_dir = os.path.join(a.out, stem)
    os.makedirs(out_dir, exist_ok=True)
    annotated = draw_prediction(image, masks, roofs, selected, tuple(a.point) if a.point else None)
    cv2.imwrite(os.path.join(out_dir, f"{stem}_result.png"), cv2.cvtColor(annotated, cv2.COLOR_RGB2BGR))

    total = sum(r["annual_kwh"] or 0.0 for r in results)
    report = {
        "image": os.path.abspath(path), "size_px": [w, h], "gsd_m": a.gsd, "ground_area_m2": round(w * h * a.gsd ** 2, 1),
        "imgsz": imgsz, "site": site.name, "roof_tilt_deg": a.roof_tilt or site.roof_tilt_deg,
        "roofs": results,
        "totals": {"roofs": len(results), "module_area_m2": round(sum(r["module_area_m2"] for r in results), 1),
                   "annual_kwh": round(total, 1),
                   "monthly_kwh": [round(sum((r["monthly_kwh"] or [0] * 12)[k] for r in results), 1) for k in range(12)]},
    }
    if a.point:
        report["selected"] = {"point_px": a.point, "roof_id": selected,
                              "distance_m": None if distance is None else round(distance, 1)}
    save_json(report, os.path.join(out_dir, f"{stem}.json"))

    print(f"\n{os.path.basename(path)}: {len(results)} roofs, {report['totals']['module_area_m2']:.0f} m2 of modules, "
          f"{total / 1000:.1f} MWh/year  (imgsz {imgsz})")
    if a.point:
        if selected is None:
            print("  no roof at the given point" + (f" (nearest at {distance:.0f} m)" if distance is not None else ""))
        else:
            r = results[selected]
            print(f"  selected roof {selected}: {r['roof_type']}, {r['area_proj_m2']:.0f} m2 projected, "
                  f"{r['annual_kwh']:.0f} kWh/year" + ("  [touches the border: area may be cut]" if r["touches_border"] else ""))
    print(f"  -> {out_dir}")
    return report


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--image", required=True, help="image file, or a folder of images")
    ap.add_argument("--gsd", type=float, required=True, help="ground sampling distance, metres per pixel")
    ap.add_argument("--weights", required=True, help="fine-tuned YOLO weights (.pt)")
    ap.add_argument("--site", default="configs/porto_alegre.yaml", help="site and system parameters (YAML)")
    ap.add_argument("--imgsz", default="auto", type=lambda v: v if v == "auto" else int(v))
    ap.add_argument("--conf", type=float, default=YOLO_CONF)
    ap.add_argument("--roof-tilt", type=float, help="pitched-roof tilt in degrees (default: from the site file)")
    ap.add_argument("--flat-threshold", type=float, default=FLAT_THRESHOLD)
    ap.add_argument("--point", type=int, nargs=2, metavar=("X", "Y"), help="pixel of the building of interest")
    ap.add_argument("--max-distance", type=float, default=10.0, help="metres, for --point")
    ap.add_argument("--out", default="output")
    a = ap.parse_args()

    site = load_site(a.site)
    paths = ([os.path.join(a.image, f) for f in sorted(os.listdir(a.image)) if f.lower().endswith(IMAGE_EXTENSIONS)]
             if os.path.isdir(a.image) else [a.image])
    segmenters = {}
    reports = [process(p, a, site, segmenters) for p in paths]
    if len(reports) > 1:
        total = sum(r["totals"]["annual_kwh"] for r in reports)
        area = sum(r["ground_area_m2"] for r in reports)
        print(f"\n{len(reports)} images: {sum(r['totals']['roofs'] for r in reports)} roofs, {total / 1000:.1f} MWh/year, "
              f"{total / area:.1f} kWh per m2 of ground")


if __name__ == "__main__":
    main()
