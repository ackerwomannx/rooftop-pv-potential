"""Drawing helpers for result figures."""
import cv2
import matplotlib.pyplot as plt
import numpy as np


def colors(n: int) -> list[tuple[int, int, int]]:
    cmap = plt.get_cmap("tab20")
    return [tuple(int(255 * c) for c in cmap(i % 20)[:3]) for i in range(n)]


def draw_instances(image_rgb: np.ndarray, masks: list[np.ndarray], alpha: float = 0.45) -> np.ndarray:
    """Each instance filled and outlined in its own colour, to show how roofs are separated."""
    layer = image_rgb.copy()
    for m, c in zip(masks, colors(len(masks))):
        layer[m > 0] = c
    out = cv2.addWeighted(layer, alpha, image_rgb, 1 - alpha, 0)
    for m, c in zip(masks, colors(len(masks))):
        contours, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(out, contours, -1, c, 2)
    return out


def upscale(image: np.ndarray, masks: list[np.ndarray], min_side: int = 384) -> tuple[np.ndarray, list[np.ndarray], int]:
    """Enlarge small tiles for drawing only (nearest neighbour for masks)."""
    k = max(1, round(min_side / image.shape[1]))
    if k == 1:
        return image, masks, 1
    return (cv2.resize(image, None, fx=k, fy=k, interpolation=cv2.INTER_CUBIC),
            [cv2.resize(m, None, fx=k, fy=k, interpolation=cv2.INTER_NEAREST) for m in masks], k)


def draw_prediction(image_rgb: np.ndarray, masks: list[np.ndarray], roofs: list, selected: int | None,
                    marker: tuple[int, int] | None = None) -> np.ndarray:
    """
    Roof outlines (selected roof in yellow, others in white), estimated ridge axis in red and
    "F" on roofs classified as flat. Each roof is numbered as in the JSON output.
    """
    image, masks, k = upscale(image_rgb, masks)
    out = image.copy()
    for i, (m, roof) in enumerate(zip(masks, roofs)):
        contours, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        color = (255, 215, 0) if i == selected else (255, 255, 255)
        if i == selected:
            layer = out.copy()
            cv2.drawContours(layer, contours, -1, color, cv2.FILLED)
            out = cv2.addWeighted(layer, 0.35, out, 0.65, 0)
        cv2.drawContours(out, contours, -1, color, 2)
        ys, xs = np.nonzero(m)
        cx, cy = xs.mean(), ys.mean()
        if roof.ridge_axis_deg is not None:
            t = np.radians(roof.ridge_axis_deg)
            d = np.array([np.sin(t), -np.cos(t)]) * 0.35 * np.sqrt(m.sum())
            p0, p1 = np.array([cx, cy]) - d, np.array([cx, cy]) + d
            cv2.line(out, tuple(p0.astype(int)), tuple(p1.astype(int)), (255, 40, 40), 2)
        label = f"{i}F" if roof.roof_type == "flat" else str(i)
        cv2.putText(out, label, (int(cx) - 8, int(cy) + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 3)
        cv2.putText(out, label, (int(cx) - 8, int(cy) + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    if marker is not None:
        cv2.drawMarker(out, (marker[0] * k, marker[1] * k), (255, 0, 255), cv2.MARKER_CROSS, 16, 2)
    return out
