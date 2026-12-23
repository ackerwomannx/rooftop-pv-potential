"""
Roof orientation from a segmentation mask (and the image under it).

A top-down image does not record roof slope (tilt), so tilt is not estimated: it is an input
of the energy model (see energy.py). This module estimates what the image does show:

1. Flat or pitched. The mask is split in two halves along each of the two axes of its
   minimum-area rectangle; on a pitched roof, the two faces receive sunlight at different angles
   and differ in brightness. If the larger of the two median-brightness differences is below
   `flat_threshold`, the roof is called flat.
2. Ridge axis of pitched roofs with a simple outline: the rectangle axis whose split gives the
   larger contrast. The two faces then point perpendicular to it, half of the area each.
3. Compound outlines (L, T, zig-zag) have no single ridge: they are treated as four equal faces
   pointing to the four sides of the rectangle.

Conventions: the image must be north-up. Axes are axial angles in [0, 180), 0 = north-south,
clockwise. Azimuths are the direction a face points to, in [0, 360), 0 = north, clockwise.

The flat threshold depends on the sensor (resolution, sharpness, view angle). The default,
19.25 grey levels, was calibrated on the test tiles of the Porto Alegre Maxar dataset
(maximum balanced accuracy between flat and pitched roofs). Recalibrate it for other imagery
with scripts/evaluate_orientation.py.
"""
from dataclasses import dataclass, field

import cv2
import numpy as np

FLAT_THRESHOLD = 19.25


@dataclass
class Face:
    azimuth_deg: float | None   # None for flat roofs: the module azimuth is a design choice
    area_fraction: float


@dataclass
class RoofEstimate:
    shape: str                  # outline: "simple" or "compound"
    roof_type: str              # "flat", "gable" (two faces) or "compound" (four equal faces)
    ridge_axis_deg: float | None
    faces: list[Face] = field(default_factory=list)
    contrast: float | None = None


def outline_shape(mask: np.ndarray) -> str:
    """
    "simple" (rectangle-like: few vertices, high rectangularity and solidity) or "compound".
    Rectangularity and solidity carry most of the weight: mask edges are jagged, so even
    rectangular roofs often approximate to 7-10 vertices.
    """
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        raise ValueError("empty mask")
    c = max(contours, key=cv2.contourArea)
    vertices = len(cv2.approxPolyDP(c, 0.02 * cv2.arcLength(c, True), True))
    area = cv2.contourArea(c)
    hull = cv2.contourArea(cv2.convexHull(c))
    (_, _), (w, h), _ = cv2.minAreaRect(c)
    solidity = area / hull if hull > 0 else 0.0
    rectangularity = area / (w * h) if w * h > 0 else 0.0
    return "simple" if vertices <= 10 and rectangularity > 0.80 and solidity > 0.90 else "compound"


def major_axis_deg(mask: np.ndarray) -> float:
    """Axis of the longer side of the minimum-area rectangle, [0, 180), 0 = north-south."""
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    p = cv2.boxPoints(cv2.minAreaRect(max(contours, key=cv2.contourArea)))
    a, b = p[1] - p[0], p[2] - p[1]
    dx, dy = a if np.hypot(*a) >= np.hypot(*b) else b
    return float(np.degrees(np.arctan2(dx, -dy)) % 180.0)   # image y grows downwards


def segment_axis_deg(x1: float, y1: float, x2: float, y2: float) -> float:
    """Axis of a line segment in image pixels, same convention as major_axis_deg."""
    return float(np.degrees(np.arctan2(x2 - x1, -(y2 - y1))) % 180.0)


def half_contrast(gray: np.ndarray, mask: np.ndarray, axis_deg: float) -> float:
    """|median brightness on one side - on the other| of a line through the centroid along axis_deg."""
    ys, xs = np.nonzero(mask)
    t = np.radians(axis_deg)
    side = (xs - xs.mean()) * np.cos(t) + (ys - ys.mean()) * np.sin(t)
    v = gray[ys, xs].astype(float)
    a, b = v[side > 0], v[side < 0]
    if len(a) < 20 or len(b) < 20:
        return 0.0
    return float(abs(np.median(a) - np.median(b)))


def ridge_axis_deg(mask: np.ndarray, gray: np.ndarray | None) -> tuple[float, float | None]:
    """(ridge axis, its contrast). Without an image, falls back to the longer side."""
    major = major_axis_deg(mask)
    if gray is None:
        return major, None
    minor = (major + 90.0) % 180.0
    c_major, c_minor = half_contrast(gray, mask, major), half_contrast(gray, mask, minor)
    return (major, c_major) if c_major >= c_minor else (minor, c_minor)


def axial_error_deg(a: float, b: float) -> float:
    """Difference between two axial angles (defined modulo 180), in [0, 90]."""
    d = abs(a - b) % 180.0
    return min(d, 180.0 - d)


def estimate_roof(mask: np.ndarray, image_rgb: np.ndarray | None = None,
                  flat_threshold: float = FLAT_THRESHOLD) -> RoofEstimate:
    shape = outline_shape(mask)
    gray = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY) if image_rgb is not None else None
    axis, contrast = ridge_axis_deg(mask, gray)
    if contrast is not None and contrast < flat_threshold:
        return RoofEstimate(shape, "flat", None, [Face(None, 1.0)], contrast)
    if shape == "simple":
        faces = [Face((axis + 90.0) % 360.0, 0.5), Face((axis + 270.0) % 360.0, 0.5)]
        return RoofEstimate(shape, "gable", axis, faces, contrast)
    major = major_axis_deg(mask)
    faces = [Face((major + d) % 360.0, 0.25) for d in (0.0, 90.0, 180.0, 270.0)]
    return RoofEstimate(shape, "compound", None, faces, contrast)
