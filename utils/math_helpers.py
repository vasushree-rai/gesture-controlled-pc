"""
utils/math_helpers.py
Geometry utilities used across the pipeline.
"""

import math
import numpy as np
from typing import Tuple, List


def euclidean(p1: Tuple, p2: Tuple) -> float:
    """2D Euclidean distance between two (x, y) tuples."""
    return math.hypot(p1[0] - p2[0], p1[1] - p2[1])


def angle_between(p1: Tuple, centre: Tuple, p2: Tuple) -> float:
    """Angle at `centre` formed by p1–centre–p2, in degrees."""
    v1 = (p1[0] - centre[0], p1[1] - centre[1])
    v2 = (p2[0] - centre[0], p2[1] - centre[1])
    dot = v1[0] * v2[0] + v1[1] * v2[1]
    mag = math.hypot(*v1) * math.hypot(*v2)
    if mag == 0:
        return 0.0
    cos_a = max(-1.0, min(1.0, dot / mag))
    return math.degrees(math.acos(cos_a))


def ewma(prev: float, current: float, alpha: float) -> float:
    """Exponentially weighted moving average."""
    return prev + alpha * (current - prev)


def map_range(
    value: float,
    in_min: float,
    in_max: float,
    out_min: float,
    out_max: float,
    clamp: bool = True,
) -> float:
    """Linear interpolation between ranges (np.interp equivalent)."""
    result = out_min + (value - in_min) * (out_max - out_min) / max(
        in_max - in_min, 1e-9
    )
    if clamp:
        lo, hi = min(out_min, out_max), max(out_min, out_max)
        result = max(lo, min(hi, result))
    return result


def centroid(points: List[Tuple]) -> Tuple:
    """Mean (x, y) of a list of points."""
    if not points:
        return (0, 0)
    xs = [p[0] for p in points]
    ys = [p[1] for p in points]
    return (sum(xs) / len(xs), sum(ys) / len(ys))


def polar_angle(cx: float, cy: float, x: float, y: float) -> float:
    """Angle in degrees from centre point to target point."""
    return math.degrees(math.atan2(y - cy, x - cx))


def wrap_delta(delta: float) -> float:
    """Wrap angle delta to [-180, 180]."""
    while delta > 180:
        delta -= 360
    while delta < -180:
        delta += 360
    return delta
