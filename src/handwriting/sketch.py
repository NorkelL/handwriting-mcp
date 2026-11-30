"""Hand-drawn shapes (slightly shaky, with overshoots) as SVG paths."""
from __future__ import annotations

import math
import random

import numpy as np


def _wobble(pts: np.ndarray, rng: random.Random, amp: float) -> np.ndarray:
    """Low-frequency wobble perpendicular to the drawing direction."""
    if len(pts) < 3 or amp <= 0:
        return pts
    n = len(pts)
    t = np.linspace(0, 1, n)
    ph1, ph2 = rng.uniform(0, 6.28), rng.uniform(0, 6.28)
    f1, f2 = rng.uniform(0.6, 1.4), rng.uniform(1.8, 3.2)
    off = amp * (0.7 * np.sin(2 * np.pi * f1 * t + ph1) + 0.3 * np.sin(2 * np.pi * f2 * t + ph2))
    off *= np.sin(np.pi * t) ** 0.5  # ends stay close to the target
    d = np.gradient(pts, axis=0)
    nrm = np.stack([-d[:, 1], d[:, 0]], 1)
    nrm /= np.linalg.norm(nrm, axis=1, keepdims=True) + 1e-9
    return pts + nrm * off[:, None]


def _seg(x1, y1, x2, y2, rng, rough, overshoot=True):
    L = math.hypot(x2 - x1, y2 - y1)
    n = max(8, int(L / 6))
    ext = (rng.uniform(0.0, 0.04) * L if overshoot else 0)
    ux, uy = ((x2 - x1) / L, (y2 - y1) / L) if L else (0, 0)
    a = np.array([x1 - ux * ext * 0.3, y1 - uy * ext * 0.3])
    b = np.array([x2 + ux * ext, y2 + uy * ext])
    pts = a + np.linspace(0, 1, n)[:, None] * (b - a)
    # slight bow like a real stroke
    bow = rng.uniform(-1, 1) * min(L * 0.012, 4) * rough
    t = np.linspace(0, 1, n)
    pts += np.stack([-uy, ux]) * (bow * np.sin(np.pi * t))[:, None]
    return _wobble(pts, rng, min(1.6, 0.004 * L + 0.4) * rough)


def _d(pts: np.ndarray) -> str:
    f = lambda v: f"{v:.1f}"
    s = [f"M{f(pts[0,0])} {f(pts[0,1])}"]
    for i in range(1, len(pts) - 1):
        mx, my = (pts[i] + pts[i + 1]) / 2
        s.append(f"Q{f(pts[i,0])} {f(pts[i,1])} {f(mx)} {f(my)}")
    s.append(f"L{f(pts[-1,0])} {f(pts[-1,1])}")
    return "".join(s)


def shape_svg(item: dict, seed: int) -> str:
    """item: {"type": line|arrow|rect|ellipse|underline|polyline|bracket, ...geometry, color, width, rough, fill}"""
    paths, fill_el = shape_geometry(item, seed)
    color = item.get("color", "#1b1b2f")
    sw = float(item.get("width", 2.0))
    d = "".join(_d(p) for p in paths)
    return (f'{fill_el}<path d="{d}" fill="none" stroke="{color}" stroke-width="{sw:.2f}" '
            f'stroke-linecap="round" stroke-linejoin="round"/>')


def shape_geometry(item: dict, seed: int) -> tuple[list[np.ndarray], str]:
    """Polylines of the shape (for SVG or real Goodnotes strokes) + optional SVG fill element."""
    rng = random.Random(seed)
    t = item["type"]
    rough = float(item.get("rough", 1.0))
    sw = float(item.get("width", 2.0))
    paths: list[np.ndarray] = []
    fill = item.get("fill")
    fill_el = ""

    if t in ("line", "arrow", "underline"):
        x1, y1, x2, y2 = (float(item[k]) for k in ("x1", "y1", "x2", "y2"))
        paths.append(_seg(x1, y1, x2, y2, rng, rough, overshoot=t != "arrow"))
        if t == "arrow" or item.get("head_start"):
            hs = float(item.get("head", 12 + sw * 2))
            for (ax, ay, bx, by) in ([(x1, y1, x2, y2)] if t == "arrow" else []) + \
                                    ([(x2, y2, x1, y1)] if item.get("head_start") else []):
                ang = math.atan2(by - ay, bx - ax)
                for side in (-1, 1):
                    a2 = ang + math.pi + side * rng.uniform(0.42, 0.52)
                    l = hs * rng.uniform(0.9, 1.1)
                    paths.append(_seg(bx, by, bx + l * math.cos(a2), by + l * math.sin(a2), rng, rough * 0.5, False))
        if t == "underline" and item.get("double"):
            g = sw * 2.5
            paths.append(_seg(x1 + rng.uniform(-3, 3), y1 + g, x2 + rng.uniform(-6, 2), y2 + g, rng, rough))
    elif t == "rect":
        x, y, w, h = (float(item[k]) for k in ("x", "y", "w", "h"))
        j = lambda: rng.uniform(-1.5, 1.5) * rough
        c = [(x + j(), y + j()), (x + w + j(), y + j()), (x + w + j(), y + h + j()), (x + j(), y + h + j())]
        if fill:
            fill_el = f'<polygon points="{" ".join(f"{a:.1f},{b:.1f}" for a, b in c)}" fill="{fill}" stroke="none"/>'
        for i in range(4):
            (ax, ay), (bx, by) = c[i], c[(i + 1) % 4]
            paths.append(_seg(ax, ay, bx, by, rng, rough))
    elif t == "ellipse":
        cx, cy, rx, ry = (float(item[k]) for k in ("cx", "cy", "rx", "ry"))
        start = rng.uniform(0, 2 * math.pi)
        span = 2 * math.pi * rng.uniform(1.04, 1.12)  # closes with an overlap, like by hand
        n = max(40, int((rx + ry) / 2))
        th = start + np.linspace(0, span, n)
        grow = 1 + np.linspace(0, rng.uniform(0.03, 0.08), n) * rough
        pts = np.stack([cx + rx * grow * np.cos(th), cy + ry * grow * np.sin(th)], 1)
        if fill:
            fill_el = f'<ellipse cx="{cx}" cy="{cy}" rx="{rx}" ry="{ry}" fill="{fill}" stroke="none"/>'
        paths.append(_wobble(pts, rng, 1.2 * rough))
    elif t == "polyline":
        p = [tuple(map(float, q)) for q in item["points"]]
        for (ax, ay), (bx, by) in zip(p, p[1:]):
            paths.append(_seg(ax, ay, bx, by, rng, rough, overshoot=False))
    elif t == "bracket":  # curly brace, vertical: x, y1, y2, side=left|right
        x, y1, y2 = float(item["x"]), float(item["y1"]), float(item["y2"])
        s = -1 if item.get("side", "left") == "left" else 1
        w = float(item.get("depth", 10))
        ym = (y1 + y2) / 2
        tt = np.linspace(0, 1, 30)
        up = np.stack([x - s * w * 0.5 * np.sin(np.pi * tt) + s * w * tt ** 4, y1 + (ym - y1) * tt], 1)
        lo = np.stack([x - s * w * 0.5 * np.sin(np.pi * tt) + s * w * (1 - tt) ** 4, ym + (y2 - ym) * tt], 1)
        paths.append(_wobble(np.vstack([up, lo]), rng, 0.6 * rough))
    else:
        raise ValueError(f"Unknown shape '{t}' (line, arrow, underline, rect, ellipse, polyline, bracket)")
    return paths, fill_el
