"""Post-processing of the model output: offsets -> smoothed, aligned coordinates."""
from __future__ import annotations

import numpy as np
from scipy.signal import savgol_filter


def offsets_to_coords(offsets: np.ndarray) -> np.ndarray:
    return np.concatenate([np.cumsum(offsets[:, :2], axis=0), offsets[:, 2:3]], axis=1)


def coords_to_offsets(coords: np.ndarray) -> np.ndarray:
    off = np.concatenate([coords[1:, :2] - coords[:-1, :2], coords[1:, 2:3]], axis=1)
    return np.concatenate([np.array([[0, 0, 1]]), off], axis=0)


def split_strokes(coords: np.ndarray) -> list[np.ndarray]:
    """Splits [N,3] (x, y, eos) into individual strokes [n,2]."""
    parts = np.split(coords, np.where(coords[:, 2] == 1)[0] + 1, axis=0)
    return [p[:, :2] for p in parts if len(p) > 0]


def denoise(coords: np.ndarray) -> np.ndarray:
    out = []
    for p in np.split(coords, np.where(coords[:, 2] == 1)[0] + 1, axis=0):
        if len(p) == 0:
            continue
        if len(p) >= 7:
            p = p.copy()
            p[:, 0] = savgol_filter(p[:, 0], 7, 3, mode="nearest")
            p[:, 1] = savgol_filter(p[:, 1], 7, 3, mode="nearest")
        out.append(p)
    return np.vstack(out)


def align(xy: np.ndarray) -> np.ndarray:
    """Removes the global slant of the line (linear regression)."""
    xy = np.copy(xy)
    X = np.concatenate([np.ones([len(xy), 1]), xy[:, :1]], axis=1)
    offset, slope = np.linalg.lstsq(X, xy[:, 1:2], rcond=None)[0].squeeze()
    th = np.arctan(slope)
    R = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
    return xy @ R - offset


def trim_leading_artifacts(c: np.ndarray, body: float) -> np.ndarray:
    """Removes tiny strokes at the start that lie well before the actual text (prime leftovers)."""
    parts = [p for p in np.split(c, np.where(c[:, 2] == 1)[0] + 1, axis=0) if len(p)]
    while len(parts) > 1:
        p, rest = parts[0], np.vstack(parts[1:])
        ext = max(np.ptp(p[:, 0]), np.ptp(p[:, 1]))
        gap = rest[:, 0].min() - p[:, 0].max()
        if ext < 0.3 * body and gap > 0.4 * body:
            parts = parts[1:]
        else:
            break
    return np.vstack(parts)


def postprocess(offsets: np.ndarray, scale: float = 1.0, do_align: bool = True) -> np.ndarray:
    """Model offsets -> coordinates in 'model units' with y pointing down, baseline ~0."""
    c = offsets_to_coords(offsets.astype(np.float64))
    c = denoise(c)
    if do_align and len(c) > 2:
        c[:, :2] = align(c[:, :2])
    c[:, 1] *= -1  # model: y up; SVG: y down
    c[:, :2] *= scale
    return c
