"""Recordings (iPad JSON) -> training sequences in the model's format (normalized offsets)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .strokes import align, coords_to_offsets, denoise

MAX_STROKE_LEN = 1200
STEPS_PER_CHAR = 25.0  # point density as in IAM-OnDB (measured from the base model: ~23-28 steps/char)


def resample_by_time(points: list[dict], dt: float) -> np.ndarray:
    """One stroke (list of {x,y,t}) -> points sampled uniformly in time [n,2]."""
    a = np.array([[p["x"], p["y"], p["t"]] for p in points], dtype=np.float64)
    if len(a) == 1:
        return a[:, :2]
    t = a[:, 2] - a[0, 2]
    # timestamps must be strictly increasing
    for i in range(1, len(t)):
        if t[i] <= t[i - 1]:
            t[i] = t[i - 1] + 1e-3
    n = max(2, int(round(t[-1] / dt)) + 1)
    tt = np.linspace(0, t[-1], n)
    if len(a) >= 3:  # smooth, overshoot-free interpolation (iPad Safari only delivers ~60 Hz)
        from scipy.interpolate import PchipInterpolator
        return np.stack([PchipInterpolator(t, a[:, 0])(tt), PchipInterpolator(t, a[:, 1])(tt)], 1)
    return np.stack([np.interp(tt, t, a[:, 0]), np.interp(tt, t, a[:, 1])], 1)


def recording_to_offsets(rec: dict, steps_per_char: float = STEPS_PER_CHAR) -> np.ndarray | None:
    strokes = [s for s in rec["strokes"] if s]
    text = rec["text"]
    if not strokes or not text:
        return None
    n_chars = len(text)
    spc = min(steps_per_char, (MAX_STROKE_LEN - 10) / max(1, n_chars))
    pen_time = sum(max(1.0, s[-1]["t"] - s[0]["t"]) for s in strokes)
    target = spc * n_chars - len(strokes)  # pen-up jumps count as 1 step each
    dt = pen_time / max(target, len(strokes) * 2)
    coords = []
    for s in strokes:
        xy = resample_by_time(s, dt)
        eos = np.zeros((len(xy), 1)); eos[-1] = 1
        coords.append(np.hstack([xy, eos]))
    c = np.vstack(coords)
    c[:, 1] *= -1  # screen: y down -> model: y up
    c[:, :2] = align(c[:, :2])
    c = denoise(c)
    off = coords_to_offsets(c)[:MAX_STROKE_LEN]
    med = np.median(np.linalg.norm(off[:, :2], axis=1))
    if med <= 0:
        return None
    off[:, :2] /= med
    return off.astype(np.float32)


def points_to_offsets(strokes: list[list], text: str, steps_per_char: float = STEPS_PER_CHAR) -> np.ndarray | None:
    """Strokes without timestamps (Goodnotes): points are pen samples, so ~uniform in time.
    Resampling over the point index therefore preserves the speed (y down as on screen)."""
    from scipy.interpolate import PchipInterpolator
    strokes = [np.asarray(s, dtype=np.float64) for s in strokes if len(s)]
    if not strokes or not text:
        return None
    n_chars = len(text)
    spc = min(steps_per_char, (MAX_STROKE_LEN - 10) / max(1, n_chars))
    total_pts = sum(len(s) for s in strokes)
    target = max(len(strokes) * 2, spc * n_chars - len(strokes))
    coords = []
    for s in strokes:
        n = max(1 if len(s) == 1 else 2, int(round(len(s) / total_pts * target)))
        if len(s) >= 3:
            t = np.arange(len(s), dtype=np.float64)
            tt = np.linspace(0, len(s) - 1, n)
            xy = np.stack([PchipInterpolator(t, s[:, 0])(tt), PchipInterpolator(t, s[:, 1])(tt)], 1)
        elif len(s) == 2:
            xy = s[0] + np.linspace(0, 1, n)[:, None] * (s[1] - s[0])
        else:
            xy = s[:1]
        eos = np.zeros((len(xy), 1)); eos[-1] = 1
        coords.append(np.hstack([xy, eos]))
    c = np.vstack(coords)
    c[:, 1] *= -1
    c[:, :2] = align(c[:, :2])
    c = denoise(c)
    off = coords_to_offsets(c)[:MAX_STROKE_LEN]
    med = np.median(np.linalg.norm(off[:, :2], axis=1))
    if med <= 0:
        return None
    off[:, :2] /= med
    return off.astype(np.float32)


def load_notebook_segments(seg_dir: Path) -> list[dict]:
    out = []
    for f in sorted(Path(seg_dir).glob("*.json")):
        if f.name.endswith(".auto.json"):  # unreviewed -> excluded from training
            continue
        for r in json.loads(f.read_text()):
            off = points_to_offsets(r["strokes"], r["text"])
            if off is not None and len(off) >= 20:
                out.append({"file": r.get("source", f.stem), "text": r["text"], "offsets": off})
    return out


def load_recordings(rec_dir: Path) -> list[dict]:
    """Reads all recordings; for lines recorded multiple times, all versions are kept."""
    out = []
    for f in sorted(Path(rec_dir).glob("*.json")):
        try:
            r = json.loads(f.read_text())
        except Exception:  # noqa: BLE001
            continue
        off = recording_to_offsets(r)
        if off is None or len(off) < 20:
            continue
        out.append({"file": f.name, "text": r["text"], "offsets": off})
    return out
