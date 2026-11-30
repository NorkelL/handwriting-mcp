"""Handwriting engine: styles, generation with quality checks, line wrapping, layout, rendering."""
from __future__ import annotations

import json
import os
import random
import threading
import time
import uuid
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch

from .alphabet import Alphabet
from .model import HandwritingRNN, load_sjvasquez
from .strokes import postprocess, split_strokes, trim_leading_artifacts

ROOT = Path(os.environ.get("HANDWRITING_HOME", Path(__file__).resolve().parents[2]))
OUT = Path(os.environ.get("HANDWRITING_OUT", ROOT / "out" / "generated"))
DEVICE = os.environ.get("HANDWRITING_DEVICE", "cpu")
torch.set_num_threads(int(os.environ.get("HANDWRITING_THREADS", "8")))

SEG_MAX_CHARS = 40      # longer lines are split into segments (model is trained on ~75 chars incl. prime)
CANDIDATES = 3          # candidates per segment, the best one wins
BODY_PER_FS = 0.5       # "body" (10th-90th percentile of the ink) = half the font size
BASELINE_K = float(os.environ.get("HANDWRITING_BASELINE_K", "0.4"))

# Replacements for characters a model does not know (yet)
# Words for spelled-out symbols, by language (HANDWRITING_SPELLOUT=en|de)
SPELLOUT = {"en": {"€": " Euro", "%": " percent", "&": "and", "+": "plus", "@": "at", "§": "Sec."},
            "de": {"€": " Euro", "%": " Prozent", "&": "und", "+": "plus", "@": "at", "§": "Par."}}
TRANSLIT = {"ä": "ae", "ö": "oe", "ü": "ue", "Ä": "Ae", "Ö": "Oe", "Ü": "Ue", "ß": "ss", "Q": "Q", "X": "X", "Z": "Z",
            **SPELLOUT.get(os.environ.get("HANDWRITING_SPELLOUT", "en"), SPELLOUT["en"]), "=": "-", "/": "-",
            "*": "x", "<": "(", ">": ")", "[": "(", "]": ")", "_": "-", "„": '"', "“": '"', "”": '"', "‚": "'",
            "‘": "'", "’": "'", "–": "-", "—": "-", "…": "...", "\t": " "}
CASE_FALLBACK = {"Q": "q", "X": "x", "Z": "z"}


# Characters the model knows but does not write cleanly (too few training examples) -> spell out
WEAK_CHARS = set(os.environ.get("HANDWRITING_WEAK_CHARS", "€%&"))
UMLAUTS = set("äöüÄÖÜ")
UMLAUT_DOTS = os.environ.get("HANDWRITING_UMLAUT_DOTS", "1") != "0"


def add_umlaut_dots(c: np.ndarray, align: np.ndarray, text: str, off0: int, body: float) -> np.ndarray:
    """Adds missing umlaut dots. c: coordinates [N,3] (y down), align: character index per point.

    The model often omits the dots (too few training examples). From the attention we know which
    points belong to the ä/ö/ü; if there are no small strokes above it, two short strokes are added."""
    if len(align) != len(c):
        return c
    pen_down = np.ones(len(c), bool)
    pen_down[1:] = c[:-1, 2] == 0  # point i is part of a stroke if the previous one was not a stroke end
    parts = [p for p in np.split(np.arange(len(c)), np.where(c[:, 2] == 1)[0] + 1) if len(p)]
    small = []  # (center x, y, earliest char index) of small strokes = possible dots
    for p in parts:
        ext = max(np.ptp(c[p, 0]), np.ptp(c[p, 1]))
        if ext < 0.35 * body:
            mx, my = c[p, :2].mean(0)
            small.append((mx, my, int(align[p].min())))
    rng = np.random.default_rng(len(c))
    # lowercase height (x-height) of the whole line: more robust than the highest point of a single letter
    ys = c[pen_down, 1]
    mid = float(np.median(ys))
    xtop = mid - 0.45 * body
    new = []
    for j, ch in enumerate(text):
        if ch not in UMLAUTS:
            continue
        # The attention lags slightly behind: the letter lies in the later points of j
        # and the first points of j+1
        idx_j = np.where((align == off0 + j) & pen_down)[0]
        idx_n = np.where((align == off0 + j + 1) & pen_down)[0]
        if len(idx_j) + len(idx_n) < 4:
            continue
        idx = np.concatenate([idx_j[int(len(idx_j) * 0.4):], idx_n[:max(1, int(len(idx_n) * 0.4))]])
        pts = c[idx, :2]
        x0, x1 = np.percentile(pts[:, 0], [10, 90])
        cx, w = float(np.median(pts[:, 0])), max(x1 - x0, 0.5 * body)
        w = min(w, 1.0 * body)
        top = (mid - 1.15 * body) if ch.isupper() else xtop
        # only small strokes written at the umlaut or later (not parts of the preceding letter)
        has = any(s[2] >= off0 + j and abs(s[0] - cx) < 0.7 * w and top - 1.4 * body < s[1] < top - 0.05 * body
                  for s in small)
        if has:
            continue
        y = top - 0.35 * body
        for dx in (-0.22 * w, 0.22 * w):
            px, py = cx + dx + rng.normal(0, 0.03 * body), y + rng.normal(0, 0.04 * body)
            L = 0.07 * body
            a = rng.uniform(-0.6, 0.2)
            new.append(np.array([[px - L * np.cos(a), py - L * np.sin(a), 0],
                                 [px + L * np.cos(a), py + L * np.sin(a), 1]]))
    if not new:
        return c
    c = c.copy()
    c[-1, 2] = 1
    return np.vstack([c] + new)


@dataclass
class Style:
    id: str
    model: str
    prime_strokes: np.ndarray | None
    prime_text: str
    label: str


@dataclass
class Line:
    text: str
    strokes: list[np.ndarray]          # px, relative to the text box origin
    baseline: float = 0.0
    bbox: tuple = (0, 0, 0, 0)         # x0, y0, x1, y1


@dataclass
class Layout:
    id: str
    text: str
    style: str
    font_size: float
    lines: list[Line]
    width: float
    height: float
    line_height: float
    seed: int
    warnings: list[str] = field(default_factory=list)

    def ink_bbox(self):
        pts = [s for l in self.lines for s in l.strokes]
        if not pts:
            return (0, 0, 0, 0)
        a = np.vstack(pts)
        return (float(a[:, 0].min()), float(a[:, 1].min()), float(a[:, 0].max()), float(a[:, 1].max()))

    def metrics(self):
        x0, y0, x1, y1 = self.ink_bbox()
        return {
            "layout_id": self.id, "style": self.style, "font_size": self.font_size, "seed": self.seed,
            "box": {"width": round(self.width, 1), "height": round(self.height, 1)},
            "ink_bbox": [round(v, 1) for v in (x0, y0, x1, y1)],
            "line_height": round(self.line_height, 1),
            "lines": [{"text": l.text, "baseline_y": round(l.baseline, 1),
                       "x0": round(l.bbox[0], 1), "x1": round(l.bbox[2], 1),
                       "width": round(l.bbox[2] - l.bbox[0], 1)} for l in self.lines],
            "warnings": self.warnings,
        }


class Engine:
    def __init__(self):
        self.lock = threading.RLock()
        self.models: dict[str, tuple[HandwritingRNN, Alphabet]] = {}
        self.styles: dict[str, Style] = {}
        self.cache: OrderedDict[str, Layout] = OrderedDict()
        # calibration (letter width/body height per model+style): shipped values for the base styles plus a
        # local, generated file for everything else
        self.calib_file = ROOT / "data" / "calibration.json"
        base_calib = ROOT / "data" / "calibration.base.json"
        self.calib = json.loads(base_calib.read_text()) if base_calib.exists() else {}
        if self.calib_file.exists():
            self.calib.update(json.loads(self.calib_file.read_text()))
        self._register()

    # ------------------------------------------------------------------ Models & styles
    def _register(self):
        sdir = ROOT / "data" / "base_styles"
        labels = {0: "small, round, slightly slanted", 1: "loose, medium", 2: "cursive, wide (occasionally unstable)",
                  3: "connected, even", 4: "narrow, tall", 5: "small, neat", 6: "wide, flat, sweeping",
                  7: "print, clear and very legible (default)", 8: "connected, large", 9: "narrow, tall, upright",
                  10: "medium, balanced", 11: "round, medium", 12: "print, neat, compact"}
        for i in range(13):
            p = sdir / f"style-{i}-strokes.npy"
            if p.exists():
                self.styles[str(i)] = Style(str(i), "base", np.load(p),
                                            np.load(sdir / f"style-{i}-chars.npy").tobytes().decode(), labels.get(i, ""))
        # Custom styles (after fine-tuning): data/styles/<name>.npz with strokes, text, model
        for f in sorted((ROOT / "data" / "styles").glob("*.npz")):
            d = np.load(f, allow_pickle=False)
            self.styles[f.stem] = Style(f.stem, str(d["model"]), d["strokes"], str(d["text"]), str(d.get("label", "own handwriting")))

    def model(self, key: str):
        if key not in self.models:
            if key == "base":
                m, a = load_sjvasquez(str(ROOT / "weights" / "sjvasquez_weights.npz")), Alphabet.sjvasquez()
            else:
                ck = torch.load(ROOT / "models" / f"{key}.pt", map_location="cpu")
                a = Alphabet(ck["alphabet"])
                m = HandwritingRNN(len(a))
                m.load_state_dict(ck["state_dict"])
            self.models[key] = (m.to(DEVICE).eval(), a)
        return self.models[key]

    def default_style(self) -> str:
        """Default style: env HANDWRITING_DEFAULT_STYLE, else "default_style" in data/config.json
        (set by scripts/pick_styles.py save --default), else the base style '7'."""
        cand = [os.environ.get("HANDWRITING_DEFAULT_STYLE")]
        cfg = ROOT / "data" / "config.json"
        if cfg.exists():
            cand.append(json.loads(cfg.read_text()).get("default_style"))
        for c in cand:
            if c and c in self.styles:
                return c
        return "7"

    def style(self, sid) -> Style:
        sid = str(sid) if sid not in (None, "") else self.default_style()
        if "@" in sid:  # style with a different model, e.g. "7@my-model"
            base_id, model_key = sid.split("@", 1)
            if not (ROOT / "models" / f"{model_key}.pt").exists() and model_key != "base":
                raise ValueError(f"Unknown model '{model_key}'")
            b = self.style(base_id)
            return Style(sid, model_key, b.prime_strokes, b.prime_text, f"{b.label} (model {model_key})")
        if sid not in self.styles:
            raise ValueError(f"Unknown style '{sid}'. Available: {', '.join(self.styles)}")
        return self.styles[sid]

    # ------------------------------------------------------------------ Text preparation
    def sanitize(self, text: str, alpha: Alphabet) -> tuple[str, list[str]]:
        out, missing = [], set()
        for ch in text:
            if (ch in alpha.index and ch not in WEAK_CHARS) or ch == "\n":
                out.append(ch)
                continue
            rep = TRANSLIT.get(ch)
            if rep is not None and all(c in alpha.index for c in rep):
                out.append(rep)
            elif ch in CASE_FALLBACK:
                out.append(CASE_FALLBACK[ch])
            else:
                out.append("")
            missing.add(ch)
        warn = []
        if missing:
            warn.append("Characters not supported by the model were replaced/removed: " + " ".join(sorted(missing)))
        return "".join(out), warn

    # ------------------------------------------------------------------ Generation
    def _calibration(self, st: Style) -> dict:
        key = f"{st.model}:{st.id}"
        if key not in self.calib:
            text = "the quick brown fox jumps over the lazy dog"
            torch.manual_seed(1234)
            segs = self._generate(st, [text] * 4, 0.75, calibrating=True)
            ws = [np.ptp(c[:, 0]) / len(text) for c in segs]
            bs = [np.percentile(c[:, 1], 90) - np.percentile(c[:, 1], 10) for c in segs]
            self.calib[key] = {"wchar": float(np.median(ws)), "body": float(np.median(bs))}
            self.calib_file.parent.mkdir(parents=True, exist_ok=True)
            self.calib_file.write_text(json.dumps(self.calib, indent=1))
        return self.calib[key]

    def _generate(self, st: Style, texts: list[str], bias: float, calibrating=False) -> list[np.ndarray]:
        """Generates coordinates (model units, y down, center line ~0) for short texts (<= SEG_MAX_CHARS)."""
        m, alpha = self.model(st.model)
        cal = None if calibrating else self._calibration(st)
        result: list[np.ndarray | None] = [None] * len(texts)
        best_bad: list[tuple[float, np.ndarray] | None] = [None] * len(texts)
        todo = list(range(len(texts)))
        for _round in range(3):
            if not todo:
                break
            ids, primes, maxs, owner = [], [], [], []
            for i in todo:
                t = texts[i]
                enc = alpha.encode((st.prime_text + " " + t) if st.prime_strokes is not None else t)
                for _ in range(1 if calibrating else CANDIDATES):
                    ids.append(enc); primes.append(st.prime_strokes); maxs.append(40 * len(t) + 40); owner.append(i)
            outs = m.generate(ids, [bias] * len(ids), primes, maxs, device=DEVICE)
            clean = m.last_clean
            aligns = getattr(m, "last_align", [None] * len(outs))
            off0 = (len(st.prime_text) + 1) if st.prime_strokes is not None else 0
            for o, i, ok, al in zip(outs, owner, clean, aligns):
                if result[i] is not None or len(o) < 3:
                    continue
                c = postprocess(o)
                n = max(1, len(texts[i]))
                if calibrating:
                    result[i] = c
                    continue
                if al is not None and UMLAUT_DOTS and any(ch in UMLAUTS for ch in texts[i]):
                    c = add_umlaut_dots(c, al, texts[i], off0, cal["body"])
                c = trim_leading_artifacts(c, cal["body"])
                wr = np.ptp(c[:, 0]) / n / cal["wchar"]
                hr = np.ptp(c[:, 1]) / cal["body"]
                spc = len(o) / n
                good = ok and 0.5 < wr < 2.0 and hr < 7.0 and 8 < spc < 45
                if good:
                    result[i] = c
                else:
                    score = abs(np.log(max(wr, 1e-3))) + (0 if ok else 2) + max(0, hr - 7)
                    if best_bad[i] is None or score < best_bad[i][0]:
                        best_bad[i] = (score, c)
            todo = [i for i in todo if result[i] is None]
        for i in todo:
            result[i] = best_bad[i][1] if best_bad[i] else np.zeros((1, 3))
        return result  # type: ignore[return-value]

    # ------------------------------------------------------------------ Layout
    @staticmethod
    def _segments(line: str) -> list[str]:
        words, segs, cur = line.split(" "), [], ""
        for w in words:
            while len(w) > SEG_MAX_CHARS:
                if cur:
                    segs.append(cur); cur = ""
                segs.append(w[:SEG_MAX_CHARS]); w = w[SEG_MAX_CHARS:]
            if cur and len(cur) + 1 + len(w) > SEG_MAX_CHARS:
                segs.append(cur); cur = w
            else:
                cur = (cur + " " + w) if cur else w
        if cur:
            segs.append(cur)
        return segs

    def _build_lines(self, st, line_texts, bias, scale, cal):
        """Generates all lines (segments batched) and joins the segments horizontally."""
        all_segs, owner = [], []
        for li, t in enumerate(line_texts):
            for s in self._segments(t):
                all_segs.append(s); owner.append(li)
        coords = self._generate(st, all_segs, bias) if all_segs else []
        per_line: list[list[np.ndarray]] = [[] for _ in line_texts]
        for c, li in zip(coords, owner):
            per_line[li].append(c)
        space = 1.0 * cal["wchar"] * scale
        lines = []
        for t, segs in zip(line_texts, per_line):
            strokes, x = [], 0.0
            for c in segs:
                c = c.copy()
                c[:, :2] *= scale
                c[:, 1] -= np.median(c[:, 1])
                c[:, 0] -= c[:, 0].min() - x
                x = c[:, 0].max() + space
                strokes += split_strokes(c)
            lines.append((t, strokes))
        return lines

    def layout(self, text: str, style=None, font_size: float = 32, max_width: float | None = None,
               align: str = "left", line_height: float | None = None, neatness: float | None = None,
               seed: int | None = None) -> Layout:
        with self.lock:
            st = self.style(style)
            _, alpha = self.model(st.model)
            text, warnings = self.sanitize(text.replace("\r", ""), alpha)
            cal = self._calibration(st)
            seed = int(seed) if seed is not None else random.randint(0, 2**31 - 1)
            torch.manual_seed(seed)
            scale = BODY_PER_FS * font_size / cal["body"]
            lh = line_height or 1.6 * font_size
            bias = float(neatness) if neatness is not None else (0.75 if st.model == "base" else 1.5)
            est_w = cal["wchar"] * scale  # px per character (estimate)
            paragraphs = text.split("\n")

            def wrap(words: list[str], factor: float) -> list[str]:
                if not max_width:
                    return [" ".join(words)]
                out, cur = [], ""
                for w in words:
                    cand = (cur + " " + w) if cur else w
                    if cur and len(cand) * est_w * factor > max_width * 0.96:
                        out.append(cur); cur = w
                    else:
                        cur = cand
                out.append(cur)
                return out

            factor = 1.0
            built: list[tuple[str, list[np.ndarray]]] = []
            for para in paragraphs:
                words = [w for w in para.split(" ") if w]
                if not words:
                    built.append(("", []))
                    continue
                planned = wrap(words, factor)
                done_lines: list[tuple[str, list[np.ndarray]]] = []
                for _pass in range(3):
                    res = self._build_lines(st, planned, bias, scale, cal)
                    widths = [max((s[:, 0].max() for s in strokes), default=0) for _, strokes in res]
                    ratios = [w / max(1, len(t) * est_w) for (t, _), w in zip(res, widths) if t]
                    if ratios:
                        factor = max(factor * 0.5, float(np.median(ratios)))
                    over = [i for i, w in enumerate(widths) if max_width and w > max_width and len(planned[i].split(" ")) > 1]
                    if not over:
                        done_lines += res
                        break
                    k = over[0]
                    done_lines += res[:k]
                    rest = " ".join(planned[k:]).split(" ")
                    first = planned[k].split(" ")[:-1]  # at least one word fewer in the overflowing line
                    planned = [" ".join(first)] + wrap(rest[len(first):], factor)
                    if _pass == 2:
                        done_lines += self._build_lines(st, planned, bias, scale, cal)
                built += done_lines

            # place lines
            lines: list[Line] = []
            box_w = max_width or max((max((s[:, 0].max() for s in st_), default=0) for _, st_ in built), default=0)
            top = 1.05 * font_size
            for i, (t, strokes) in enumerate(built):
                base_y = top + i * lh
                if strokes:
                    pts = np.vstack(strokes)
                    # baseline: ink median + ~0.4 "body" (robust against many ascenders/descenders)
                    bl = float(np.median(pts[:, 1])) + BASELINE_K * BODY_PER_FS * font_size
                    w = float(pts[:, 0].max())
                    sx = 1.0
                    if max_width and w > max_width:  # last resort: compress slightly
                        sx = max_width / w
                        warnings.append(f"Line '{t[:30]}' compressed horizontally by {round((1 - sx) * 100)}% to fit max_width")
                    dx = {"center": (box_w - w * sx) / 2, "right": box_w - w * sx}.get(align, 0.0)
                    moved = []
                    for s in strokes:
                        s = s.copy()
                        s[:, 0] = s[:, 0] * sx + dx
                        s[:, 1] += base_y - bl
                        moved.append(s)
                    a = np.vstack(moved)
                    lines.append(Line(t, moved, base_y, (float(a[:, 0].min()), float(a[:, 1].min()), float(a[:, 0].max()), float(a[:, 1].max()))))
                else:
                    lines.append(Line(t, [], base_y, (0, base_y, 0, base_y)))
            height = top + (len(built) - 1) * lh + 0.55 * font_size
            if lines and any(l.strokes for l in lines):
                height = max(height, max(l.bbox[3] for l in lines if l.strokes) + 2)
            lay = Layout(uuid.uuid4().hex[:10], text, st.id, font_size, lines, float(box_w), float(height), lh, seed, warnings)
            self.cache[lay.id] = lay
            while len(self.cache) > 300:
                self.cache.popitem(last=False)
            return lay

    def get_layout(self, lid: str) -> Layout:
        if lid not in self.cache:
            raise ValueError(f"layout_id '{lid}' unknown (expired?). Please measure again.")
        return self.cache[lid]


# ---------------------------------------------------------------------- Rendering
def path_d(strokes: list[np.ndarray], dx=0.0, dy=0.0) -> str:
    """Smooth SVG path: quadratic curves through the midpoints."""
    parts = []
    f = lambda v: f"{v:.1f}".rstrip("0").rstrip(".")
    for s in strokes:
        s = s[:, :2] + (dx, dy)
        if len(s) == 1:
            x, y = s[0]
            parts.append(f"M{f(x)} {f(y)}l0.01 0")
            continue
        if len(s) == 2:
            parts.append(f"M{f(s[0,0])} {f(s[0,1])}L{f(s[1,0])} {f(s[1,1])}")
            continue
        p = [f"M{f(s[0,0])} {f(s[0,1])}"]
        for i in range(1, len(s) - 1):
            mx, my = (s[i] + s[i + 1]) / 2
            p.append(f"Q{f(s[i,0])} {f(s[i,1])} {f(mx)} {f(my)}")
        p.append(f"L{f(s[-1,0])} {f(s[-1,1])}")
        parts.append("".join(p))
    return "".join(parts)


def layout_svg_group(lay: Layout, x=0.0, y=0.0, color="#1b1b2f", stroke_width=None, rotate=0.0, opacity=1.0) -> str:
    sw = stroke_width or max(1.0, lay.font_size * 0.055)
    d = "".join(path_d(l.strokes) for l in lay.lines)
    tr = f"translate({x:.1f} {y:.1f})" + (f" rotate({rotate:.1f})" if rotate else "")
    op = f' opacity="{opacity}"' if opacity != 1 else ""
    return (f'<g transform="{tr}"{op}><path d="{d}" fill="none" stroke="{color}" stroke-width="{sw:.2f}" '
            f'stroke-linecap="round" stroke-linejoin="round"/></g>')


def background_svg(kind: str, w: float, h: float, spacing: float, first_baseline: float, color: str | None = None) -> str:
    if kind in (None, "", "none", "transparent"):
        return ""
    if kind == "white":
        return f'<rect width="{w}" height="{h}" fill="#ffffff"/>'
    paper = '<rect width="{}" height="{}" fill="#fffdf8"/>'.format(w, h)
    if kind == "paper":
        return paper
    c = color or "#c9d6e8"
    out = [paper]
    if kind == "lined":
        yy = first_baseline
        while yy < h:
            out.append(f'<line x1="0" y1="{yy:.1f}" x2="{w}" y2="{yy:.1f}" stroke="{c}" stroke-width="1"/>')
            yy += spacing
    elif kind in ("grid", "dots"):
        g = spacing / 2
        y0 = first_baseline % g
        if kind == "grid":
            xx = 0.0
            while xx < w:
                out.append(f'<line x1="{xx:.1f}" y1="0" x2="{xx:.1f}" y2="{h}" stroke="{c}" stroke-width="0.8"/>'); xx += g
            yy = y0
            while yy < h:
                out.append(f'<line x1="0" y1="{yy:.1f}" x2="{w}" y2="{yy:.1f}" stroke="{c}" stroke-width="0.8"/>'); yy += g
        else:
            yy = y0
            while yy < h:
                xx = 0.0
                while xx < w:
                    out.append(f'<circle cx="{xx:.1f}" cy="{yy:.1f}" r="1.1" fill="{c}"/>'); xx += g
                yy += g
    else:
        raise ValueError(f"Unknown background '{kind}' (none, white, paper, lined, grid, dots)")
    return "".join(out)


def fix_colors(svg: str) -> str:
    """#rrggbbaa (not supported by cairosvg) -> #rrggbb + *-opacity."""
    import re

    def rep(m):
        attr, rgb, aa = m.group(1), m.group(2), m.group(3)
        return f'{attr}="#{rgb}" {attr}-opacity="{int(aa, 16) / 255:.3f}"'
    return re.sub(r'\b(fill|stroke)="#([0-9a-fA-F]{6})([0-9a-fA-F]{2})"', rep, svg)


def svg_doc(w: float, h: float, body: str) -> str:
    body = fix_colors(body)
    return (f'<svg xmlns="http://www.w3.org/2000/svg" width="{w:.0f}" height="{h:.0f}" '
            f'viewBox="0 0 {w:.1f} {h:.1f}">{body}</svg>')


PUBLIC_BASE_URL = os.environ.get("HANDWRITING_PUBLIC_URL", "").rstrip("/")
KEEP_DAYS = float(os.environ.get("HANDWRITING_KEEP_DAYS", "7"))


def file_stem(name: str | None, allowed: str = "-_") -> str:
    """File name; when running as a public server, always with an unguessable random part."""
    stem = name or time.strftime("hs-%Y%m%d-%H%M%S")
    stem = "".join(ch for ch in stem if ch.isalnum() or ch in allowed).strip() or "handwriting"
    if PUBLIC_BASE_URL:
        stem = f"{stem}-{uuid.uuid4().hex[:20]}"
    elif not name:
        stem += "-" + uuid.uuid4().hex[:4]
    return stem


def public_urls(files: dict) -> dict:
    """Paths -> download links (only if HANDWRITING_PUBLIC_URL is set)."""
    if not PUBLIC_BASE_URL:
        return {}
    return {k: f"{PUBLIC_BASE_URL}/f/{Path(v).name}" for k, v in files.items()}


def cleanup_old_files():
    if not PUBLIC_BASE_URL:
        return
    limit = time.time() - KEEP_DAYS * 86400
    for d in (OUT, OUT.parent / "goodnotes"):
        if d.exists():
            for f in d.iterdir():
                try:
                    if f.is_file() and f.stat().st_mtime < limit:
                        f.unlink()
                except OSError:
                    pass


def export(svg: str, formats: list[str], name: str | None, png_scale: float = 2.0) -> dict:
    import cairosvg
    OUT.mkdir(parents=True, exist_ok=True)
    cleanup_old_files()
    stem = file_stem(name)
    files = {}
    for fmt in formats:
        p = OUT / f"{stem}.{fmt}"
        if fmt == "svg":
            p.write_text(svg)
        elif fmt == "png":
            cairosvg.svg2png(bytestring=svg.encode(), write_to=str(p), scale=png_scale)
        elif fmt == "pdf":
            cairosvg.svg2pdf(bytestring=svg.encode(), write_to=str(p))
        else:
            raise ValueError(f"Unknown format '{fmt}' (png, svg, pdf)")
        files[fmt] = str(p)
    return files


def preview_png(svg: str, max_w: int = 1400) -> bytes:
    """Preview with a light background (so transparent output is visible)."""
    import re

    import cairosvg
    m = re.search(r'width="([\d.]+)"', svg)
    w = float(m.group(1)) if m else 1000
    scale = min(1.5, max_w / max(w, 1))
    return cairosvg.svg2png(bytestring=svg.encode(), scale=scale, background_color="#fbfaf7")


ENGINE: Engine | None = None


def engine() -> Engine:
    global ENGINE
    if ENGINE is None:
        ENGINE = Engine()
    return ENGINE
