"""Handwriting -> real Goodnotes strokes (.goodnotes), based on a template exported from Goodnotes."""
from __future__ import annotations

import io
import random
import re
import subprocess
import tempfile
import time
import uuid
import zlib
from pathlib import Path

import numpy as np

from .engine import OUT, ROOT, engine, file_stem, public_urls
from .goodnotes import GoodnotesFile, Stroke, page_to_svg, write_goodnotes
from .sketch import shape_geometry

TEMPLATES = ROOT / "data" / "goodnotes_templates"
GN_OUT = OUT.parent / "goodnotes"
GN_PER_PT = 11 / 6  # Goodnotes units per PDF point

NAMED = {"black": "#1b1b2f", "blue": "#1d4f91", "red": "#c0392b", "green": "#2e7d4f", "orange": "#e67e22",
         "purple": "#7d3c98", "gray": "#7f8c8d",
         "highlight-yellow": "#f9e15580", "highlight-green": "#5cff2980", "highlight-pink": "#ff7eb680"}


def rgba(color: str) -> tuple[float, float, float, float]:
    c = NAMED.get(color.lower(), color).lstrip("#")
    if len(c) == 3:
        c = "".join(ch * 2 for ch in c)
    if len(c) not in (6, 8) or re.search(r"[^0-9a-fA-F]", c):
        raise ValueError(f"Please specify color '{color}' as #rrggbb or #rrggbbaa")
    v = [int(c[i:i + 2], 16) / 255 for i in range(0, len(c), 2)]
    return (v[0], v[1], v[2], v[3] if len(v) == 4 else 1.0)


# ---------------------------------------------------------------------------- Templates

def list_templates() -> list[dict]:
    out = []
    for f in sorted(TEMPLATES.glob("*.goodnotes")):
        try:
            out.append(template_info(f))
        except Exception as e:  # noqa: BLE001
            out.append({"name": f.stem, "error": str(e)})
    return out


def resolve_template(name: str | None) -> Path:
    if name and Path(name).suffix == ".goodnotes" and Path(name).exists():
        return Path(name)
    avail = sorted(TEMPLATES.glob("*.goodnotes"))
    if not avail:
        raise ValueError("No Goodnotes template available. Please export a single-page note from Goodnotes "
                         "(with at least one stroke) and upload it or put it in data/goodnotes_templates/.")
    if not name:
        return avail[0]
    for f in avail:
        if f.stem == name:
            return f
    raise ValueError(f"Unknown template '{name}'. Available: {', '.join(f.stem for f in avail)}")


def _pdf_lines(pdf: bytes, pdf_w: float, pdf_h: float) -> list[float]:
    """Horizontal lines (y in Goodnotes units, from the top) from the content streams of the paper PDF."""
    ys = []
    for m in re.finditer(rb"stream\r?\n(.*?)endstream", pdf, re.S):
        s = m.group(1)
        try:
            s = zlib.decompress(s)
        except zlib.error:
            pass
        for a in re.finditer(rb"([-\d.]+)\s+([-\d.]+)\s+m\s+([-\d.]+)\s+([-\d.]+)\s+l", s):
            x1, y1, x2, y2 = map(float, a.groups())
            if abs(y1 - y2) < 0.01 and abs(x2 - x1) > 0.4 * pdf_w:
                ys.append((pdf_h - y1) * GN_PER_PT)
        for a in re.finditer(rb"([-\d.]+)\s+([-\d.]+)\s+([-\d.]+)\s+([-\d.]+)\s+re", s):  # thin rectangles as lines
            x, y, w, h = map(float, a.groups())
            if abs(h) < 1.5 and abs(w) > 0.4 * pdf_w:
                ys.append((pdf_h - y - h / 2) * GN_PER_PT)
    ys = sorted(set(round(y, 2) for y in ys))
    return ys


def template_info(path: Path) -> dict:
    g = GoodnotesFile(path)
    p = g.pages()[-1]
    info = {"name": Path(path).stem, "page_width": round(p.width, 1), "page_height": round(p.height, 1),
            "title": g.title(), "line_spacing": None, "first_line_y": None, "lines": []}
    # First choice: render the paper (1 px = 1 Goodnotes unit) and look for horizontal lines in the image.
    #    Robust against transformations in the PDF code (cm operators, margins etc.).
    try:
        im = _paper_png(Path(path), p.width, 1.0)
    except Exception:  # noqa: BLE001
        im = None
    if im is not None:
        gray = np.asarray(im.convert("L"), dtype=np.float32)
        bgv = float(np.median(gray))
        rows = ((bgv - gray) > 12).mean(axis=1) > 0.45
        cols = ((bgv - gray) > 12).mean(axis=0) > 0.45
        ys, start = [], None
        for i, r in enumerate(list(rows) + [False]):
            if r and start is None:
                start = i
            elif not r and start is not None:
                ys.append((start + i - 1) / 2 * p.height / gray.shape[0]); start = None
        if len(ys) >= 5:
            sp = float(np.median(np.diff(ys)))
            info.update(line_spacing=round(sp, 2), first_line_y=round(ys[0], 2), lines=[round(y, 1) for y in ys])
            info["grid"] = bool(cols.sum() >= 5)
            return info
    for n, c in g.files.items():
        if n.startswith("attachments/") and c[:4] == b"%PDF":
            mb = re.search(rb"/MediaBox\s*\[\s*([-\d.]+)\s+([-\d.]+)\s+([-\d.]+)\s+([-\d.]+)", c)
            if not mb:
                continue
            x0, y0, x1, y1 = map(float, mb.groups())
            ys = _pdf_lines(c, abs(x1 - x0), abs(y1 - y0))
            if len(ys) >= 5:
                d = np.diff(ys)
                sp = float(np.median(d))
                regular = [y for y in ys if y > 0]
                info.update(line_spacing=round(sp, 2), first_line_y=round(regular[0], 2), lines=[round(y, 1) for y in ys])
            break
    info["grid"] = bool(info["line_spacing"] and info["line_spacing"] < 34 and len(info["lines"]) > 60)
    return info


# ---------------------------------------------------------------------------- Layout -> strokes

def simplify(pts: np.ndarray, eps: float = 0.12) -> np.ndarray:
    """Douglas-Peucker (iterative). eps in Goodnotes units; 0.12 is invisible and saves ~60 % of points."""
    pts = np.asarray(pts, dtype=np.float64)[:, :2]
    if len(pts) < 3:
        return pts
    keep = np.zeros(len(pts), bool)
    keep[0] = keep[-1] = True
    stack = [(0, len(pts) - 1)]
    while stack:
        a, b = stack.pop()
        if b - a < 2:
            continue
        seg = pts[b] - pts[a]
        L = np.hypot(*seg)
        rel = pts[a + 1:b] - pts[a]
        d = np.abs(seg[0] * rel[:, 1] - seg[1] * rel[:, 0]) / L if L > 1e-9 else np.hypot(rel[:, 0], rel[:, 1])
        i = int(np.argmax(d))
        if d[i] > eps:
            m = a + 1 + i
            keep[m] = True
            stack += [(a, m), (m, b)]
    return pts[keep]


def _shift(strokes, dx, dy):
    return [s[:, :2] + (dx, dy) for s in strokes]


def flow_text(text: str, info: dict, style=None, font_size=None, margin=None, neatness=None, seed=None,
              snap_to_lines=True, align="left", start_y=None):
    """Flowing text across multiple pages. Returns (pages: list[list[polyline]], meta)."""
    W, H = info["page_width"], info["page_height"]
    L = info["line_spacing"] if (snap_to_lines and info.get("line_spacing")) else None
    fs = font_size or (L * 0.8 if L else 28.0)
    lh = L or 1.6 * fs
    m = margin if margin is not None else max(50.0, W * 0.07)
    lay = engine().layout(text, style, fs, W - 2 * m, align, lh, neatness, seed)
    if L:
        first = info["first_line_y"]
        top_limit = start_y if start_y is not None else max(m * 0.8, fs * 1.4)
        while first < top_limit:
            first += L
    else:
        first = (start_y if start_y is not None else m) + fs * 1.05
    per_page = max(1, int((H - m * 0.8 - first) // lh) + 1)
    pages: list[list[np.ndarray]] = []
    for i, line in enumerate(lay.lines):
        pg, k = divmod(i, per_page)
        while len(pages) <= pg:
            pages.append([])
        target = first + k * lh
        pages[pg] += _shift(line.strokes, m, target - line.baseline)
    meta = {"layout_id": lay.id, "seed": lay.seed, "font_size": round(fs, 1), "line_spacing": round(lh, 1),
            "margin": round(m, 1), "lines": len(lay.lines), "pages": len(pages), "warnings": lay.warnings}
    return pages, meta


def place_item_text(E, it: dict, rng: random.Random):
    if it.get("layout_id"):
        lay = E.get_layout(it["layout_id"])
    else:
        lay = E.layout(it["text"], it.get("style"), float(it.get("font_size", 28)), it.get("max_width"),
                       it.get("align", "left"), it.get("line_height"), it.get("neatness"),
                       it.get("seed", rng.randint(0, 2**31 - 1)))
    x, y = float(it.get("x", 0)), float(it.get("y", 0))
    ix0, iy0, ix1, iy1 = lay.ink_bbox()
    anchor = it.get("anchor", "top")
    if anchor == "baseline" and lay.lines:
        y -= lay.lines[0].baseline
    elif anchor == "center":
        x -= (ix0 + ix1) / 2
        y -= (iy0 + iy1) / 2
    return lay, x, y, (x + ix0, y + iy0, x + ix1, y + iy1)


# ---------------------------------------------------------------------------- Preview / thumbnail

def _paper_png(gfile: Path, page_w: float, scale: float) -> "Image.Image | None":  # noqa: F821
    from PIL import Image
    g = GoodnotesFile(gfile)
    pdf = next((c for n, c in g.files.items() if n.startswith("attachments/") and c[:4] == b"%PDF"), None)
    if pdf is None:
        return None
    with tempfile.TemporaryDirectory() as td:
        pf = Path(td) / "p.pdf"
        pf.write_bytes(pdf)
        px = int(page_w * scale)
        try:
            subprocess.run(["pdftoppm", "-png", "-singlefile", "-f", "1", "-l", "1", "-scale-to-x", str(px),
                            "-scale-to-y", "-1", str(pf), str(Path(td) / "o")], check=True, capture_output=True, timeout=30)
            return Image.open(Path(td) / "o.png").convert("RGB")
        except Exception:  # noqa: BLE001
            return None


def render_pages(gfile: Path, max_pages: int = 3, width_px: int = 900) -> list[bytes]:
    """Reads the written file back (real round trip) and renders pages including paper as PNG."""
    import cairosvg
    from PIL import Image
    g = GoodnotesFile(gfile)
    pages = g.pages()[:max_pages]
    out = []
    paper = _paper_png(gfile, pages[0].width, width_px / pages[0].width) if pages else None
    for p in pages:
        ink = cairosvg.svg2png(bytestring=page_to_svg(p, background=False).encode(), output_width=width_px)
        ink_im = Image.open(io.BytesIO(ink)).convert("RGBA")
        bg = (paper.copy() if paper is not None else Image.new("RGB", ink_im.size, "white")).resize(ink_im.size)
        bg.paste(ink_im, (0, 0), ink_im)
        buf = io.BytesIO()
        bg.save(buf, "PNG")
        out.append(buf.getvalue())
    return out


def _thumbnail(template: Path, pages_png: list[bytes]) -> bytes | None:
    from PIL import Image
    try:
        g = GoodnotesFile(template)
        old = Image.open(io.BytesIO(g.files["thumbnail.jpg"]))
        im = Image.open(io.BytesIO(pages_png[0])).convert("RGB")
        im = im.resize((old.width, int(im.height * old.width / im.width)))
        if im.height > old.height:
            im = im.crop((0, 0, old.width, old.height))
        canvas = Image.new("RGB", old.size, "white")
        canvas.paste(im, (0, 0))
        buf = io.BytesIO()
        canvas.save(buf, "JPEG", quality=85)
        return buf.getvalue()
    except Exception:  # noqa: BLE001
        return None


# ---------------------------------------------------------------------------- Main function

def build_goodnotes(text: str | None = None, items: list[dict] | None = None, template: str | None = None,
                    style: str | None = None, font_size: float | None = None, color: str = "black",
                    pen_width: float | None = None, neatness: float | None = None, margin: float | None = None,
                    snap_to_lines: bool = True, align: str = "left", title: str | None = None,
                    name: str | None = None, seed: int | None = None) -> dict:
    tpath = resolve_template(template)
    info = template_info(tpath)
    E = engine()
    rng = random.Random(seed)
    meta: dict = {"template": info["name"], "page_size": [info["page_width"], info["page_height"]]}
    pages: list[list[Stroke]] = []
    text_rgba = rgba(color)

    if text:
        polys, fm = flow_text(text, info, style, font_size, margin, neatness, seed, snap_to_lines, align)
        fs = fm["font_size"]
        w = pen_width or max(1.3, fs * 0.065)
        pages = [[Stroke([tuple(p) for p in simplify(s)], w, text_rgba) for s in pg] for pg in polys]
        meta.update(fm)
    if items:
        if not pages:
            pages = [[]]
        boxes = []
        for idx, it in enumerate(items):
            pg = int(it.get("page", 0))
            while len(pages) <= pg:
                pages.append([])
            col = rgba(it.get("color", color))
            if it.get("type", "text") == "text":
                lay, x, y, bb = place_item_text(E, it, rng)
                w = float(it.get("pen_width", pen_width or max(1.3, lay.font_size * 0.065)))
                for ln in lay.lines:
                    for s in ln.strokes:
                        pages[pg].append(Stroke([(px + x, py + y) for px, py in simplify(s)], w, col))
                boxes.append({"item": idx, "page": pg, "ink_bbox": [round(v, 1) for v in bb], "warnings": lay.warnings})
            else:
                polys, _ = shape_geometry(it, rng.randint(0, 2**31 - 1))
                w = float(it.get("width", pen_width or 2.0))
                for p in polys:
                    pages[pg].append(Stroke([tuple(q) for q in simplify(p)], w, col))
                boxes.append({"item": idx, "page": pg, "type": it.get("type")})
        meta["items"] = boxes
    if not pages:
        raise ValueError("Neither text nor items given")

    GN_OUT.mkdir(parents=True, exist_ok=True)
    stem = file_stem(name, "-_ ")
    out = GN_OUT / f"{stem}.goodnotes"
    write_goodnotes(tpath, pages, out, title=title or stem)
    previews = render_pages(out, max_pages=3)
    thumb = _thumbnail(tpath, previews)
    if thumb:  # rewrite file with matching thumbnail
        write_goodnotes(tpath, pages, out, title=title or stem, thumbnail=thumb)
        previews = render_pages(out, max_pages=3)
    meta["file"] = str(out)
    url = public_urls({"goodnotes": str(out)}).get("goodnotes")
    if url:
        meta["url"] = url
    meta["strokes"] = sum(len(p) for p in pages)
    return {"meta": meta, "previews": previews}
