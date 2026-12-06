"""MCP server: text as realistic handwriting (neural network), plus hand-drawn shapes.

Start (stdio):   .venv/bin/python -m handwriting.server
Start (HTTP):    .venv/bin/python -m handwriting.server --http --port 8770
"""
from __future__ import annotations

import json
import random
import sys
from typing import Any

from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.utilities.types import Image

from .engine import (OUT, PUBLIC_BASE_URL, background_svg, engine, export, layout_svg_group, preview_png,
                     public_urls, svg_doc)
from .sketch import shape_svg

INSTRUCTIONS = """\
Generates text as realistic handwriting (neural network, every output is unique) and hand-drawn shapes.
Typical target: Goodnotes on an iPad. Default is a transparent background, PNG (2x) + SVG; PDF stays vector
in Goodnotes. goodnotes_write creates real, editable Goodnotes pen strokes.

Units: px. font_size works like a font size (lowercase letters ~ half the font_size tall). Default line spacing
1.6 x font_size. A Goodnotes A4 page is about 595 x 842 pt; use font_size 18-24 for readable notes there and
28-40 for images to paste in.

Workflow for graphics:
1. measure_handwriting for every text -> size (box/ink_bbox/lines) + layout_id.
2. Plan positions, then compose with layout_id items (exactly the same handwriting as measured) + shapes (rect,
   ellipse, arrow, line, underline, bracket, polyline) or custom SVG.
3. Look at the preview and fix issues (overlaps, margins).
For simple text use handwrite directly.

goodnotes_write: do NOT regenerate because of small cosmetic flaws. A wobbly letter, a messy word, a slightly
slanted line or uneven writing are normal (real handwriting) and often even wanted; the user fixes such things
in Goodnotes (real strokes: erase, move with the lasso). A page takes a long time to generate, so normally do ONE
run. Regenerate only for real errors: wrong/missing text, text outside the page, overlaps, wrong template/size,
or when the user explicitly asks for it. Mention small flaws at most, don't "improve" them yourself.
(This does not apply to PNG/SVG/compose: there the image is the final result.)

Styles: list_styles / preview_styles. Without a style argument the default style is used (usually the user's own
handwriting, see list_styles). Base styles 0-12 know no umlauts/ß/capital Q/X/Z (they get replaced, see warnings);
"<style>@<model>" (e.g. "7@my-model") gives them the extended alphabet of a fine-tuned model.
Same seed + same parameters = same result.
"""

mcp = MCPServer("handwriting", instructions=INSTRUCTIONS)


def _result(meta: dict, svg: str, preview: bool, return_svg: bool):
    if PUBLIC_BASE_URL and "files" in meta:
        meta["urls"] = public_urls(meta["files"])  # download links for claude.ai / iPad
        meta.pop("files")
    if return_svg:
        meta["svg"] = svg
    out: list[Any] = [json.dumps(meta, ensure_ascii=False, indent=1)]
    if preview:
        out.append(Image(data=preview_png(svg), format="png"))
    return out


@mcp.tool()
def list_styles() -> str:
    """Lists the available handwriting styles (id, description, model, supported special characters)."""
    E = engine()
    rows = []
    for s in E.styles.values():
        _, alpha = E.model(s.model)
        extra = "".join(c for c in "ÄÖÜäöüßQXZ€%&+=/@" if c in alpha.index)
        rows.append({"id": s.id, "description": s.label, "model": s.model, "special_chars": extra or "no umlauts/ß/Q/X/Z"})
    return json.dumps({"styles": rows, "default": engine().default_style(), "output_dir": str(OUT)}, ensure_ascii=False, indent=1)


@mcp.tool()
def preview_styles(text: str = "Hello, this is my handwriting.", styles: list[str] | None = None,
                   font_size: float = 26, neatness: float | None = None):
    """Renders the same text in several styles below each other (to pick one). Returns a preview image."""
    E = engine()
    ids = styles or list(E.styles)
    body, y, W = [], 10.0, 0.0
    for sid in ids:
        lay = E.layout(text, style=sid, font_size=font_size, neatness=neatness, seed=7)
        body.append(f'<text x="8" y="{y + 14:.0f}" font-family="sans-serif" font-size="12" fill="#999">style {sid}</text>')
        body.append(layout_svg_group(lay, 70, y))
        W = max(W, lay.width + 90)
        y += lay.height + 14
    svg = svg_doc(W, y + 6, "".join(body))
    return [json.dumps({"styles": ids}), Image(data=preview_png(svg), format="png")]


@mcp.tool()
def measure_handwriting(text: str, style: str | None = None, font_size: float = 32, max_width: float | None = None,
                        align: str = "left", line_height: float | None = None, neatness: float | None = None,
                        seed: int | None = None) -> str:
    """Generates the handwriting (no file) and returns its measurements: box (width/height), ink_bbox, per line
    baseline_y/x0/x1/width, plus a layout_id. Reuse the layout_id in compose to place exactly this handwriting.
    All coordinates are relative to the top-left corner of the text box.

    max_width: automatic line wrapping (px). Without max_width: one line per paragraph (\\n).
    neatness: 0 = scribbly/varied, 0.75 = natural, 1.5 = very legible, 2+ = very neat.
    Default: 1.5 for fine-tuned (own) styles, 0.75 for the base styles 0-12.
    """
    lay = engine().layout(text, style, font_size, max_width, align, line_height, neatness, seed)
    return json.dumps(lay.metrics(), ensure_ascii=False, indent=1)


@mcp.tool()
def handwrite(text: str, style: str | None = None, font_size: float = 32, max_width: float | None = None,
              align: str = "left", line_height: float | None = None, neatness: float | None = None,
              color: str = "#1b1b2f", stroke_width: float | None = None, background: str = "none",
              padding: float = 12, formats: list[str] | None = None, name: str | None = None,
              seed: int | None = None, preview: bool = True, return_svg: bool = False):
    """Writes text as handwriting and saves it as file(s). Returns paths, measurements and a preview.

    background: none (transparent, default) | white | paper | lined (lines on the baselines) | grid | dots
    formats: list of png, svg, pdf (default: png + svg). PNG is saved at 2x resolution.
    color: any SVG color, also #rrggbbaa. stroke_width: default ~ font_size * 0.055.
    return_svg: also return the SVG source (e.g. to embed it in your own SVG/HTML).
    """
    lay = engine().layout(text, style, font_size, max_width, align, line_height, neatness, seed)
    W, H = lay.width + 2 * padding, lay.height + 2 * padding
    bg = background_svg(background, W, H, lay.line_height, padding + (lay.lines[0].baseline if lay.lines else 0))
    svg = svg_doc(W, H, bg + layout_svg_group(lay, padding, padding, color, stroke_width))
    files = export(svg, formats or ["png", "svg"], name)
    meta = {"files": files, "width": round(W, 1), "height": round(H, 1), **lay.metrics()}
    return _result(meta, svg, preview, return_svg)


@mcp.tool()
def compose(width: float, height: float, items: list[dict], background: str = "none",
            background_spacing: float | None = None, formats: list[str] | None = None, name: str | None = None,
            preview: bool = True, return_svg: bool = False, seed: int | None = None):
    """Builds a graphic/page from handwritten texts, hand-drawn shapes and custom SVG.

    items (in drawing order), coordinates in px on the page:
    - Text: {"type":"text", "text":"...", "x":..,"y":.., optional style, font_size, max_width, align,
      line_height, neatness, seed, color, stroke_width, rotate (degrees), anchor}
      or {"type":"text", "layout_id":"<from measure_handwriting>", "x":..,"y":.., color, ...}
      anchor: "top" (x,y = top-left corner of the text box, default) | "baseline" (y = baseline of line 1)
              | "center" (x,y = center of the ink)
    - Shapes: {"type":"line"|"arrow"|"underline", "x1","y1","x2","y2", head_start?, double? (underline)}
              {"type":"rect", "x","y","w","h", fill?}   {"type":"ellipse", "cx","cy","rx","ry", fill?}
              {"type":"polyline", "points":[[x,y],...]}  {"type":"bracket", "x","y1","y2", side:"left"|"right", depth}
      common: color, width (stroke width, default 2), rough (0 = straight, 1 = normal, 2 = very shaky)
    - Custom SVG: {"type":"svg", "svg":"<circle .../>"} (inserted unchanged)

    background as in handwrite; background_spacing = line spacing for lined/grid/dots (default 40).
    Returns: files, bounding boxes of every item (to check for overlaps) and a preview.
    """
    E = engine()
    rng = random.Random(seed)
    body, boxes = [], []
    first_baseline = None
    for idx, it in enumerate(items):
        t = it.get("type", "text")
        if t == "text":
            if it.get("layout_id"):
                lay = E.get_layout(it["layout_id"])
            else:
                lay = E.layout(it["text"], it.get("style"), float(it.get("font_size", 32)), it.get("max_width"),
                               it.get("align", "left"), it.get("line_height"), it.get("neatness"),
                               it.get("seed", rng.randint(0, 2**31 - 1)))
            x, y = float(it.get("x", 0)), float(it.get("y", 0))
            anchor = it.get("anchor", "top")
            ix0, iy0, ix1, iy1 = lay.ink_bbox()
            if anchor == "baseline" and lay.lines:
                y -= lay.lines[0].baseline
            elif anchor == "center":
                x -= (ix0 + ix1) / 2
                y -= (iy0 + iy1) / 2
            body.append(layout_svg_group(lay, x, y, it.get("color", "#1b1b2f"), it.get("stroke_width"),
                                         float(it.get("rotate", 0))))
            if first_baseline is None and lay.lines:
                first_baseline = y + lay.lines[0].baseline
            boxes.append({"item": idx, "type": "text", "layout_id": lay.id,
                          "ink_bbox": [round(v, 1) for v in (x + ix0, y + iy0, x + ix1, y + iy1)],
                          "lines": [l.text for l in lay.lines], "warnings": lay.warnings})
        elif t == "svg":
            body.append(str(it["svg"]))
            boxes.append({"item": idx, "type": "svg"})
        else:
            body.append(shape_svg(it, rng.randint(0, 2**31 - 1)))
            boxes.append({"item": idx, "type": t})
    sp = background_spacing or 40.0
    bg = background_svg(background, width, height, sp, first_baseline if first_baseline is not None else sp)
    svg = svg_doc(width, height, bg + "".join(body))
    files = export(svg, formats or ["png", "svg"], name)
    return _result({"files": files, "width": width, "height": height, "items": boxes}, svg, preview, return_svg)


@mcp.tool()
def goodnotes_templates() -> str:
    """Lists the Goodnotes templates (paper) with page size, line spacing and first line
    (all in Goodnotes units; A4 = 1091 x 1543, 1 PDF point = 11/6 units)."""
    from .gn_export import list_templates
    rows = list_templates()
    for r in rows:
        r.pop("lines", None)
    return json.dumps({"templates": rows, "hint": "New templates: files page of the recording server (/files) or "
                       "data/goodnotes_templates/"}, ensure_ascii=False, indent=1)


@mcp.tool()
def goodnotes_write(text: str | None = None, items: list[dict] | None = None, template: str | None = None,
                    style: str | None = None, font_size: float | None = None, color: str = "black",
                    pen_width: float | None = None, neatness: float | None = None, margin: float | None = None,
                    snap_to_lines: bool = True, align: str = "left", title: str | None = None,
                    name: str | None = None, seed: int | None = None, preview: bool = True):
    """Creates a .goodnotes file with REAL pen strokes (in Goodnotes they can be erased, recolored and moved
    with the lasso). Paper/page size come from a template (goodnotes_templates).

    text: running text; placed on the template's lines (snap_to_lines) and spread over several pages.
          font_size default = 0.8 x line spacing. Empty lines = paragraphs.
    items: free layout as in compose, coordinates in Goodnotes units of the page, plus "page" (0-based).
           Text items: text|layout_id, x, y, anchor, font_size, style, color, pen_width ...
           Shapes: line, arrow, underline, rect, ellipse, polyline, bracket (fill is ignored).
           Highlighter: e.g. {"type":"underline", ..., "color":"highlight-yellow", "width":22} BEFORE the text.
    text and items can be combined (items land on the same pages above the running text).
    color: name (black, blue, red, green, orange, purple, gray, highlight-yellow/-green/-pink) or #rrggbb[aa].
    Returns: file path (or URL in HTTP mode) + preview of the first pages (read back from the written file).
    Small flaws in the preview are fine (the user fixes them in Goodnotes): don't regenerate, only for real
    errors (wrong/missing text, text outside the page, overlaps).
    On the iPad: download the file (URL, or the files page of the recording server http://<PC>:8765/files)
    and open it in Goodnotes.
    """
    from .gn_export import build_goodnotes
    res = build_goodnotes(text, items, template, style, font_size, color, pen_width, neatness, margin,
                          snap_to_lines, align, title, name, seed)
    res["meta"]["note"] = ("Done. Small flaws (single letters, slightly slanted lines) are intended or get fixed by "
                           "the user in Goodnotes: do NOT regenerate, only for real errors (wrong/missing text, "
                           "outside the page, overlaps).")
    out: list[Any] = [json.dumps(res["meta"], ensure_ascii=False, indent=1)]
    if preview:
        out += [Image(data=p, format="png") for p in res["previews"]]
    return out


def _register_http_routes():
    from pathlib import Path

    from starlette.responses import FileResponse, JSONResponse, PlainTextResponse

    dirs = [OUT, OUT.parent / "goodnotes"]
    media = {".png": "image/png", ".svg": "image/svg+xml", ".pdf": "application/pdf",
             ".goodnotes": "application/octet-stream"}

    @mcp.custom_route("/health", methods=["GET"], include_in_schema=False)
    async def health(request):
        return JSONResponse({"status": "ok"})

    @mcp.custom_route("/f/{name}", methods=["GET"], include_in_schema=False)
    async def download(request):
        name = request.path_params["name"]
        if "/" in name or "\\" in name or name.startswith("."):
            return PlainTextResponse("not found", status_code=404)
        for d in dirs:
            f = Path(d) / name
            if f.is_file():
                return FileResponse(f, media_type=media.get(f.suffix, "application/octet-stream"),
                                    filename=f.name, content_disposition_type="attachment" if f.suffix in (".goodnotes", ".pdf") else "inline")
        return PlainTextResponse("not found", status_code=404)


def main():
    import os
    if "--http" in sys.argv:
        port = int(sys.argv[sys.argv.index("--port") + 1]) if "--port" in sys.argv else 8770
        secret = os.environ.get("HANDWRITING_MCP_SECRET", "")
        path = f"/mcp/{secret}" if secret else "/mcp"
        _register_http_routes()
        print(f"Handwriting MCP (HTTP) on port {port}, path {'/mcp/<secret>' if secret else '/mcp'}", flush=True)
        engine()  # load models/styles at startup, not on the first request
        mcp.run("streamable-http", host="0.0.0.0", port=port, streamable_http_path=path, stateless_http=True)
    else:
        mcp.run()


if __name__ == "__main__":
    main()
