"""End-to-end test of the MCP server, the same way an MCP client (Claude) talks to it.

    .venv/bin/python scripts/smoke_test.py                    # starts bin/handwriting-mcp (stdio)
    .venv/bin/python scripts/smoke_test.py --http URL         # running HTTP server, e.g. http://localhost:8770/mcp/<secret>

Calls list_styles, handwrite, measure_handwriting + compose and (if a template exists) goodnotes_write, and saves
the previews to out/smoke/. Exit code 0 = everything worked.
"""
import argparse
import asyncio
import base64
import json
import sys
import time
import urllib.request
from pathlib import Path

from mcp import ClientSession

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "out" / "smoke"


def _check(res):
    if getattr(res, "is_error", None) or getattr(res, "isError", None):
        raise RuntimeError(res.content[0].text if res.content else "tool error")


def _save_images(res, stem):
    for i, c in enumerate(res.content):
        if c.type == "image":
            OUT.mkdir(parents=True, exist_ok=True)
            (OUT / f"{stem}-{i}.png").write_bytes(base64.b64decode(c.data))


async def run(s: ClientSession, http: bool):
    await s.initialize()
    tools = [t.name for t in (await s.list_tools()).tools]
    print("tools:", ", ".join(tools))

    st = json.loads((await s.call_tool("list_styles", {})).content[0].text)
    own = [x["id"] for x in st["styles"] if x["model"] != "base"]
    print(f"default style: {st['default']} | own styles: {own or 'none yet (train first)'}")

    t = time.time()
    res = await s.call_tool("handwrite", {"text": "Hello! This is a handwriting test, 1 2 3.", "name": "smoke", "seed": 1})
    _check(res)
    m = json.loads(res.content[0].text)
    print(f"handwrite ({time.time() - t:.1f}s): style {m['style']}, lines {[l['text'] for l in m['lines']]}, "
          f"warnings {m['warnings']}")
    _save_images(res, "handwrite")
    if http:
        url = m["urls"]["png"]
        n = len(urllib.request.urlopen(url, timeout=30).read())
        print(f"  download {url.rsplit('/', 1)[-1]}: {n} bytes")

    res = await s.call_tool("measure_handwriting", {"text": "Shopping list", "font_size": 34, "seed": 2})
    mm = json.loads(res.content[0].text)
    items = [{"type": "text", "layout_id": mm["layout_id"], "x": 30, "y": 20},
             {"type": "underline", "x1": 30, "y1": 20 + mm["lines"][0]["baseline_y"] + 8,
              "x2": 30 + mm["lines"][0]["width"], "y2": 20 + mm["lines"][0]["baseline_y"] + 8, "color": "red"},
             {"type": "text", "text": "- milk\n- eggs\n- bread", "x": 40, "y": 90, "font_size": 26, "seed": 3},
             {"type": "ellipse", "cx": 320, "cy": 150, "rx": 90, "ry": 50, "color": "#2f5d8a"}]
    res = await s.call_tool("compose", {"width": 450, "height": 260, "items": items, "background": "dots", "name": "smoke-compose"})
    _check(res)
    print("compose: ok")
    _save_images(res, "compose")

    tpl = json.loads((await s.call_tool("goodnotes_templates", {})).content[0].text)["templates"]
    if tpl:
        res = await s.call_tool("goodnotes_write", {"text": "Smoke test\nThis page was written by the handwriting MCP.",
                                                    "name": "smoke", "seed": 4})
        _check(res)
        g = json.loads(res.content[0].text)
        print(f"goodnotes_write: template {g.get('template')}, {g.get('pages')} page(s)")
        _save_images(res, "goodnotes")
    else:
        print("goodnotes_write: skipped (no template in data/goodnotes_templates/ yet)")
    print(f"OK - previews in {OUT}")


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--http", help="URL of a running HTTP server (with /mcp/<secret> path)")
    a = ap.parse_args()
    if a.http:
        from mcp.client.streamable_http import streamable_http_client
        async with streamable_http_client(a.http) as (r, w, *_):
            async with ClientSession(r, w) as s:
                await run(s, True)
    else:
        from mcp.client.stdio import StdioServerParameters, stdio_client
        async with stdio_client(StdioServerParameters(command=str(ROOT / "bin/handwriting-mcp"))) as (r, w):
            async with ClientSession(r, w) as s:
                await run(s, False)


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except Exception as e:  # noqa: BLE001
        print("FAILED:", repr(e))
        sys.exit(1)
