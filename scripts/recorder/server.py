"""Recording server for handwriting training data (tablet + stylus in the browser, e.g. iPad + Apple Pencil).

Start:  .venv/bin/python scripts/recorder/server.py [--lang en|de] [--port 8765]
Then on the tablet (same Wi-Fi): http://<PC-IP>:8765
Saves each written line as JSON to data/recordings/.
The page /files lets you download generated files and upload Goodnotes templates and notebooks.
No authentication: only run it in a trusted local network and stop it when you are done.
"""
import argparse
import html
import json
import re
import socket
import sys
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import quote, unquote

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
PROMPTS = ROOT / "prompts/en.json"  # set by --lang
REC = ROOT / "data/recordings"
TPL = ROOT / "data/goodnotes_templates"
NB = ROOT / "data/notebooks"
DL_DIRS = [ROOT / "out/goodnotes", ROOT / "out/generated"]
HTML = Path(__file__).with_name("record.html")
SAFE = re.compile(r"^[a-z0-9_-]{1,40}$")
SAFE_FILE = re.compile(r"^[A-Za-z0-9_ .-]{1,120}\.(goodnotes|png|pdf|svg)$")


def done_ids() -> dict[str, int]:
    out: dict[str, int] = {}
    for f in REC.glob("*.json"):
        pid = f.name.split("__")[0]
        out[pid] = out.get(pid, 0) + 1
    return out


class H(BaseHTTPRequestHandler):
    def _send(self, code, body, ctype="application/json; charset=utf-8"):
        b = body if isinstance(body, bytes) else json.dumps(body, ensure_ascii=False).encode()
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(b)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(b)

    def do_GET(self):
        if self.path in ("/", "/index.html"):
            return self._send(200, HTML.read_bytes(), "text/html; charset=utf-8")
        if self.path == "/files":
            return self._send(200, files_page().encode(), "text/html; charset=utf-8")
        if self.path.startswith("/dl/"):
            name = unquote(self.path[4:])
            for d in DL_DIRS:
                f = d / name
                if SAFE_FILE.match(name) and f.is_file():
                    b = f.read_bytes()
                    self.send_response(200)
                    self.send_header("Content-Type", "application/octet-stream" if f.suffix == ".goodnotes"
                                     else {"png": "image/png", "pdf": "application/pdf", "svg": "image/svg+xml"}.get(f.suffix[1:], "application/octet-stream"))
                    self.send_header("Content-Disposition", f"attachment; filename=\"{f.name}\"")
                    self.send_header("Content-Length", str(len(b)))
                    self.end_headers()
                    self.wfile.write(b)
                    return
            return self._send(404, {"error": "not found"})
        if self.path == "/api/prompts":
            prompts = json.loads(PROMPTS.read_text())
            d = done_ids()
            for p in prompts:
                p["done"] = d.get(p["id"], 0)
            return self._send(200, prompts)
        self._send(404, {"error": "not found"})

    def do_POST(self):
        if self.path.startswith("/api/template"):
            return self._upload_template()
        if self.path != "/api/save":
            return self._send(404, {"error": "not found"})
        n = int(self.headers.get("Content-Length", 0))
        if n > 20_000_000:
            return self._send(413, {"error": "too large"})
        try:
            data = json.loads(self.rfile.read(n))
            pid = str(data["prompt_id"])
            assert SAFE.match(pid), "invalid id"
            assert isinstance(data["text"], str) and data["text"].strip(), "no text"
            assert isinstance(data["strokes"], list) and data["strokes"], "no strokes"
        except Exception as e:  # noqa: BLE001
            return self._send(400, {"error": str(e)})
        data["received"] = time.strftime("%Y-%m-%dT%H:%M:%S")
        REC.mkdir(parents=True, exist_ok=True)
        f = REC / f"{pid}__{int(time.time() * 1000)}.json"
        f.write_text(json.dumps(data, ensure_ascii=False))
        npts = sum(len(s) for s in data["strokes"])
        print(f"saved {f.name}: '{data['text']}' ({len(data['strokes'])} strokes, {npts} points)")
        self._send(200, {"ok": True, "file": f.name})

    def _upload_template(self):
        n = int(self.headers.get("Content-Length", 0))
        if not 0 < n < 500_000_000:
            return self._send(400, {"error": "file missing or too large"})
        name = re.sub(r"[^A-Za-z0-9_-]+", "-", unquote(self.headers.get("X-Name", "template"))).strip("-")[:40] or "template"
        data = self.rfile.read(n)
        try:
            from handwriting.goodnotes import GoodnotesFile
            g = GoodnotesFile(data)
            pages = g.pages()
            assert pages, "no page found"
            p = pages[-1]
            assert f"notes/{p.notes_id}" in g.files, ("the page has no strokes - please write something on the "
                                                      "page before exporting (it is removed automatically later)")
        except Exception as e:  # noqa: BLE001
            return self._send(400, {"error": f"Not a valid .goodnotes file: {e}"})
        target = NB if self.headers.get("X-Kind") == "notebook" else TPL
        target.mkdir(parents=True, exist_ok=True)
        (target / f"{name}.goodnotes").write_bytes(data)
        print(f"{'Notebook' if target is NB else 'Template'} saved: {name}.goodnotes ({len(pages)} page(s), {p.width:.0f}x{p.height:.0f})")
        self._send(200, {"ok": True, "name": name, "pages": len(pages), "size": [round(p.width), round(p.height)]})

    def log_message(self, fmt, *args):  # quieter
        pass


def files_page() -> str:
    rows = []
    for d in DL_DIRS:
        for f in sorted(d.glob("*"), key=lambda f: f.stat().st_mtime, reverse=True)[:60]:
            if f.suffix in (".goodnotes", ".png", ".pdf") and SAFE_FILE.match(f.name):
                kb = f.stat().st_size // 1024
                t = time.strftime("%d.%m. %H:%M", time.localtime(f.stat().st_mtime))
                rows.append((f.stat().st_mtime, f'<li><a href="/dl/{quote(f.name)}">{html.escape(f.name)}</a> <small>{kb} KB · {t}</small></li>'))
    rows.sort(reverse=True)
    tpls = ", ".join(html.escape(f.stem) for f in sorted(TPL.glob("*.goodnotes"))) or "none yet"
    nbs = ", ".join(html.escape(f.stem) for f in sorted(NB.glob("*.goodnotes"))) or "none yet"
    return f"""<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Handwriting files</title><style>body{{font:17px/1.5 -apple-system,system-ui,sans-serif;margin:0;padding:16px;background:#f6f4ef;color:#1b1b2f;max-width:900px}}
li{{margin:8px 0}} a{{color:#2f5d8a}} small{{color:#8a8578}} section{{background:#fff;border-radius:12px;padding:12px 18px;margin:14px 0;box-shadow:0 0 0 1px #e3ddcf}}
button,input{{font:inherit}} button{{padding:8px 14px;border-radius:8px;border:1px solid #2f5d8a;background:#2f5d8a;color:#fff}}</style></head><body>
<h2>Handwriting files</h2>
<section><b>Download</b> – on the iPad: tap a link → “Download” → open in Files → Share → Goodnotes.<ul>{''.join(r for _, r in rows) or '<li>nothing yet</li>'}</ul></section>
<section><b>Upload Goodnotes template</b><br><small>In Goodnotes, create a new notebook with the desired paper, scribble anything on the page,
then Share → Export → format “Goodnotes” → Save to Files. Select it here. Available: {tpls}</small><br><br>
<input type="text" id="n" placeholder="Name, e.g. a4-ruled" style="padding:6px 8px;border:1px solid #ccc;border-radius:6px">
<input type="file" id="f" accept=".goodnotes"> <button onclick="up()">Upload</button> <span id="r"></span></section>
<section><b>Upload notebook as training data</b><br><small>Whole notebooks with lots of running text (few formulas).
Goodnotes export as above. Available: {nbs}</small><br><br>
<input type="file" id="f2" accept=".goodnotes"> <button onclick="up2()">Upload</button> <span id="r2"></span></section>
<p><a href="/">← back to recording</a></p>
<script>async function up(){{const f=document.getElementById('f').files[0];if(!f)return;const r=document.getElementById('r');r.textContent='uploading …';
const res=await fetch('/api/template',{{method:'POST',headers:{{'X-Name':encodeURIComponent(document.getElementById('n').value||f.name.replace(/\\.goodnotes$/,''))}},body:await f.arrayBuffer()}});
const j=await res.json();r.textContent=res.ok?('✓ saved as '+j.name+' ('+j.size.join('×')+')'):('Error: '+j.error);}}
async function up2(){{const f=document.getElementById('f2').files[0];if(!f)return;const r=document.getElementById('r2');r.textContent='uploading … (large files take a while)';
const res=await fetch('/api/template',{{method:'POST',headers:{{'X-Kind':'notebook','X-Name':encodeURIComponent(f.name.replace(/\\.goodnotes$/,''))}},body:await f.arrayBuffer()}});
const j=await res.json();r.textContent=res.ok?('✓ '+j.name+': '+j.pages+' pages'):('Error: '+j.error);}}</script></body></html>"""


def lan_ip():
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect(("10.255.255.255", 9))
        return s.getsockname()[0]
    except OSError:
        return "127.0.0.1"
    finally:
        s.close()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--lang", default="en", help="prompt set: a file prompts/<lang>.json (en, de)")
    a = ap.parse_args()
    PROMPTS = ROOT / "prompts" / f"{a.lang}.json"
    if not PROMPTS.exists():
        sys.exit(f"No prompt file {PROMPTS}. Available: {', '.join(p.stem for p in (ROOT / 'prompts').glob('*.json'))}")
    print(f"Recording server running:  http://{lan_ip()}:{a.port}   (prompts: {a.lang}, Ctrl+C to stop)")
    ThreadingHTTPServer(("0.0.0.0", a.port), H).serve_forever()
