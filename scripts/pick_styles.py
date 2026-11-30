"""Pick your default style after training.

A "style" is one line of your own handwriting that primes the model (it imitates that line's look). Different
lines give noticeably different results, so try several and keep the clearest.

    .venv/bin/python scripts/pick_styles.py grid <model> [n]                    -> out/styles_<model>.png
    .venv/bin/python scripts/pick_styles.py save <model> <id> <name> [--default] -> data/styles/<name>.npz

grid renders the same test sentences with n candidate lines (numbered [id]). save stores candidate <id> as a
style; --default makes it the default style of the MCP server (data/config.json).
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from handwriting.dataset import load_notebook_segments, load_recordings  # noqa: E402
from handwriting.engine import Engine, Style, layout_svg_group, svg_doc  # noqa: E402

TESTS = ["Hello! This is a perfectly normal sentence.", "Quiz: 12 boxes, Zoe & Max (50%), Grüße aus Köln."]


def candidates():
    data = load_recordings(ROOT / "data/recordings") + load_notebook_segments(ROOT / "data/notebook_segments")
    c = [d for d in data if 20 <= len(d["text"]) <= 38 and len(d["offsets"]) < 950]
    c.sort(key=lambda d: (d["file"], d["text"]))
    return c


def main():
    if len(sys.argv) < 3 or sys.argv[1] not in ("grid", "save"):
        sys.exit(__doc__)
    cmd, model = sys.argv[1], sys.argv[2]
    if not (ROOT / "models" / f"{model}.pt").exists():
        sys.exit(f"models/{model}.pt not found")
    C = candidates()
    if not C:
        sys.exit("No candidate lines (20-38 characters) in data/recordings or data/notebook_segments.")
    if cmd == "save":
        k, name = int(sys.argv[3]), sys.argv[4]
        d = C[k]
        (ROOT / "data/styles").mkdir(parents=True, exist_ok=True)
        np.savez(ROOT / f"data/styles/{name}.npz", strokes=d["offsets"], text=d["text"], model=model,
                 label=f"own handwriting ({model}), prime: '{d['text']}'")
        print(f"saved style '{name}' (prime {d['text']!r})")
        if "--default" in sys.argv:
            cfg = ROOT / "data/config.json"
            c = json.loads(cfg.read_text()) if cfg.exists() else {}
            c["default_style"] = name
            cfg.write_text(json.dumps(c, indent=1))
            print(f"default style is now '{name}' (data/config.json). Restart the MCP server to apply.")
        return
    n = int(sys.argv[3]) if len(sys.argv) > 3 else 16
    rng = np.random.default_rng(0)
    idx = sorted(rng.choice(len(C), size=min(n, len(C)), replace=False))
    E = Engine()
    body, y = [], 10.0
    for k in idx:
        d = C[k]
        sid = f"cand{k}"
        E.styles[sid] = Style(sid, model, d["offsets"], d["text"], "candidate")
        txt = d["text"].replace("&", "&amp;").replace("<", "&lt;")
        body.append(f'<text x="8" y="{y + 14:.0f}" font-family="sans-serif" font-size="13" fill="#c0392b">[{k}] {txt}</text>')
        y += 20
        for seed, t in enumerate(TESTS, 1):
            torch.manual_seed(seed)
            lay = E.layout(t, style=sid, font_size=26, seed=seed)
            body.append(layout_svg_group(lay, 20, y))
            y += lay.height + 2
        y += 12
    out = ROOT / "out" / f"styles_{model}.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    import cairosvg
    cairosvg.svg2png(bytestring=svg_doc(1100, y, '<rect width="100%" height="100%" fill="#fff"/>' + "".join(body)).encode(),
                     write_to=str(out))
    print(f"{len(idx)} of {len(C)} candidates -> {out}")
    print(f"Then: scripts/pick_styles.py save {model} <id> <name> --default")


if __name__ == "__main__":
    main()
