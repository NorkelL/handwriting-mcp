"""Step 3 of the notebook route: review the candidate segments (by a person or by an AI with image input).

Goodnotes' handwriting recognition is wrong surprisingly often (in testing ~40 % of the automatically kept
segments still had errors: wrong words, swapped word order, words from other lines). Training on that would
teach the model wrong letter shapes. So every candidate is checked against an image of its strokes.

    .venv/bin/python scripts/notebook_review.py sheet  <name> <k>   -> out/review/<name>_<k>.png (20 segments)
    .venv/bin/python scripts/notebook_review.py status <name>       -> progress
    .venv/bin/python scripts/notebook_review.py apply  <name>       -> data/notebook_segments/<name>.json

Each sheet shows numbered segments: "[index] recognized text" in red above the handwriting in black.
Corrections go into data/notebook_units/<name>.review.json:

    {"reviewed_upto": 40,                    # segments 0..39 have been checked (exclusive upper bound)
     "fix": {"3": "corrected text",          # the strokes show something else -> exact text as written
             "7": null}}                     # unusable (illegible, crossed out, cut off, formula, drawing) -> drop

Segments below reviewed_upto that are not listed in "fix" count as correct. Segments at or above reviewed_upto
are not used. Rules: the corrected text must match the strokes exactly, character by character, including
punctuation and capitalization; when in doubt, drop the segment (null) -- less but clean data is better.
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from handwriting.alphabet import Alphabet  # noqa: E402
from handwriting.engine import svg_doc  # noqa: E402

PER_SHEET = 20
OUT = ROOT / "out" / "review"


def esc(s):
    return s.replace("&", "&amp;").replace("<", "&lt;")


def _auto(name):
    f = ROOT / "data/notebook_segments" / f"{name}.auto.json"
    if not f.exists():
        sys.exit(f"{f} not found. Run scripts/notebook_candidates.py --name {name} first.")
    return json.loads(f.read_text())


def _review_file(name):
    return ROOT / "data/notebook_units" / f"{name}.review.json"


def sheet(name, k):
    A = _auto(name)
    n_sheets = (len(A) + PER_SHEET - 1) // PER_SHEET
    if not 0 <= k < n_sheets:
        sys.exit(f"sheet {k} does not exist ({n_sheets} sheets: 0..{n_sheets - 1})")
    body, y = [], 10
    for i in range(k * PER_SHEET, min(len(A), (k + 1) * PER_SHEET)):
        r = A[i]
        S = [np.array(s) for s in r["strokes"]]
        a = np.vstack(S); mn = a.min(0)
        sc = min(1.0, 70 / max(1, np.ptp(a[:, 1])))  # shrink very large writing
        d = "".join("M" + " L".join(f"{(p[0]-mn[0])*sc+10:.1f},{(p[1]-mn[1])*sc+y+20:.1f}" for p in s) for s in S)
        body.append(f'<text x="10" y="{y+13}" font-size="15" font-family="sans-serif" fill="#c0392b">[{i}] {esc(r["text"])}</text>'
                    f'<path d="{d}" fill="none" stroke="#222" stroke-width="1.2"/>')
        y += np.ptp(a[:, 1]) * sc + 36
    OUT.mkdir(parents=True, exist_ok=True)
    svg = svg_doc(1300, y, '<rect width="100%" height="100%" fill="#fff"/>' + "".join(body))
    import cairosvg
    png = OUT / f"{name}_{k}.png"
    cairosvg.svg2png(bytestring=svg.encode(), write_to=str(png))
    first, last = k * PER_SHEET, min(len(A), (k + 1) * PER_SHEET) - 1
    print(f"{name}: sheet {k} of 0..{n_sheets - 1}, segments {first}-{last} -> {png}")
    print(f"After checking it, set \"reviewed_upto\": {last + 1} in {_review_file(name).relative_to(ROOT)}")


def status(name):
    A = _auto(name)
    f = _review_file(name)
    R = json.loads(f.read_text()) if f.exists() else {"reviewed_upto": 0, "fix": {}}
    fix = R.get("fix", {})
    print(f"{name}: {len(A)} candidates, reviewed {R['reviewed_upto']} "
          f"({sum(v is not None for v in fix.values())} corrected, {sum(v is None for v in fix.values())} dropped), "
          f"{max(0, len(A) - R['reviewed_upto'])} left; next sheet: {R['reviewed_upto'] // PER_SHEET}")


def apply(name):
    A = _auto(name)
    f = _review_file(name)
    if not f.exists():
        sys.exit(f"{f} not found -- nothing reviewed yet.")
    R = json.loads(f.read_text())
    upto, fix = int(R["reviewed_upto"]), R.get("fix", {})
    alpha = set(Alphabet.extended().chars)
    out, bad = [], []
    for i, r in enumerate(A[:upto]):
        if str(i) in fix:
            if fix[str(i)] is None:
                continue
            r = dict(r, text=fix[str(i)])
        if set(r["text"]) - alpha:
            bad.append((i, r["text"]))
            continue
        out.append({"text": r["text"], "strokes": r["strokes"], "source": f"{name}:review:{i}"})
    (ROOT / "data/notebook_segments" / f"{name}.json").write_text(json.dumps(out, ensure_ascii=False))
    n_fix = sum(1 for v in fix.values() if v is not None)
    n_drop = sum(1 for v in fix.values() if v is None)
    print(f"{name}: {len(out)} segments ready for training ({n_fix} corrected, {n_drop} dropped), "
          f"{sum(len(r['text']) for r in out)} characters -> data/notebook_segments/{name}.json")
    for i, t in bad:
        print(f"  skipped [{i}] (characters the model cannot learn): {t!r}")


if __name__ == "__main__":
    if len(sys.argv) < 3 or sys.argv[1] not in ("sheet", "status", "apply"):
        sys.exit(__doc__)
    if sys.argv[1] == "sheet":
        sheet(sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 0)
    elif sys.argv[1] == "status":
        status(sys.argv[2])
    else:
        apply(sys.argv[2])
