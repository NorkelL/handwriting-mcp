"""Step 1 of the notebook route: read Goodnotes' own handwriting recognition from a .goodnotes notebook.

    .venv/bin/python scripts/notebook_extract.py data/notebooks/Biology.goodnotes [more.goodnotes ...]

Goodnotes stores, per recognized word, the recognized text candidates plus the pen points of that word in
search/<id> files inside the .goodnotes zip. This writes data/notebook_units/<name>.json with one entry per
recognized unit (word, space or line break): {"c3": [candidates], "c5": [candidates], "points": [[[x, y], ...]]}.

Requirements: the notebook must be handwritten with the Apple Pencil (not imported PDFs), and Goodnotes must have
indexed the handwriting (Settings -> Handwriting recognition / search on; open the notebook once and wait).
The recognition is often wrong (~40 % of segments had errors in testing) -- that is why step 3 (review) exists.
"""
import json
import re
import struct
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from handwriting.goodnotes import GoodnotesFile, get, get_msg, pb_parse  # noqa: E402

# search/ files whose name is a UUID version 5 hold text of imported PDFs, not handwriting
UUID_V5 = re.compile(r"^[0-9A-Fa-f]{8}-[0-9A-Fa-f]{4}-5[0-9A-Fa-f]{3}-")


def _floats(b):
    return list(struct.unpack(f"<{len(b) // 4}f", b))


def parse_search(b: bytes) -> list[dict]:
    """One search/<id> file -> units (field 6) with candidates (3, 5), scores (4, 6) and stroke points (7)."""
    units = []
    for f in pb_parse(b):
        if f.n != 6 or f.wt != 2:
            continue
        u = pb_parse(f.v)
        c3 = [x.v.decode() for x in u if x.n == 3 and x.wt == 2]
        c5 = [x.v.decode() for x in u if x.n == 5 and x.wt == 2]
        s4 = _floats(get(u, 4).v) if get(u, 4) else []
        s6 = _floats(get(u, 6).v) if get(u, 6) else []
        points = []
        for x in u:
            if x.n == 7 and x.wt == 2:
                pts = []
                for q in pb_parse(x.v):
                    if q.n == 4 and q.wt == 2:
                        qq = pb_parse(q.v)
                        pts.append([round(struct.unpack("<f", get(qq, 1).v)[0], 2),
                                    round(struct.unpack("<f", get(qq, 2).v)[0], 2)])
                if pts:
                    points.append(pts)
        units.append({"c3": c3, "s4": s4, "c5": c5, "s6": s6, "points": points})
    return units


def extract(path: Path) -> Path:
    g = GoodnotesFile(str(path))
    units, n_files, n_skipped = [], 0, 0
    for name, b in sorted(g.files.items()):
        if not name.startswith("search/") or not b or UUID_V5.match(name.split("/", 1)[1]):
            continue
        try:
            us = parse_search(b)
        except Exception:  # noqa: BLE001  (other record types Goodnotes stores in search/, no handwriting)
            n_skipped += 1
            continue
        n_files += 1
        for u in us:
            u["file"] = name
        units += us
    words = [u for u in units if u["points"] and u["c3"] and u["c3"][0].strip()]
    if not words:
        sys.exit(f"{path.name}: no recognized handwriting found. Make sure Goodnotes handwriting recognition is "
                 "enabled and has indexed this notebook (search for a handwritten word in Goodnotes; if it is "
                 "found, export again).")
    out = ROOT / "data/notebook_units" / f"{path.stem}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(units, ensure_ascii=False))
    print(f"{path.name}: {len(words)} recognized words in {n_files} search files ({n_skipped} non-handwriting files "
          f"skipped) -> {out.relative_to(ROOT)}")
    return out


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    for p in sys.argv[1:]:
        extract(Path(p))
