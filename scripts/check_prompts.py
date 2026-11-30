"""Coverage check for the recording prompts: every character of the extended alphabet should occur, rare
characters should come early, and lines should be 20-60 characters long (one line on a tablet).

    python scripts/check_prompts.py [prompts/en.json ...]
"""
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from handwriting.alphabet import Alphabet  # noqa: E402

ALPHA = set(Alphabet.extended().chars) - {"\x00"}
EARLY = 30  # rare characters should be covered within the first EARLY lines


def check(path: Path) -> bool:
    prompts = json.loads(path.read_text())
    ok = True
    ids = [p["id"] for p in prompts]
    if len(set(ids)) != len(ids):
        print(f"{path.name}: duplicate ids"); ok = False
    for p in prompts:
        bad = set(p["text"]) - ALPHA
        if bad:
            print(f"{path.name} {p['id']}: unsupported characters {sorted(bad)}: {p['text']!r}"); ok = False
        if not 20 <= len(p["text"]) <= 60:
            print(f"{path.name} {p['id']}: length {len(p['text'])} (want 20-60)"); ok = False
    allc = Counter("".join(p["text"] for p in prompts))
    early = Counter("".join(p["text"] for p in prompts[:EARLY]))
    missing = sorted(c for c in ALPHA if allc[c] == 0)
    late = sorted(c for c in ALPHA if allc[c] and early[c] == 0)
    rare = sorted((allc[c], c) for c in ALPHA if 0 < allc[c] < 3)
    print(f"{path.name}: {len(prompts)} lines, {sum(allc.values())} characters")
    print(f"  never used: {''.join(missing) or '-'}")
    print(f"  not in the first {EARLY} lines: {''.join(late) or '-'}")
    print(f"  used fewer than 3 times: {' '.join(f'{c}({n})' for n, c in rare) or '-'}")
    return ok


if __name__ == "__main__":
    files = [Path(f) for f in sys.argv[1:]] or sorted((ROOT / "prompts").glob("*.json"))
    sys.exit(0 if all([check(f) for f in files]) else 1)
