"""Step 2 of the notebook route: turn recognized words into training segments (candidates for the review).

    .venv/bin/python scripts/notebook_candidates.py --name Biology [--name History ...] [--model my-hand]

Builds segments of up to 40 characters from consecutive words of one line. Geometric filters drop what
cannot be right: words from different lines, words out of order, large gaps, units spanning several lines.

Optional --model: if you already have a fine-tuned model (e.g. trained on recordings first), every segment is
scored by how well the text matches the strokes (NLL per time step, teacher forcing). For poor segments the
other recognition candidates of single words are tried, and segments that still score worse than most of your
recordings are dropped. Without --model all geometrically valid segments are kept. Either way: REVIEW THEM
(step 3), the Goodnotes recognition is too unreliable to train on directly.

Writes data/notebook_segments/<name>.auto.json (unreviewed; ignored by training until reviewed).
"""
import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from handwriting.alphabet import Alphabet  # noqa: E402
from handwriting.dataset import load_recordings, points_to_offsets  # noqa: E402

MAX_CHARS = 40
NO_SPACE_BEFORE = set(",.:;!?%")
OK_UNIT = re.compile(r"^[A-Za-zÄÖÜäöüß0-9.,:;!?'\"()\-%&/+=„]+$")


def join(parts: list[str]) -> str:
    out = ""
    for p in parts:
        if not out:
            out = p
        elif p[0] in NO_SPACE_BEFORE or out.endswith("„"):
            out += p
        else:
            out += " " + p
    return out


def unit_candidates(u, alpha_set):
    cands = []
    for c in (u["c3"] or []) + (u["c5"] or []):
        c = c.strip()
        if c and c not in cands and OK_UNIT.match(c) and set(c) <= alpha_set:
            cands.append(c)
    return cands[:4]


def _bbox(points):
    a = np.vstack([np.asarray(s) for s in points])
    return a[:, 0].min(), a[:, 1].min(), a[:, 0].max(), a[:, 1].max()


GEO = {"multiline": 0, "order": 0, "gap": 0, "tall": 0}


def build_segments(units, alpha_set):
    """Groups units into segments (<= MAX_CHARS) with a candidate list per unit. A segment is split at units
    without a usable candidate and at geometric breaks: different line, jump backwards (order), gap too large."""
    # typical word height in this notebook (median of the unit heights)
    hs = [_bbox(u["points"])[3] - _bbox(u["points"])[1] for u in units
          if u["points"] and u["c3"] and len(u["c3"][0].strip()) >= 3]
    H = float(np.median(hs)) if hs else 30.0
    segs = []
    for line in lines_raw(units):
        run, prev = [], None
        for u in line:
            c = unit_candidates(u, alpha_set)
            if not c or not u["points"]:
                if run: segs.append(run)
                run, prev = [], None
                continue
            bb = _bbox(u["points"])
            if bb[3] - bb[1] > 3.0 * H:  # unit itself spans several lines
                GEO["tall"] += 1
                if run: segs.append(run)
                run, prev = [], None
                continue
            if prev is not None:
                cy, pcy = (bb[1] + bb[3]) / 2, (prev[1] + prev[3]) / 2
                brk = None
                if abs(cy - pcy) > 0.8 * H:
                    brk = "multiline"
                elif bb[0] < prev[0] + 0.2 * H or bb[2] < prev[2]:
                    brk = "order"
                elif bb[0] - prev[2] > 3.5 * H:
                    brk = "gap"
                if brk:
                    GEO[brk] += 1
                    segs.append(run); run = []
            run.append((c, u["points"])); prev = bb
        if run: segs.append(run)
    out = []
    for run in segs:
        start = 0
        while start < len(run):
            end = start + 1
            while end < len(run) and len(join([c[0] for c, _ in run[start:end + 1]])) <= MAX_CHARS:
                end += 1
            while end < len(run) and end - start > 1 and run[end][0][0][0] in NO_SPACE_BEFORE:
                end -= 1
            out.append(run[start:end]); start = end
    return out


def lines_raw(units):
    line = []
    for u in units:
        t = u["c3"][0] if u["c3"] else ""
        if t == "\n":
            if line: yield line
            line = []
        elif t.strip():
            line.append(u)
    if line: yield line


def make_item(seg, choice):
    text = join([c[k] for (c, _), k in zip(seg, choice)])
    strokes = [s for _, pts in seg for s in pts]
    off = points_to_offsets(strokes, text)
    return {"text": text, "offsets": off, "strokes": strokes} if off is not None and len(off) >= 20 else None



def make_item(seg, choice):
    text = join([c[k] for (c, _), k in zip(seg, choice)])
    strokes = [s for _, pts in seg for s in pts]
    off = points_to_offsets(strokes, text)
    return {"text": text, "offsets": off, "strokes": strokes} if off is not None and len(off) >= 20 else None


def load_model(name, device):
    import torch
    from handwriting.model import HandwritingRNN
    ck = torch.load(ROOT / "models" / f"{name}.pt", map_location="cpu")
    a = Alphabet(ck["alphabet"])
    m = HandwritingRNN(len(a)); m.load_state_dict(ck["state_dict"])
    return m.to(device).eval(), a


def score(model, alpha, items, device, bs=24):
    """Mean NLL per time step for each item (lower = text fits the strokes better)."""
    import torch
    sys.path.insert(0, str(ROOT / "scripts"))
    from finetune import batchify
    out = []
    with torch.no_grad():
        for i in range(0, len(items), bs):
            chunk = items[i:i + bs]
            x, y, l, oh, mk = batchify(chunk, alpha, device)
            z = model.forward_fast(x, oh, mk)
            for j in range(len(chunk)):
                n = int(l[j])
                out.append(model.nll(z[j:j + 1, :n], y[j:j + 1, :n], l[j:j + 1]).item())
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", action="append", required=True, help="notebook name (data/notebook_units/<name>.json)")
    ap.add_argument("--model", help="optional fine-tuned model (models/<model>.pt) for automatic scoring")
    ap.add_argument("--quantile", type=float, default=0.9,
                    help="with --model: keep segments scoring better than this quantile of your recordings")
    ap.add_argument("--device", default=None)
    ap.add_argument("--force", action="store_true",
                    help="overwrite candidates although a review exists (the review then no longer matches!)")
    a = ap.parse_args()
    for name in a.name:
        review = ROOT / "data/notebook_units" / f"{name}.review.json"
        if review.exists() and not a.force:
            sys.exit(f"{review.relative_to(ROOT)} exists: new candidates would change the numbering and break that "
                     "review. Finish/apply it first, or delete it (or use --force) to start over.")
    alpha = Alphabet.extended()
    model = None
    if a.model:
        import torch
        device = a.device or ("cuda" if torch.cuda.is_available() else "cpu")
        model, alpha = load_model(a.model, device)
        ref = load_recordings(ROOT / "data/recordings")
        if len(ref) < 5:
            sys.exit("--model needs at least 5 recordings in data/recordings as a reference for the threshold.")
        ref_scores = score(model, alpha, ref, device)
        thr = float(np.quantile(ref_scores, a.quantile))
        print(f"Reference (recordings): NLL median {np.median(ref_scores):.3f}, threshold (q{a.quantile}) {thr:.3f}")
    aset = set(alpha.chars)

    for name in a.name:
        f = ROOT / "data/notebook_units" / f"{name}.json"
        if not f.exists():
            sys.exit(f"{f} not found. Run scripts/notebook_extract.py first.")
        units = json.loads(f.read_text())
        for k in GEO:
            GEO[k] = 0
        segs = [s for s in build_segments(units, aset) if len(join([c[0] for c, _ in s])) >= 6]
        choices = [[0] * len(s) for s in segs]
        items = [make_item(s, ch) for s, ch in zip(segs, choices)]
        keep = [i for i, it in enumerate(items) if it is not None]
        sc = {}
        if model is not None:
            sc = dict(zip(keep, score(model, alpha, [items[i] for i in keep], device)))
            # greedy: for poor (but not hopeless) segments try every single-word alternative, keep the best
            improved = 0
            for _round in range(2):
                for i in [i for i in keep if thr < sc[i] < thr + 0.8]:
                    trials = []
                    for w, (cands, _) in enumerate(segs[i]):
                        for k in range(len(cands)):
                            if k != choices[i][w]:
                                ch = list(choices[i]); ch[w] = k
                                it = make_item(segs[i], ch)
                                if it is not None:
                                    trials.append((ch, it))
                    if not trials:
                        continue
                    ts = score(model, alpha, [t[1] for t in trials], device, bs=32)
                    b = int(np.argmin(ts))
                    if ts[b] < sc[i] - 0.02:
                        choices[i], items[i], sc[i] = trials[b][0], trials[b][1], ts[b]
                        improved += 1
            print(f"  {improved} words replaced by better recognition candidates")
            keep = [i for i in keep if sc[i] <= thr]
        res = [{"text": items[i]["text"], "strokes": items[i]["strokes"], "source": f"{name}:auto",
                **({"nll": round(sc[i], 3)} if sc else {})} for i in keep]
        out = ROOT / "data/notebook_segments" / f"{name}.auto.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(res, ensure_ascii=False))
        n_sheets = (len(res) + 19) // 20
        print(f"{name}: {len(res)} candidate segments ({sum(len(r['text']) for r in res)} characters), "
              f"geometric splits {GEO} -> {out.relative_to(ROOT)}")
        print(f"  next: review them, {n_sheets} sheet(s): scripts/notebook_review.py sheet {name} 0 .. {max(0, n_sheets - 1)}")


if __name__ == "__main__":
    main()
