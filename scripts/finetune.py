"""Fine-tune the base model on your own handwriting, with an extended alphabet (umlauts, ß, Q/X/Z, symbols).

Usage:
  .venv/bin/python scripts/finetune.py --name my-hand [--steps 1500] [--device cuda]

Training data (both are optional, at least one is needed):
  data/recordings/        lines written on the recording website (scripts/recorder/server.py)
  data/notebook_segments/ reviewed notebook segments (scripts/notebook_*.py; *.auto.json = unreviewed, ignored)

Against "catastrophic forgetting" part of every batch is filled with samples from the base model (replay).
Result: models/<name>.pt (best validation checkpoint) + style candidates data/styles/<name>-<k>.npz
"""
import argparse
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from handwriting.alphabet import Alphabet  # noqa: E402
from handwriting.dataset import load_notebook_segments, load_recordings  # noqa: E402
from handwriting.model import HandwritingRNN, load_sjvasquez  # noqa: E402

# Initial weights for new characters: copied from a similar known character
INIT_FROM = {"Q": "O", "X": "x", "Z": "z", "Ä": "A", "Ö": "O", "Ü": "U", "ä": "a", "ö": "o", "ü": "u", "ß": "B",
             "€": "C", "%": "o", "&": "8", "+": "t", "/": "l", "=": "-", "*": "x", "@": "a", "§": "S", "<": "(", "„": '"',
             ">": ")", "[": "(", "]": ")", "_": "-"}


def expand(base: HandwritingRNN, old: Alphabet, new: Alphabet) -> HandwritingRNN:
    """New model with a larger alphabet; all old weights are kept."""
    V, V2, H = len(old), len(new), base.lstm_size
    m = HandwritingRNN(V2, H, base.n_attn, base.n_mix)
    sd_old, sd = base.state_dict(), m.state_dict()
    src = [old.index.get(c, old.index.get(INIT_FROM.get(c, ""), None)) for c in new.chars]  # new idx -> old idx

    def map_cols(w_old, w_new, w_offset_old, w_offset_new):
        for j, s in enumerate(src):
            if s is not None:
                w_new[:, w_offset_new + j] = w_old[:, w_offset_old + s]

    for k in sd:
        sd[k] = sd[k].clone()
        if k.endswith("weight_ih") or k == "attention.weight":
            wo, wn = sd_old[k], torch.zeros_like(sd[k])
            if k.startswith("lstm1") or k == "attention.weight":   # input [w(V), x(3), (h1)]
                map_cols(wo, wn, 0, 0)
                wn[:, V2:] = wo[:, V:]
            else:                                                   # lstm2/3: [x(3), h(H), w(V)]
                wn[:, :3 + H] = wo[:, :3 + H]
                map_cols(wo, wn, 3 + H, 3 + H)
            sd[k] = wn
        else:
            sd[k] = sd_old[k].clone()
    m.load_state_dict(sd)
    return m


def make_replay(base, alpha_old: Alphabet, texts: list[str], n: int, device: str) -> list[dict]:
    """Samples of the base model (primed base styles) as replay data."""
    sdir = ROOT / "data/base_styles"
    out = []
    cleaned = []
    for t in texts:
        t2 = "".join(c for c in t if c in alpha_old.index)
        if 15 <= len(t2) <= 45:
            cleaned.append(t2)
    rng = random.Random(0)
    while len(out) < n:
        batch = [rng.choice(cleaned) for _ in range(32)]
        styles = [rng.randrange(13) for _ in batch]
        ids, primes = [], []
        for t, s in zip(batch, styles):
            p = np.load(sdir / f"style-{s}-strokes.npy")
            pc = np.load(sdir / f"style-{s}-chars.npy").tobytes().decode()
            ids.append(alpha_old.encode(pc + " " + t)); primes.append(p)
        res = base.generate(ids, [0.3] * len(batch), primes, [30 * len(t) + 40 for t in batch], device=device)
        for t, o, ok in zip(batch, res, base.last_clean):
            if ok and 10 < len(o) / len(t) < 40:
                o = o.copy(); o[0] = [0, 0, 1]
                med = np.median(np.linalg.norm(o[:, :2], axis=1))
                o[:, :2] /= med
                out.append({"file": "replay", "text": t, "offsets": o.astype(np.float32)})
        print(f"  replay samples: {len(out)}/{n}", flush=True)
    return out[:n]


def batchify(items, alpha: Alphabet, device):
    B = len(items)
    T = max(len(it["offsets"]) for it in items) - 1
    U = max(len(it["text"]) for it in items) + 1
    x = torch.zeros(B, T, 3); y = torch.zeros(B, T, 3); lens = torch.zeros(B, dtype=torch.long)
    ids = torch.zeros(B, U, dtype=torch.long); mask = torch.zeros(B, U)
    for i, it in enumerate(items):
        o = torch.as_tensor(it["offsets"])
        n = len(o) - 1
        x[i, :n] = o[:-1]; y[i, :n] = o[1:]; lens[i] = n
        e = alpha.encode(it["text"])
        ids[i, :len(e)] = torch.as_tensor(e); mask[i, :len(e)] = 1
    onehot = torch.nn.functional.one_hot(ids, len(alpha)).float()
    return x.to(device), y.to(device), lens.to(device), onehot.to(device), mask.to(device)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--rec", default=str(ROOT / "data/recordings"), help="recordings folder ('' = none)")
    ap.add_argument("--notebooks", default=str(ROOT / "data/notebook_segments"), help="reviewed notebook segments ('' = none)")
    ap.add_argument("--steps", type=int, default=1500)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--replay", type=float, default=0.3, help="share of replay samples per batch")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--val-every", type=int, default=200)
    ap.add_argument("--rec-weight", type=int, default=3,
                    help="recordings (rich in rare characters) appear this many times in the training pool")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    torch.manual_seed(a.seed); random.seed(a.seed)
    if a.device == "cpu":
        print("WARNING: no GPU found (torch.cuda.is_available() is False). Training on the CPU is very slow.")
    if not (ROOT / "weights/sjvasquez_weights.npz").exists():
        sys.exit("Base model missing. Run: .venv/bin/python scripts/download_base_model.py")

    old, new = Alphabet.sjvasquez(), Alphabet.extended()
    recs = load_recordings(Path(a.rec)) if a.rec and Path(a.rec).is_dir() else []
    for d in recs:
        d["kind"] = "recording"
    nbs = load_notebook_segments(Path(a.notebooks)) if a.notebooks and Path(a.notebooks).is_dir() else []
    for d in nbs:
        d["kind"] = "notebook"
    data = recs + nbs
    print(f"Sources: {len(recs)} recordings, {len(nbs)} notebook segments")
    bad = [d for d in data if set(d["text"]) - set(new.chars)]
    data = [d for d in data if not set(d["text"]) - set(new.chars)]
    print(f"Usable: {len(data)} (dropped because of unsupported characters: {len(bad)})")
    if len(data) < 10:
        sys.exit("Too little training data (need at least 10 lines/segments, 40+ recommended).")
    random.shuffle(data)
    n_val = max(3, len(data) // 10)
    val, train = data[:n_val], data[n_val:]
    train = train + [d for d in train if d["kind"] == "recording"] * (a.rec_weight - 1)
    print(f"Training pool: {len(train)} entries (recordings x{a.rec_weight}), validation: {len(val)}")

    base = load_sjvasquez(str(ROOT / "weights/sjvasquez_weights.npz")).to(a.device).eval()
    prompts = [p["text"] for f in sorted((ROOT / "prompts").glob("*.json")) for p in json.loads(f.read_text())]
    replay = make_replay(base, old, prompts, 400, a.device) if a.replay > 0 else []
    model = expand(base.cpu(), old, new).to(a.device).train()
    del base

    opt = torch.optim.Adam(model.parameters(), lr=a.lr)
    n_rep = int(round(a.batch * a.replay))
    best, best_step, t0 = float("inf"), 0, time.time()
    out_dir = ROOT / "models"; out_dir.mkdir(exist_ok=True)
    log = []

    def evaluate():
        model.eval()
        with torch.no_grad():
            tot = 0.0
            for i in range(0, len(val), 8):
                x, y, l, oh, mk = batchify(val[i:i + 8], new, a.device)
                z = model.forward_fast(x, oh, mk)
                tot += model.nll(z, y, l).item() * len(val[i:i + 8])
        model.train()
        return tot / len(val)

    v0 = evaluate()
    print(f"Start: val NLL {v0:.3f}  (lower is better; it should drop clearly during training)")
    for step in range(1, a.steps + 1):
        items = random.sample(train, min(len(train), a.batch - n_rep)) + (random.sample(replay, n_rep) if n_rep else [])
        x, y, l, oh, mk = batchify(items, new, a.device)
        z = model.forward_fast(x, oh, mk)
        loss = model.nll(z, y, l)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
        opt.step()
        if step % 20 == 0:
            print(f"step {step}  loss {loss.item():.3f}  ({(time.time() - t0) / step:.2f}s/step)", flush=True)
        if step % a.val_every == 0 or step == a.steps:
            v = evaluate()
            log.append({"step": step, "val": v, "train": loss.item()})
            mark = ""
            if v < best:
                best, best_step, mark = v, step, "  *saved*"
                torch.save({"state_dict": model.state_dict(), "alphabet": new.chars, "step": step, "val": v,
                            "n_train": len(train), "n_val": len(val)}, out_dir / f"{a.name}.pt")
            print(f"== step {step}: val NLL {v:.3f}{mark}", flush=True)
    (out_dir / f"{a.name}.log.json").write_text(json.dumps({"start_val": v0, "best": best, "best_step": best_step, "log": log}, indent=1))

    # Style candidates: priming lines of medium length from the training data
    sdir = ROOT / "data/styles"; sdir.mkdir(parents=True, exist_ok=True)
    cands = sorted([d for d in data if 18 <= len(d["text"]) <= 40 and len(d["offsets"]) < 900],
                   key=lambda d: abs(len(d["text"]) - 28))[:3]
    for k, d in enumerate(cands, 1):
        np.savez(sdir / f"{a.name}-{k}.npz", strokes=d["offsets"], text=d["text"], model=a.name,
                 label=f"own handwriting ({a.name}), prime: '{d['text']}'")
    print(f"Done. Best val NLL {best:.3f} at step {best_step} (models/{a.name}.pt). "
          f"Styles: {[f'{a.name}-{k}' for k in range(1, len(cands) + 1)]}")
    print("Next: pick the best-looking style with scripts/pick_styles.py")


if __name__ == "__main__":
    main()
