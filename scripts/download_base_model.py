"""Download the pretrained base model (sjvasquez/handwriting-synthesis) and convert it for this project.

The upstream repository has no license file, so its weights and style samples are NOT redistributed here.
This script fetches them straight from GitHub and converts the TensorFlow checkpoint to a NumPy file
(pure Python: no TensorFlow needed).

    python scripts/download_base_model.py            # -> weights/sjvasquez_weights.npz + data/base_styles/
    python scripts/download_base_model.py --from-dir <clone of the upstream repo>   # offline
"""
import argparse
import struct
import sys
import urllib.request
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
REPO = "sjvasquez/handwriting-synthesis"
COMMIT = "5f58984c3bc793bd8930bad7012cd2008d4a4a66"  # pinned upstream commit
RAW = f"https://raw.githubusercontent.com/{REPO}/{COMMIT}/"
CKPT = "checkpoints/model-17900"
N_STYLES = 13

# checkpoint variable -> key in our npz
VARS = {
    "rnn/LSTMAttentionCell/lstm_cell/kernel": "lstm_cell.kernel",
    "rnn/LSTMAttentionCell/lstm_cell/bias": "lstm_cell.bias",
    "rnn/LSTMAttentionCell/lstm_cell_1/kernel": "lstm_cell_1.kernel",
    "rnn/LSTMAttentionCell/lstm_cell_1/bias": "lstm_cell_1.bias",
    "rnn/LSTMAttentionCell/lstm_cell_2/kernel": "lstm_cell_2.kernel",
    "rnn/LSTMAttentionCell/lstm_cell_2/bias": "lstm_cell_2.bias",
    "rnn/LSTMAttentionCell/attention/weights": "attention.weights",
    "rnn/LSTMAttentionCell/attention/biases": "attention.biases",
    "rnn/gmm/weights": "gmm.weights",
    "rnn/gmm/biases": "gmm.biases",
}


# ---------------------------------------------------------------- minimal TF tensor-bundle reader
def _varint(b, i):
    r = s = 0
    while True:
        c = b[i]; i += 1
        r |= (c & 0x7F) << s; s += 7
        if not c & 0x80:
            return r, i


def _block(data, handle):
    off, i = _varint(handle, 0)
    size, _ = _varint(handle, i)
    raw = data[off:off + size]
    if data[off + size] != 0:
        raise ValueError("compressed SSTable blocks are not supported")
    n_restarts = struct.unpack("<I", raw[-4:])[0]
    end = len(raw) - 4 - 4 * n_restarts
    i, key, out = 0, b"", []
    while i < end:
        shared, i = _varint(raw, i)
        unshared, i = _varint(raw, i)
        vlen, i = _varint(raw, i)
        key = key[:shared] + raw[i:i + unshared]; i += unshared
        out.append((key, raw[i:i + vlen])); i += vlen
    return out


def _sstable(data):
    """All (key, value) pairs of a LevelDB-format table (the .index file of a TF checkpoint)."""
    footer = data[-48:]
    _, i = _varint(footer, 0); _, i = _varint(footer, i)  # metaindex handle (unused)
    idx_off, j = _varint(footer, i)
    idx_size, _ = _varint(footer, j)
    pairs = []
    for _, handle in _block(data, _encode_handle(idx_off, idx_size)):
        pairs += _block(data, handle)
    return pairs


def _encode_handle(off, size):
    def enc(v):
        b = bytearray()
        while True:
            c = v & 0x7F; v >>= 7
            b.append(c | (0x80 if v else 0))
            if not v:
                return bytes(b)
    return enc(off) + enc(size)


def _proto(b):
    """Tiny protobuf decoder: {field: [values]} (varint or bytes)."""
    i, out = 0, {}
    while i < len(b):
        tag, i = _varint(b, i)
        n, wt = tag >> 3, tag & 7
        if wt == 0:
            v, i = _varint(b, i)
        elif wt == 2:
            ln, i = _varint(b, i); v = b[i:i + ln]; i += ln
        elif wt == 5:
            v = b[i:i + 4]; i += 4
        elif wt == 1:
            v = b[i:i + 8]; i += 8
        else:
            raise ValueError(f"wire type {wt}")
        out.setdefault(n, []).append(v)
    return out


def read_checkpoint(index: bytes, shard: bytes) -> dict:
    out = {}
    for key, val in _sstable(index):
        name = key.decode(errors="replace")
        if name not in VARS:
            continue
        e = _proto(val)  # BundleEntryProto: 1 dtype, 2 shape, 3 shard_id, 4 offset, 5 size
        assert e.get(1, [0])[0] == 1, f"{name}: expected float32"
        dims = [_proto(d).get(1, [0])[0] for d in _proto(e[2][0]).get(2, [])] if 2 in e else []
        off, size = e.get(4, [0])[0], e[5][0]
        out[VARS[name]] = np.frombuffer(shard[off:off + size], dtype="<f4").reshape(dims).copy()
    missing = set(VARS.values()) - set(out)
    if missing:
        raise SystemExit(f"checkpoint is missing variables: {sorted(missing)}")
    return out


# ---------------------------------------------------------------- download + convert
def fetch(rel: str, from_dir: Path | None) -> bytes:
    if from_dir:
        return (from_dir / rel).read_bytes()
    print(f"  downloading {rel}", flush=True)
    with urllib.request.urlopen(RAW + rel, timeout=120) as r:
        return r.read()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--from-dir", type=Path, help="local clone of the upstream repository (no download)")
    ap.add_argument("--force", action="store_true", help="re-download even if the files already exist")
    a = ap.parse_args()

    npz = ROOT / "weights" / "sjvasquez_weights.npz"
    sdir = ROOT / "data" / "base_styles"
    if npz.exists() and len(list(sdir.glob("style-*-strokes.npy"))) == N_STYLES and not a.force:
        print("Base model already present:", npz)
        return
    npz.parent.mkdir(parents=True, exist_ok=True)
    sdir.mkdir(parents=True, exist_ok=True)
    print(f"Base model from github.com/{REPO} (commit {COMMIT[:7]})")
    weights = read_checkpoint(fetch(CKPT + ".index", a.from_dir), fetch(CKPT + ".data-00000-of-00001", a.from_dir))
    np.savez(npz, **weights)
    print("  ->", npz.relative_to(ROOT))
    for s in range(N_STYLES):
        for kind in ("chars", "strokes"):
            (sdir / f"style-{s}-{kind}.npy").write_bytes(fetch(f"styles/style-{s}-{kind}.npy", a.from_dir))
    print(f"  -> {sdir.relative_to(ROOT)}/ ({N_STYLES} styles)")
    print("Done.")


if __name__ == "__main__":
    sys.exit(main())
