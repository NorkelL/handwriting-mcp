"""Reading and writing Goodnotes 6 files (.goodnotes) with real pen strokes.

Format knowledge (from public reverse engineering, see NOTES.md):
- ZIP containing index.events.pb (operations log), index.notes.pb (notesId -> notes/<id>), notes/<id> (strokes of
  one page), attachments/<id> (paper PDF), index.attachments.pb, index.search.pb + search/*, thumbnail.jpg, ...
- Event record: {1: object ID, <type>: body}. Types: 30 document, 2 paper, 54 page (field 3 -> paper,
  field 4 {1 sort key}), 102 notes. Notes ID of a page = page UUID + 1 (128 bit).
- notes/<id>: sequence of (header, body) pairs, each length-prefixed.
  Header: 1 uuid, 2 version stamp {1 counter, 2 random}, 3 deleted, 8 device ID, 9 sequence, 14 5381, 16 schema.
  Body: 7 { 1 uuid, 2 geometry (bv41 LZ4 of a "tpl" block), 4 color {1..4 f32}, 6/9/20 empty, 7 {1 {1 z, 2 rand}},
           15 version stamp, 21 schema }
- Geometry "vuA(v)A(S(uu))A(S(uuuu))vA(f)": version, width, node types (0 moveTo, 1 quadTo), start points,
  quad segments (cx, cy, x, y), 1, widths per node (empty = uniform pen).
- Coordinates in PDF points of the page (A4 = 595 x 842), y pointing down.
"""
from __future__ import annotations

import io
import random
import re
import struct
import time
import uuid as uuidlib
import zipfile
from dataclasses import dataclass, field
from pathlib import Path

import lz4.block

# ============================================================================ Protobuf (wire format)


@dataclass
class F:
    n: int
    wt: int
    v: object  # int (varint), bytes (len, fixed32/64)


def _rd_varint(b: bytes, i: int) -> tuple[int, int]:
    x = s = 0
    while True:
        c = b[i]; i += 1
        x |= (c & 0x7F) << s
        if c < 0x80:
            return x, i
        s += 7


def _wr_varint(x: int) -> bytes:
    out = bytearray()
    while True:
        c = x & 0x7F; x >>= 7
        if x:
            out.append(c | 0x80)
        else:
            out.append(c)
            return bytes(out)


def pb_parse(b: bytes) -> list[F]:
    out, i = [], 0
    while i < len(b):
        key, i = _rd_varint(b, i)
        n, wt = key >> 3, key & 7
        if wt == 0:
            v, i = _rd_varint(b, i)
        elif wt == 1:
            v, i = b[i:i + 8], i + 8
        elif wt == 2:
            ln, i = _rd_varint(b, i)
            v, i = b[i:i + ln], i + ln
        elif wt == 5:
            v, i = b[i:i + 4], i + 4
        else:
            raise ValueError(f"protobuf: wire type {wt} not supported")
        if i > len(b):
            raise ValueError("protobuf: overflow")
        out.append(F(n, wt, v))
    return out


def pb_encode(fs: list[F]) -> bytes:
    out = bytearray()
    for f in fs:
        out += _wr_varint((f.n << 3) | f.wt)
        if f.wt == 0:
            out += _wr_varint(int(f.v))
        elif f.wt == 2:
            out += _wr_varint(len(f.v)) + bytes(f.v)
        else:
            out += bytes(f.v)
    return bytes(out)


def pb_stream_parse(b: bytes) -> list[bytes]:
    out, i = [], 0
    while i < len(b):
        ln, i = _rd_varint(b, i)
        out.append(b[i:i + ln]); i += ln
    return out


def pb_stream_encode(recs: list[bytes]) -> bytes:
    return b"".join(_wr_varint(len(r)) + r for r in recs)


def get(fs: list[F], n: int) -> F | None:
    return next((f for f in fs if f.n == n), None)


def get_str(fs, n):
    f = get(fs, n)
    return f.v.decode() if f is not None and f.wt == 2 else None


def get_msg(fs, n):
    f = get(fs, n)
    return pb_parse(f.v) if f is not None and f.wt == 2 else None


V = lambda n, x: F(n, 0, int(x))          # noqa: E731
S = lambda n, s: F(n, 2, s.encode())      # noqa: E731
B = lambda n, b: F(n, 2, bytes(b))        # noqa: E731
M = lambda n, fs: F(n, 2, pb_encode(fs))  # noqa: E731
F32 = lambda n, x: F(n, 5, struct.pack("<f", x))  # noqa: E731
F64 = lambda n, x: F(n, 1, struct.pack("<d", x))  # noqa: E731

# ============================================================================ tpl + LZ4 (geometry)

STROKE_SIG = "vuA(v)A(S(uu))A(S(uuuu))vA(f)"


def _sig_parse(sig: str):
    i = 0

    def one():
        nonlocal i
        c = sig[i]; i += 1
        if c in "vuf":
            return c
        assert sig[i] == "("; i += 1
        mem = []
        while sig[i] != ")":
            mem.append(one())
        i += 1
        return ("A", mem[0]) if c == "A" else ("S", mem)
    top = []
    while i < len(sig):
        top.append(one())
    return top


def tpl_decode(b: bytes):
    assert b[:4] == b"tpl\0", "tpl: wrong magic"
    nul = b.index(0, 8)
    sig = b[8:nul].decode("latin1")
    pos = nul + 1

    def rd(t):
        nonlocal pos
        if t == "v":
            x = struct.unpack_from("<H", b, pos)[0]; pos += 2; return x
        if isinstance(t, str) and t in "uf":
            x = struct.unpack_from("<f", b, pos)[0]; pos += 4; return x
        if t[0] == "A":
            n = struct.unpack_from("<I", b, pos)[0]; pos += 4
            return [rd(t[1]) for _ in range(n)]
        return [rd(m) for m in t[1]]
    return sig, [rd(t) for t in _sig_parse(sig)]


def tpl_encode(sig: str, values) -> bytes:
    body = bytearray()

    def wr(t, v):
        if t == "v":
            body.extend(struct.pack("<H", int(v)))
        elif isinstance(t, str):
            body.extend(struct.pack("<f", float(v)))
        elif t[0] == "A":
            body.extend(struct.pack("<I", len(v)))
            for x in v:
                wr(t[1], x)
        else:
            for m, x in zip(t[1], v):
                wr(m, x)
    for t, v in zip(_sig_parse(sig), values):
        wr(t, v)
    head = sig.encode("latin1") + b"\0"
    total = 8 + len(head) + len(body)
    return b"tpl\0" + struct.pack("<I", total) + head + bytes(body)


def bv41_decode(b: bytes) -> bytes:
    out, pos = [], 0
    while True:
        magic = b[pos:pos + 4]
        if magic == b"bv4$":
            return b"".join(out)
        raw = struct.unpack_from("<I", b, pos + 4)[0]
        if magic == b"bv41":
            comp = struct.unpack_from("<I", b, pos + 8)[0]
            out.append(lz4.block.decompress(b[pos + 12:pos + 12 + comp], uncompressed_size=raw)); pos += 12 + comp
        elif magic == b"bv4-":
            out.append(b[pos + 8:pos + 8 + raw]); pos += 8 + raw
        else:
            raise ValueError(f"bv41: unknown magic {magic!r}")


def bv41_encode(raw: bytes) -> bytes:
    comp = lz4.block.compress(raw, store_size=False)
    return b"bv41" + struct.pack("<II", len(raw), len(comp)) + comp + b"bv4$"


# ============================================================================ Strokes


@dataclass
class Stroke:
    points: list[tuple[float, float]]           # polyline in page coordinates (pt)
    width: float = 1.2                          # stroke width in pt
    color: tuple[float, float, float, float] = (0.106, 0.106, 0.184, 1.0)  # RGBA 0..1


def polyline_to_geometry(pts, width):
    """Polyline -> moveTo + quadratic segments through the midpoints (like Goodnotes itself)."""
    p = [(float(x), float(y)) for x, y in pts]
    mid = lambda a, b: ((a[0] + b[0]) / 2, (a[1] + b[1]) / 2)  # noqa: E731
    quads = []
    if len(p) == 1:
        quads.append((*p[0], *p[0]))
    else:
        cur = mid(p[0], p[1])
        quads.append((*mid(p[0], cur), *cur))
        for i in range(1, len(p) - 1):
            nxt = mid(p[i], p[i + 1])
            quads.append((*p[i], *nxt)); cur = nxt
        quads.append((*mid(cur, p[-1]), *p[-1]))
    return [2, width, [0] + [1] * len(quads), [p[0]], quads, 1, []]


def geometry_svg_d(sig, vals) -> str | None:
    if sig != STROKE_SIG:
        return None
    _, _, types, starts, quads, *_ = vals
    d, si, qi = [], 0, 0
    for t in types:
        if t == 0:
            x, y = starts[si]; si += 1; d.append(f"M{x:.2f} {y:.2f}")
        else:
            cx, cy, x, y = quads[qi]; qi += 1; d.append(f"Q{cx:.2f} {cy:.2f} {x:.2f} {y:.2f}")
    return "".join(d)


@dataclass
class StrokeRec:
    header: list[F]
    body: list[F]          # contents of field 7
    raw: tuple[bytes, bytes]

    @property
    def deleted(self):
        f = get(self.header, 3)
        return bool(f and f.v)

    def geometry(self):
        g = get(self.body, 2)
        return tpl_decode(bv41_decode(g.v)) if g is not None else (None, None)

    def color(self):
        c = get_msg(self.body, 4) or []
        return tuple(struct.unpack("<f", get(c, k).v)[0] if get(c, k) else 0.0 for k in (1, 2, 3, 4))

    def z(self):
        zo = get_msg(self.body, 7) or []
        zm = get_msg(zo, 1) or []
        f = get(zm, 1)
        return f.v if f else 0


def read_notes(b: bytes) -> list[StrokeRec]:
    recs = pb_stream_parse(b)
    out = []
    for h, bd in zip(recs[0::2], recs[1::2]):
        outer = pb_parse(bd)
        if len(outer) != 1 or outer[0].n != 7:  # not a stroke (e.g. text/image) -> keep raw
            out.append(StrokeRec(pb_parse(h), [], (h, bd)))
            continue
        out.append(StrokeRec(pb_parse(h), pb_parse(outer[0].v), (h, bd)))
    return out


def _stamp(counter, rnd):
    return [V(1, counter), V(2, rnd)]


def encode_stroke(s: Stroke, device: int, seq: int, f14: int, schema: int, z: int) -> tuple[bytes, bytes]:
    uid = str(uuidlib.uuid4()).upper()
    rnd = random.getrandbits(32) or 1
    header = [S(1, uid), M(2, _stamp(2, rnd))]
    if device:
        header.append(V(8, device))
    header += [V(9, seq), V(14, f14), V(16, schema)]
    col = [F32(k + 1, c) for k, c in enumerate(s.color) if c != 0]
    geo = bv41_encode(tpl_encode(STROKE_SIG, polyline_to_geometry(s.points, s.width)))
    zm = [V(1, z)] if z else []
    zm.append(V(2, random.getrandbits(32) or 1))
    body = [S(1, uid), B(2, geo), M(4, col), B(6, b""), M(7, [M(1, zm)]), B(9, b""), M(15, _stamp(2, rnd)),
            B(20, b""), V(21, schema)]
    return pb_encode(header), pb_encode([M(7, body)])


# ============================================================================ Events / document

T_DOCUMENT, T_PAPER, T_PAGE, T_NOTES = 30, 2, 54, 102
UUID_RE = re.compile(r"^[0-9A-F]{8}-[0-9A-F]{4}-[0-9A-F]{4}-[0-9A-F]{4}-[0-9A-F]{12}$", re.I)
LAMPORT_MIN, LAMPORT_MAX = 10**12, 10**14
KEY_DIGITS = "123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz"


@dataclass
class Event:
    id: str
    type: int
    body: list[F]


def parse_events(b: bytes) -> list[Event]:
    out = []
    for raw in pb_stream_parse(b):
        m = pb_parse(raw)
        if len(m) != 2 or m[0].n != 1 or m[1].wt != 2:
            raise ValueError("events: unexpected format")
        out.append(Event(m[0].v.decode(), m[1].n, pb_parse(m[1].v)))
    return out


def encode_events(evs: list[Event]) -> bytes:
    return pb_stream_encode([pb_encode([S(1, e.id), M(e.type, e.body)]) for e in evs])


def uuid_add(u: str, k: int) -> str:
    x = (int(u.replace("-", ""), 16) + k) % (1 << 128)
    h = f"{x:032X}"
    return f"{h[:8]}-{h[8:12]}-{h[12:16]}-{h[16:20]}-{h[20:]}"


def page_order_key(e: Event) -> str:
    return get_str(get_msg(e.body, 4), 1)


def page_paper_id(e: Event) -> str:
    return get_str(get_msg(e.body, 3), 1)


def _printable(b: bytes) -> str | None:
    try:
        s = b.decode()
    except UnicodeDecodeError:
        return None
    return s if s and not re.search(r"[\x00-\x1f\x7f]", s) else None


def clone_event(ev: Event, ids: dict[str, str], lamport: list[int], now_ms: float, order_key: str | None = None) -> Event:
    """Copy of an event for a new object: replace IDs, new event UUID, clock, Lamport, stamps."""
    def is_stamp(m):
        return m and m[-1].n == 2 and m[-1].wt == 0 and (len(m) == 1 or (len(m) == 2 and m[0].n == 1 and m[0].wt == 0))

    body = []
    for f in ev.body:
        if f.wt == 1 and f.n == 10:
            body.append(F64(10, now_ms)); continue
        if f.wt == 0 and LAMPORT_MIN <= f.v < LAMPORT_MAX:
            lamport[0] += 1; body.append(V(f.n, lamport[0])); continue
        if f.wt != 2:
            body.append(f); continue
        s = _printable(f.v)
        if s is not None:
            if s in ids:
                body.append(S(f.n, ids[s]))
            elif f.n == 11 and UUID_RE.match(s):
                body.append(S(11, str(uuidlib.uuid4()).upper()))
            else:
                body.append(f)
            continue
        try:
            sub = pb_parse(f.v) if f.v else None
        except Exception:  # noqa: BLE001
            sub = None
        if not sub:
            body.append(f); continue
        new_sub = []
        for g in sub:
            if g.wt == 2 and g.n == 1 and _printable(g.v) is not None:
                gs = _printable(g.v)
                if ev.type == T_PAGE and f.n == 4 and order_key is not None:
                    new_sub.append(S(1, order_key)); continue
                new_sub.append(S(1, ids.get(gs, gs))); continue
            if g.wt == 2 and g.n == 2:
                try:
                    st = pb_parse(g.v)
                    if is_stamp(st):
                        new_sub.append(M(2, st[:-1] + [V(2, random.getrandbits(32) or 1)])); continue
                except Exception:  # noqa: BLE001
                    pass
            new_sub.append(g)
        body.append(M(f.n, new_sub))
    out = Event(ids.get(ev.id, ev.id), ev.type, body)
    blob = encode_events([out])
    for old in ids:
        if old.encode() in blob:
            raise ValueError(f"clone: old ID {old} still referenced")
    return out


# ============================================================================ File


@dataclass
class Page:
    page_id: str
    notes_id: str
    paper_id: str
    order_key: str
    strokes: list[StrokeRec] = field(default_factory=list)
    width: float = 595.0
    height: float = 842.0


def _pdf_size(pdf: bytes) -> tuple[float, float] | None:
    m = re.search(rb"/MediaBox\s*\[\s*([-\d.]+)\s+([-\d.]+)\s+([-\d.]+)\s+([-\d.]+)\s*\]", pdf)
    if not m:
        return None
    x0, y0, x1, y1 = map(float, m.groups())
    return abs(x1 - x0), abs(y1 - y0)


class GoodnotesFile:
    def __init__(self, path_or_bytes):
        data = Path(path_or_bytes).read_bytes() if not isinstance(path_or_bytes, (bytes, bytearray)) else bytes(path_or_bytes)
        self.zf = zipfile.ZipFile(io.BytesIO(data))
        self.infos = self.zf.infolist()
        self.files = {i.filename: self.zf.read(i.filename) for i in self.infos}
        self.events = parse_events(self.files["index.events.pb"])

    def pages(self) -> list[Page]:
        papers = {e.id: e for e in self.events if e.type == T_PAPER}
        out = []
        for e in sorted((e for e in self.events if e.type == T_PAGE), key=page_order_key):
            nid = uuid_add(e.id, 1)
            p = Page(e.id, nid, page_paper_id(e), page_order_key(e))
            raw = self.files.get(f"notes/{nid}")
            if raw:
                p.strokes = read_notes(raw)
            # Page size: paper event field 8 {1 w, 2 h} in Goodnotes units (= PDF pt * 11/6);
            # fallback: MediaBox of the paper PDF * 11/6
            pap = papers.get(p.paper_id)
            sz8 = get_msg(pap.body, 8) if pap is not None else None
            if sz8 and get(sz8, 1) and get(sz8, 2):
                p.width = struct.unpack("<f", get(sz8, 1).v)[0]
                p.height = struct.unpack("<f", get(sz8, 2).v)[0]
            elif pap is not None:
                blob = encode_events([pap])
                for name, content in self.files.items():
                    if name.startswith("attachments/") and name.split("/", 1)[1].encode() in blob:
                        sz = _pdf_size(content)
                        if sz:
                            p.width, p.height = sz[0] * 11 / 6, sz[1] * 11 / 6
            out.append(p)
        return out

    def title(self) -> str | None:
        for e in self.events:
            if e.type == T_DOCUMENT:
                t = get_msg(e.body, 2)
                if t and get_str(t, 1):
                    return get_str(t, 1)
        return None


def page_to_svg(p: Page, background: bool = True) -> str:
    parts = []
    for s in sorted((s for s in p.strokes if s.body and not s.deleted), key=lambda s: s.z()):
        try:
            sig, vals = s.geometry()
        except Exception:  # noqa: BLE001
            continue
        d = geometry_svg_d(sig, vals)
        if not d:
            continue
        r, g, b, a = s.color()
        parts.append(f'<path d="{d}" fill="none" stroke="rgb({r*255:.0f},{g*255:.0f},{b*255:.0f})" stroke-opacity="{a:.2f}" '
                     f'stroke-width="{vals[1]:.2f}" stroke-linecap="round" stroke-linejoin="round"/>')
    bg = f'<rect width="{p.width}" height="{p.height}" fill="#fff"/>' if background else ""
    return (f'<svg xmlns="http://www.w3.org/2000/svg" width="{p.width:.0f}" height="{p.height:.0f}" '
            f'viewBox="0 0 {p.width} {p.height}">{bg}{"".join(parts)}</svg>')


def _order_keys_after(base: str, count: int) -> list[str]:
    n = len(KEY_DIGITS)
    return [base + "V" + KEY_DIGITS[k // n] + KEY_DIGITS[k % n] for k in range(count)]


def write_goodnotes(template, pages: list[list[Stroke]], out_path, title: str | None = None,
                    clear_template: bool = True, thumbnail: bytes | None = None) -> Path:
    """Writes strokes into a copy of the template. Page 1 = last template page, further pages = clones of it.

    clear_template: remove existing (non-deleted) strokes from the template page.
    """
    g = GoodnotesFile(template)
    tp = g.pages()
    if not tp:
        raise ValueError("Template has no page")
    tpl_page = tp[-1]
    ev_page = next(e for e in g.events if e.type == T_PAGE and e.id == tpl_page.page_id)
    ev_paper = next(e for e in g.events if e.type == T_PAPER and e.id == tpl_page.paper_id)
    ev_notes = next((e for e in g.events if e.type == T_NOTES and e.id == tpl_page.notes_id), None)
    notes_name = f"notes/{tpl_page.notes_id}"
    if notes_name not in g.files:
        raise ValueError("Template page has no notes file. Please draw a stroke on the page before exporting.")

    # Remove other template pages (otherwise empty pages remain in the document): page, paper and
    # notes events plus everything referencing them, plus notes/search files and index entries
    drop_ids = set()
    for p in tp[:-1]:
        drop_ids |= {p.page_id, p.paper_id, p.notes_id}
    if drop_ids:
        drop_b = [d.encode() for d in drop_ids]
        g.events = [e for e in g.events
                    if e.id not in drop_ids and not any(d in encode_events([e]) for d in drop_b)]
        for p in tp[:-1]:
            for name in (f"notes/{p.notes_id}", f"search/{p.notes_id}"):
                g.files.pop(name, None)
        for idx_name in ("index.notes.pb", "index.search.pb"):
            if idx_name in g.files:
                recs = pb_stream_parse(g.files[idx_name])
                g.files[idx_name] = pb_stream_encode([r for r in recs if not any(d in r for d in drop_b)])
        g.infos = [i for i in g.infos if i.filename in g.files]

    existing = [s for s in tpl_page.strokes]
    strokes_hdr = [s for s in existing if s.body]
    dev_f = next((get(s.header, 8) for s in strokes_hdr if get(s.header, 8)), None)
    device = dev_f.v if dev_f else (get(ev_page.body, 13).v if get(ev_page.body, 13) and get(ev_page.body, 13).wt == 0 else 0)
    f14 = next((get(s.header, 14).v for s in strokes_hdr if get(s.header, 14)), 5381)
    schema = next((get(s.header, 16).v for s in strokes_hdr if get(s.header, 16)), 24)
    seq = [max([get(s.header, 9).v for s in strokes_hdr if get(s.header, 9)] + [0])]
    keep = [s for s in existing if not clear_template or s.deleted or not s.body]
    z0 = max([s.z() for s in keep if s.body] + [-1]) + 1

    def recs_for(strokes: list[Stroke], zstart: int) -> list[bytes]:
        out = []
        for k, s in enumerate(st for st in strokes if st.points):
            seq[0] += 1
            out += list(encode_stroke(s, device, seq[0], f14, schema, zstart + k))
        return out

    files = dict(g.files)
    first = recs_for(pages[0] if pages else [], z0)
    files[notes_name] = pb_stream_encode([b for s in keep for b in s.raw] + first)
    if clear_template:  # remove handwriting recognition data of the old strokes
        sidx = files.get("index.search.pb")
        if sidx is not None:
            recs = pb_stream_parse(sidx)
            files["index.search.pb"] = pb_stream_encode([r for r in recs if get_str(pb_parse(r), 1) != tpl_page.notes_id])

    new_events, notes_idx_add = [], []
    lamport = [max([f.v for e in g.events for f in e.body if f.wt == 0 and LAMPORT_MIN <= f.v < LAMPORT_MAX] + [0])]
    now = time.time() * 1000
    keys = _order_keys_after(tpl_page.order_key, max(0, len(pages) - 1))
    added_files = {}
    for i in range(1, len(pages)):
        pid = str(uuidlib.uuid4()).upper()
        nid = uuid_add(pid, 1)
        ids = {tpl_page.page_id: pid, tpl_page.paper_id: str(uuidlib.uuid4()).upper(), tpl_page.notes_id: nid}
        new_events.append(clone_event(ev_paper, ids, lamport, now)); now += 1
        new_events.append(clone_event(ev_page, ids, lamport, now, keys[i - 1])); now += 1
        recs = recs_for(pages[i], 0)
        if recs:
            if ev_notes is not None:
                new_events.append(clone_event(ev_notes, ids, lamport, now)); now += 1
            added_files[f"notes/{nid}"] = pb_stream_encode(recs)
            notes_idx_add.append(pb_encode([S(1, nid), S(2, f"notes/{nid}")]))

    events = g.events
    if title:
        for e in events:
            if e.type == T_DOCUMENT:
                t = get_msg(e.body, 2)
                if t is not None and get_str(t, 1) is not None:
                    t2 = [S(1, title) if (f.n == 1 and f.wt == 2) else f for f in t]
                    e.body = [M(2, t2) if f.n == 2 else f for f in e.body]
    if new_events or title or drop_ids:
        files["index.events.pb"] = encode_events(events + new_events)
    if notes_idx_add:
        files["index.notes.pb"] = pb_stream_encode(pb_stream_parse(files.get("index.notes.pb", b"")) + notes_idx_add)
    if thumbnail is not None and "thumbnail.jpg" in files:
        files["thumbnail.jpg"] = thumbnail

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(out_path, "w") as z:
        for info in g.infos:
            name = info.filename
            zi = zipfile.ZipInfo(name, date_time=info.date_time)
            zi.compress_type = info.compress_type
            zi.external_attr = info.external_attr
            z.writestr(zi, files[name])
            if name == notes_name:
                for an, ad in added_files.items():
                    zi2 = zipfile.ZipInfo(an, date_time=time.localtime()[:6])
                    zi2.compress_type = zipfile.ZIP_DEFLATED
                    z.writestr(zi2, ad)
        if "index.notes.pb" not in g.files and notes_idx_add:
            z.writestr("index.notes.pb", files["index.notes.pb"], compress_type=zipfile.ZIP_DEFLATED)
    return out_path
