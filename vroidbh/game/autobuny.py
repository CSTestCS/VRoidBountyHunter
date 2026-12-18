"""Work out a .buny archive's layout from its own contents.

Nothing about the record layout is assumed except that a table of fixed-size
records sits in one of the regions the header points at. Every choice is
scored against the data and reported with its evidence, so a wrong guess
shows up in the report instead of being silently trusted.
"""
import re
import struct
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .buny import read_header, hexdump, HEADER_SIZE
from .codecs import try_all
from .hashes import HASHES, variants

ENTRY_SIZES = (40, 20, 24, 32, 48, 16, 56, 64, 28, 36)
MULTS = (1, 16, 512, 2048, 4096)
PATH_RE = re.compile(rb"[A-Za-z0-9_\-]+(?:[/\\][A-Za-z0-9_.\-]+)+\.[A-Za-z0-9]{1,6}")
IDENT_RE = re.compile(rb"(?<![\x21-\x7e])[A-Za-z0-9_./\\\-]{1,255}(?=\x00)")


@dataclass(eq=False)
class Column:
    off: int
    width: int
    values: np.ndarray  # uint64

    def overlaps(self, other):
        return other is not None and self.off < other.off + other.width and other.off < self.off + self.width

    @property
    def label(self):
        return f"+{self.off} u{self.width * 8}"


@dataclass
class Layout:
    path: Path
    size: int
    header: list
    regions: dict
    data_start: int
    table: tuple = None  # (start, end, entry_size)
    count: int = 0
    raw: np.ndarray = None  # (count, entry) uint8
    offset: tuple = None  # (Column, base, mult)
    csize: Column = None
    usize: Column = None
    names: list = None
    name_method: str = None
    codec_counts: Counter = field(default_factory=Counter)
    codec_order: list = field(default_factory=list)
    notes: list = field(default_factory=list)
    strings: dict = None  # offset -> str (scanned)

    def note(self, s):
        self.notes.append(s)

    # ---- per-record access -------------------------------------------
    def data_pos(self, i):
        col, base, mult = self.offset
        return int(base + int(col.values[i]) * mult)

    def comp_size(self, i):
        if self.csize is not None:
            return int(self.csize.values[i])
        return None

    def uncomp_size(self, i):
        if self.usize is not None:
            return int(self.usize.values[i])
        return None


def columns(raw):
    n, e = raw.shape
    cols = []
    for width, dt in ((8, "<u8"), (4, "<u4"), (2, "<u2")):
        for off in range(0, e - width + 1, width):
            v = raw[:, off:off + width].copy().view(dt).ravel().astype(np.uint64)
            cols.append(Column(off, width, v))
    return cols


def open_layout(path):
    path = Path(path)
    size = path.stat().st_size
    with open(path, "rb") as f:
        q, _ = read_header(f)
    bounds = sorted({v for v in q if HEADER_SIZE <= v <= size} | {HEADER_SIZE})
    regions = {(a, b): b - a for a, b in zip(bounds, bounds[1:])}
    return Layout(path, size, q, regions, bounds[-1])


# ---- table and data columns ----------------------------------------------
def data_bases(lay):
    """Where relative offsets might be counted from: the header's data start,
    its usual alignments, and the first non-zero byte after it."""
    if getattr(lay, "_bases", None) is None:
        bases = {0, lay.data_start}
        for al in (16, 512, 2048, 4096, 65536):
            bases.add(-(-lay.data_start // al) * al)
        with open(lay.path, "rb") as f:
            f.seek(lay.data_start)
            chunk = f.read(1 << 20)
        nz = len(chunk) - len(chunk.lstrip(b"\0"))
        if nz < len(chunk):
            bases.add(lay.data_start + nz)
        lay._bases = sorted(b for b in bases if b < lay.size)
    return lay._bases


def find_offset_columns(lay, cols, n):
    """All (score, column, base, mult, frac, uniq, spread) that could be data offsets."""
    data_len = max(1, lay.size - lay.data_start)
    out = []
    for c in cols:
        if c.width == 2:
            continue
        v = c.values.astype(np.float64)
        uniq = len(np.unique(c.values)) / n
        if uniq < 0.3:
            continue
        for base in data_bases(lay):
            for mult in MULTS:
                pos = base + v * mult
                frac = float(np.mean((pos >= lay.data_start) & (pos < lay.size)))
                if frac > 0.95:
                    spread = float((pos.max() - pos.min()) / data_len)
                    out.append((frac * uniq * min(1.0, spread * 2), c, base, mult, frac, uniq, spread))
    out.sort(key=lambda t: t[0], reverse=True)
    return out


def find_size_columns(lay, cols, n, offcol):
    col, base, mult = offcol
    pos = base + col.values.astype(np.float64) * mult
    order = np.argsort(pos, kind="stable")
    sp = pos[order]
    nxt = np.empty_like(sp)
    # next *different* offset (duplicates share data)
    uniq_pos = np.unique(sp)
    idx = np.searchsorted(uniq_pos, sp, side="right")
    nxt = np.where(idx < len(uniq_pos), uniq_pos[np.minimum(idx, len(uniq_pos) - 1)], lay.size)
    gap = np.empty(n)
    gap[order] = nxt - sp
    data_len = lay.size - lay.data_start
    cands = []
    for c in cols:
        if c.overlaps(col):
            continue
        v = c.values.astype(np.float64)
        if v.max() == 0 or np.mean(v > 0) < 0.3:
            continue
        # zero-size records (folders, empty files) fit anywhere
        fits = float(np.mean(v <= gap + 64))
        u_pos, first = np.unique(pos, return_index=True)
        cover = float(v[first].sum() / data_len) if data_len else 0
        tight = float(np.mean(gap - v < 4096))
        cands.append((fits, tight, cover, c))
    cands.sort(key=lambda t: (t[0] > 0.97, 0.5 < t[2] < 1.05, t[1], t[0]), reverse=True)
    csize = cands[0] if cands and cands[0][0] > 0.9 else None
    usizes = []
    if csize:
        cv = csize[3].values.astype(np.float64)
        logc = np.log1p(cv)
        for c in cols:
            if c.overlaps(col) or c.overlaps(csize[3]) or c.values.max() == 0:
                continue
            v = c.values.astype(np.float64)
            nz = (cv > 0) & (v > 0)
            if nz.sum() < 4 or v.max() >= 2 ** 32:
                continue
            ratio = float(np.median(v[nz] / cv[nz]))
            # Real unpacked sizes track stored sizes closely (on a log scale).
            lv = np.log1p(v)
            corr = float(np.corrcoef(logc[nz], lv[nz])[0, 1]) if np.std(lv[nz]) > 0 and np.std(logc[nz]) > 0 else 0.0
            ge = float(np.mean(v >= cv))
            if corr > 0.5 and 0.9 <= ratio < 1000:
                usizes.append(((round(corr, 2), ge, c.width >= 4), c, ratio))
        usizes.sort(key=lambda t: t[0], reverse=True)
    usize = usizes[0] if usizes else None
    return csize, usize, gap, usizes


def _decode_rate(f, raw, offset, csize, usize, k=16, with_oodle=False, cache=None):
    """Fraction of sampled records that decompress cleanly under a layout guess."""
    col, base, mult = offset
    n = len(raw)
    if csize is None:
        return 0.0
    cs = csize.values
    # small files only: a wrong guess costs little time
    idx = [i for i in np.linspace(0, n - 1, min(n, 256)).astype(int) if 0 < int(cs[i]) < (2 << 20)][:k]
    if not idx:
        return 0.0
    ok = 0
    cache = {} if cache is None else cache
    for i in idx:
        key = (int(base + int(col.values[i]) * mult), int(cs[i]))
        if key not in cache:
            f.seek(key[0])
            cache[key] = f.read(key[1])
        blob = cache[key]
        us = int(usize.values[i]) if usize is not None else None
        if us is not None and us == len(blob):
            continue  # "stored" proves nothing about the layout
        unchecked = () if us is not None else ("deflate", "lz4-block")
        for skip in SKIPS:
            codec, _ = try_all(blob[skip:], us, exclude=unchecked, with_oodle=with_oodle)
            if codec and codec != "stored":
                ok += 1
                break
    return ok / len(idx)


def choose_table(lay, f, with_oodle=False):
    """Try each header region and record size; keep the layout the data supports.

    Heuristics rank the guesses; the best few are then checked by actually
    decompressing sample records, which settles ties between columns that
    all look like offsets or sizes.
    """
    tried, cands = [], []
    for (a, b), length in lay.regions.items():
        if a >= lay.data_start or length < 64:
            continue
        f.seek(a)
        blob = f.read(length)
        for e in ENTRY_SIZES:
            if length % e or length // e < 4:
                continue
            n = length // e
            raw = np.frombuffer(blob, np.uint8).reshape(n, e)
            cols = columns(raw)
            offs = find_offset_columns(lay, cols, n)
            if not offs:
                tried.append(f"region [{a},{b}) as {e}-byte records: no data-offset column")
                continue
            for score, c, base, mult, frac, uniq, spread in offs[:12]:
                csize, usize, _, usizes = find_size_columns(lay, cols, n, (c, base, mult))
                size_score = csize[0] * (1.0 if 0.3 < csize[2] < 1.1 else 0.5) if csize else 0
                total = score + size_score + (0.2 if usize else 0) + 0.05 * min(spread, 1)
                desc = (f"region [{a},{b}) as {e}-byte records ({n}): offset {c.label} base {base} x{mult} "
                        f"in-data {frac:.3f} unique {uniq:.3f} spread {spread:.3f}; "
                        f"size {csize[3].label + f' fits {csize[0]:.3f} cover {csize[2]:.3f}' if csize else 'none'}; "
                        f"unpacked size {usize[1].label + f' ratio {usize[2]:.2f}' if usize else 'none'}")
                cands.append([total, desc, (a, b, e), n, raw, (c, base, mult),
                              csize[3] if csize else None, usize[1] if usize else None,
                              [u[1] for u in usizes[:6]]])
    cands.sort(key=lambda t: t[0], reverse=True)
    cache = {}
    for cand in cands[:10]:
        best_rate, best_u = -1.0, cand[7]
        for u in cand[8] + [None]:
            rate = _decode_rate(f, cand[4], cand[5], cand[6], u, with_oodle=with_oodle, cache=cache)
            if rate > best_rate + 1e-9:  # ties keep the earlier option: a size column beats none
                best_rate, best_u = rate, u
        cand[7] = best_u
        cand[0] += 3 * best_rate
        cand[1] += (f"; sample decode rate {best_rate:.2f} with unpacked size "
                    f"{best_u.label if best_u is not None else 'none'}")
    cands.sort(key=lambda t: t[0], reverse=True)
    for cand in cands[:25]:
        tried.append(f"{cand[1]} -> score {cand[0]:.3f}")
    for t in tried:
        lay.note("table candidate: " + t)
    if not cands:
        return False
    _, _, lay.table, lay.count, lay.raw, lay.offset, lay.csize, lay.usize, _ = cands[0]
    return True


# ---- names ----------------------------------------------------------------
def scan_strings(lay, f, data_head=64 << 20, data_tail=32 << 20, progress=lambda m: None):
    """Strings in the header regions (identifiers) and path-like strings in the data."""
    found = {}
    for (a, b) in lay.regions:
        if a >= lay.data_start:
            continue
        f.seek(a)
        blob = f.read(b - a)
        for m in IDENT_RE.finditer(blob):
            found[a + m.start()] = m.group().decode("ascii")
    for start, length in ((lay.data_start, data_head), (max(lay.data_start, lay.size - data_tail), data_tail)):
        f.seek(start)
        blob = f.read(min(length, lay.size - start))
        for m in PATH_RE.finditer(blob):
            found.setdefault(start + m.start(), m.group().decode("ascii"))
    lay.strings = found
    return found


def names_by_offset_column(lay, cols):
    starts = np.array(sorted(lay.strings), dtype=np.float64)
    if not len(starts):
        return None
    bases = set(data_bases(lay)) | {a for (a, b) in lay.regions}
    best = None
    for c in cols:
        v = c.values.astype(np.float64)
        for base in bases:
            for pre in (0, 1, 2, 4):
                pos = base + v + pre
                hit = np.isin(pos, starts)
                frac = float(hit.mean())
                if frac > 0.8:
                    names = [lay.strings.get(int(p)) for p in pos]
                    distinct = len(set(names)) / len(names)
                    if distinct > 0.3 and (best is None or frac * distinct > best[0]):
                        best = (frac * distinct, c, base, pre, names, frac, distinct)
    return best


def names_by_hash(lay, cols, sample=400):
    paths = sorted({s for s in lay.strings.values() if "/" in s and "." in s})
    if not paths:
        return None
    rng = np.random.default_rng(0)
    smp = [paths[i] for i in rng.choice(len(paths), min(sample, len(paths)), replace=False)]
    colsets = {}
    for c in cols:
        if c.width >= 4:
            colsets[(c.label, "full")] = set(int(x) for x in c.values)
            if c.width == 8:
                colsets[(c.label, "low32")] = set(int(x) & 0xFFFFFFFF for x in c.values)
                colsets[(c.label, "high32")] = set(int(x) >> 32 for x in c.values)
    hits = Counter()
    for p in smp:
        for vname, vb in variants(p).items():
            for hname, h in HASHES.items():
                hv = h(vb)
                for key, s in colsets.items():
                    if hv in s:
                        hits[(hname, vname, key)] += 1
    if not hits:
        return None
    (hname, vname, key), cnt = hits.most_common(1)[0]
    if cnt < max(5, 0.05 * len(smp)):
        return None
    col = next(c for c in cols if c.label == key[0])
    part = key[1]
    lookup = {}
    h = HASHES[hname]
    for p in paths:
        hv = h(variants(p)[vname])
        lookup.setdefault(hv, p)
    vals = [int(x) for x in col.values]
    if part == "low32":
        vals = [x & 0xFFFFFFFF for x in vals]
    elif part == "high32":
        vals = [x >> 32 for x in vals]
    names = [lookup.get(x) for x in vals]
    frac = sum(n is not None for n in names) / len(names)
    return (frac, f"{hname} of {vname} names in column {key[0]} ({part})", names, hits.most_common(5))


def names_adjacent(lay, f):
    """Names stored right before or at the start of each file's data."""
    at, before = [], []
    for i in range(lay.count):
        p = lay.data_pos(i)
        f.seek(max(0, p - 300))
        b = f.read(300 + 300)
        k = min(300, p)
        m = re.match(rb"([A-Za-z0-9_\-]+(?:[/\\][A-Za-z0-9_.\-]+)+\.[A-Za-z0-9]{1,6})\x00", b[k:])
        at.append(m.group(1).decode() if m else None)
        m2 = None
        for mm in PATH_RE.finditer(b[:k]):
            if k - mm.end() <= 16:
                m2 = mm
        before.append(m2.group().decode() if m2 else None)
    best = max((("at data start", at), ("just before data", before)),
               key=lambda t: sum(x is not None for x in t[1]))
    frac = sum(x is not None for x in best[1]) / max(1, lay.count)
    return (frac, best[0], best[1]) if frac > 0.5 else None


def names_by_tree(lay, cols, comp_names):
    """Names are path components; find a parent-index column and join them.

    A real parent column has varied values, builds paths several levels
    deep, points only at folder-like records (no extension) and gives
    unique full paths.
    """
    n = lay.count
    best = None
    for c in cols:
        v = c.values
        root = (v == 0xFFFFFFFF) | (v == 0xFFFFFFFFFFFFFFFF) | (v == 0xFFFF) | (v == np.arange(n))
        if not np.all(root | (v < n)) or root.sum() == 0 or root.sum() == n:
            continue
        targets = set(int(x) for x in v[~root])
        if len(targets) < 2:
            continue
        paths, depths, ok = [], [], True
        for i in range(n):
            parts, j, depth = [], i, 0
            while True:
                parts.append(comp_names[j] or "?")
                if root[j]:
                    break
                j = int(v[j]); depth += 1
                if depth > 64:
                    ok = False; break
            if not ok:
                break
            paths.append("/".join(reversed(parts)))
            depths.append(depth)
        if not ok:
            continue
        unique = len(set(paths)) / n
        dir_targets = np.mean([("." not in (comp_names[t] or "")) for t in targets])
        rooted = np.mean([p.startswith(("data/", "compiledshaders/")) or "/data/" in p for p in paths])
        score = unique * dir_targets * (1 + min(np.mean(depths), 5) / 5) * (0.5 + 0.5 * rooted)
        if best is None or score > best[0]:
            best = (score, c, paths, unique, dir_targets, rooted)
    return best


def names_in_order(lay):
    pathlike = [(o, s) for o, s in sorted(lay.strings.items()) if o < lay.data_start and "." in s]
    if len(pathlike) == lay.count:
        return [s for _, s in pathlike]
    return None


def resolve_names(lay, f):
    cols = columns(lay.raw)
    r = names_by_offset_column(lay, cols)
    if r:
        _, c, base, pre, names, frac, distinct = r
        method = f"string offsets in column {c.label}, base {base}, prefix {pre} (match {frac:.3f}, distinct {distinct:.3f})"
        if sum("/" in (x or "") for x in names) < 0.3 * len(names):
            t = names_by_tree(lay, cols, names)
            if t and t[3] > 0.9 and t[4] > 0.8:
                lay.names, lay.name_method = t[2], method + (
                    f"; joined as a tree via parent column {t[1].label} (unique {t[3]:.3f}, "
                    f"parents are folders {t[4]:.3f}, rooted in data/ {t[5]:.3f})")
                return
            lay.note("names look like path components but no parent column joined them")
        lay.names, lay.name_method = names, method
        return
    lay.note("no column points at string starts")
    r = names_by_hash(lay, cols)
    if r:
        lay.note(f"best hash matches: {r[3]}")
        if r[0] > 0.3:
            lay.names, lay.name_method = r[2], f"{r[1]}; {r[0]:.3f} of records named"
            return
    else:
        lay.note("no filename hash matched any column")
    r = names_adjacent(lay, f)
    if r:
        lay.names, lay.name_method = r[2], f"names stored {r[1]} ({r[0]:.3f})"
        return
    r = names_in_order(lay)
    if r:
        lay.names, lay.name_method = r, "strings in table order (unverified until content check)"


# ---- decoding -------------------------------------------------------------
SKIPS = (0, 4, 8, 12, 16, 24, 32)


def read_entry(lay, f, i, with_oodle=False, max_bytes=256 << 20):
    """Return (codec, data) for record i, or (None, info)."""
    p = lay.data_pos(i)
    cs, us = lay.comp_size(i), lay.uncomp_size(i)
    if cs is None:
        return None, "no size column"
    if cs > max_bytes or (us or 0) > max_bytes:
        return None, f"too large ({cs}/{us})"
    f.seek(p)
    blob = f.read(cs)
    order = lay.codec_order
    errors = {}
    for skip in SKIPS:
        codec, out = try_all(blob[skip:], us, order=order, with_oodle=with_oodle)
        if codec:
            return (codec if skip == 0 else f"{codec}@+{skip}"), out
        if skip == 0:
            errors = out
    if us is None:
        return None, errors
    # Maybe the "unpacked size" column is something else: accept any clean decode.
    codec, out = try_all(blob, None, order=[c for c in order if c != "lzma-raw"], with_oodle=with_oodle,
                         exclude=("lzma-raw", "lz4-block", "oodle", "deflate"))
    if codec and codec != "stored":
        return f"{codec}(size {len(out)} != {us})", out
    return None, errors


def sample_codecs(lay, f, k=300, with_oodle=False):
    idx = np.unique(np.linspace(0, lay.count - 1, min(k, lay.count)).astype(int))
    counts, fails = Counter(), []
    for i in idx:
        if lay.comp_size(int(i)) == 0:
            counts["empty"] += 1
            continue
        codec, out = read_entry(lay, f, int(i), with_oodle)
        counts[codec.split("(")[0] if codec else "FAILED"] += 1
        if codec is None and len(fails) < 12:
            p = lay.data_pos(int(i))
            f.seek(p)
            fails.append((int(i), p, lay.comp_size(int(i)), lay.uncomp_size(int(i)), f.read(32).hex(" "), out))
    lay.codec_counts = counts
    lay.codec_order = [c.split("@")[0] for c, _ in counts.most_common() if c not in ("FAILED", "stored", "empty")]
    return fails


def verify_names(lay, f, limit=60):
    """Decode some .dds / .png files and check their signatures."""
    if not lay.names:
        return "no names to verify"
    checks = {".dds": b"DDS ", ".png": b"\x89PNG"}
    res = Counter()
    for ext, magic in checks.items():
        idx = [i for i, nm in enumerate(lay.names) if nm and nm.lower().endswith(ext)][:limit]
        for i in idx:
            codec, out = read_entry(lay, f, i)
            if codec is None:
                res[f"{ext} undecodable"] += 1
            elif out[:4] == magic:
                res[f"{ext} signature OK"] += 1
            else:
                res[f"{ext} signature WRONG"] += 1
    return dict(res) or "no .dds/.png names to check"


def analyse(path, progress=lambda m: None, with_oodle=False):
    lay = open_layout(path)
    with open(path, "rb") as f:
        progress(f"{lay.path.name}: finding the file table…")
        if not choose_table(lay, f, with_oodle):
            lay.note("no record table found")
            return lay
        progress(f"{lay.path.name}: finding file names…")
        scan_strings(lay, f)
        resolve_names(lay, f)
        progress(f"{lay.path.name}: testing compression…")
        lay.fails = sample_codecs(lay, f, with_oodle=with_oodle)
        lay.verify = verify_names(lay, f)
    return lay
