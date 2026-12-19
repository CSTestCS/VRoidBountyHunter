"""Structural scan of one decompressed game file (model, skeleton, animation).

Reports what a format reader needs: the header words, identifier strings
(bone, material and clip names), internal offsets, and where float vectors,
4x4/4x3 matrices, unit quaternions, index buffers and parent-index arrays
sit. It reports positions, counts, strides and value ranges, never whole
buffers.
"""
import re
from collections import Counter

import numpy as np

from .buny import hexdump

STR_RE = re.compile(rb"[A-Za-z_][A-Za-z0-9_ .:/\\|\-]{2,127}(?=\x00)")


def _runs(mask, min_len):
    """(start, length) of True runs in a boolean array."""
    if not len(mask):
        return []
    d = np.diff(np.concatenate(([0], mask.astype(np.int8), [0])))
    s, e = np.flatnonzero(d == 1), np.flatnonzero(d == -1)
    return [(int(a), int(b - a)) for a, b in zip(s, e) if b - a >= min_len]


def _f32(b, align=0):
    n = (len(b) - align) // 4
    return np.frombuffer(b, "<f4", n, align).astype(np.float64)


def header_words(b, n=48):
    out = []
    k = min(len(b), n * 4) // 4
    words = np.frombuffer(b[:k * 4], "<u4") if k else []
    for i, w in enumerate(words[:n]):
        w = int(w)
        f = np.frombuffer(b[i * 4:i * 4 + 4], "<f4")[0]
        notes = []
        if 0 < w < len(b):
            notes.append("offset?" if w % 4 == 0 else "in-range")
        if 1e-4 < abs(f) < 1e4:
            notes.append(f"f32 {f:.5g}")
        if 0x20 <= (w & 0xFF) < 0x7F and all(0x20 <= ((w >> s) & 0xFF) < 0x7F for s in (8, 16, 24)):
            notes.append("ascii " + w.to_bytes(4, "little").decode())
        out.append(f"    +{i * 4:<4} {w:>11}  0x{w:08x}  {' '.join(notes)}")
    return out


def strings(b, limit=500):
    found = [(m.start(), m.group().decode("ascii")) for m in STR_RE.finditer(b)]
    lines = [f"  strings: {len(found)} (showing {min(limit, len(found))})"]
    lines += [f"    @{o:<8} {s}" for o, s in found[:limit]]
    return found, lines


def self_offsets(b):
    """u32 values that point inside the file at 4-aligned positions: pointer tables."""
    if len(b) < 64:
        return []
    w = np.frombuffer(b[:len(b) // 4 * 4], "<u4").astype(np.int64)
    m = (w >= 16) & (w < len(b)) & (w % 4 == 0)
    runs = _runs(m, 4)
    out = [f"  internal-offset-like u32: {int(m.sum())} of {len(w)}; runs of 4+ (pointer tables?):"]
    for s, l in sorted(runs, key=lambda r: -r[1])[:15]:
        vals = w[s:s + l]
        out.append(f"    @{s * 4:<8} {l:>5} values, {vals.min()}..{vals.max()}, ascending {bool(np.all(np.diff(vals) >= 0))}")
    return out


def float_runs(b, min_floats=24, top=25):
    lines = ["  float32 runs (plausible values, 4-byte aligned):"]
    results = []
    for align in (0,):
        v = _f32(b, align)
        if not len(v):
            continue
        a = np.abs(v)
        ok = np.isfinite(v) & ((a == 0) | ((a > 1e-7) & (a < 1e5)))
        runs = [(s, l) for s, l in _runs(ok, min_floats) if np.count_nonzero(v[s:s + l]) > l * 0.3]
        for s, l in sorted(runs, key=lambda r: -r[1])[:top]:
            seg = v[s:s + l]
            stride = guess_stride(seg)
            rows = len(seg) // stride
            m = seg[:rows * stride].reshape(rows, stride)
            rng = ", ".join(f"[{m[:, j].min():.4g},{m[:, j].max():.4g}]" for j in range(min(stride, 16)))
            results.append((s * 4 + align, l, stride))
            lines.append(f"    @{s * 4 + align:<8} {l:>7} floats, stride guess {stride} floats ({stride * 4} B), "
                         f"{rows} rows; column ranges {rng}")
    return results, lines


def guess_stride(seg, kmax=24):
    n = len(seg)
    if n < 8:
        return 1
    x = seg - seg.mean()
    denom = float(np.dot(x, x)) or 1.0
    scores = {}
    for k in range(2, min(kmax, n // 3) + 1):
        scores[k] = float(np.dot(x[:-k], x[k:])) / denom
    if not scores:
        return 1
    best = max(scores.values())
    for k in sorted(scores):
        if scores[k] >= 0.85 * best and best > 0.2:
            return k
    return 1


def matrices(b):
    """4x4 (row- or column-major, with 0,0,0,1) and 4x3 / 3x4 affine transforms."""
    lines = []
    found = {}
    for align in (0,):
        v = _f32(b, align)
        n = len(v)
        if n < 16:
            continue
        idx = np.arange(n - 15)
        col_major = (v[idx + 3] == 0) & (v[idx + 7] == 0) & (v[idx + 11] == 0) & (v[idx + 15] == 1)
        row_major = (v[idx + 12] == 0) & (v[idx + 13] == 0) & (v[idx + 14] == 0) & (v[idx + 15] == 1)
        for name, mask, t_idx, axes in (("4x4 column-major", col_major, (12, 13, 14), ((0, 1, 2), (4, 5, 6), (8, 9, 10))),
                                        ("4x4 row-major", row_major, (3, 7, 11), ((0, 4, 8), (1, 5, 9), (2, 6, 10)))):
            pos = np.flatnonzero(mask)
            good = pos
            for ax in axes:
                nrm = np.sqrt(sum(v[good + k] ** 2 for k in ax))
                good = good[(nrm > 0.01) & (nrm < 100)]
            good = good.tolist()
            if good:
                found[name] = (good, t_idx)
        # 4x3 / 3x4 affine without the last row: orthonormal 3x3 + translation, consecutive at stride 12
        idx12 = np.arange(0, n - 11)
        r = v[idx12[:, None] + np.arange(9)].reshape(-1, 3, 3) if n >= 12 else np.empty((0, 3, 3))
        if len(r):
            rr = np.einsum("nij,nkj->nik", r, r)
            orth = np.all(np.abs(rr - np.eye(3)) < 1e-3, axis=(1, 2))
            pos = np.flatnonzero(orth)
            ps = set(pos.tolist())
            pos = [p for p in pos.tolist() if (p + 12) in ps or (p - 12) in ps]
            if pos:
                found["3x3 rotation + translation (12 floats)"] = (pos, (9, 10, 11))
    chains_by_kind = {}
    for name, (pos, t_idx) in found.items():
        size = 16 if name.startswith("4x4") else 12
        chains, isolated = chain_positions(pos, size)
        chains_by_kind[name] = chains
        n_chain = sum(len(c) for c, _ in chains)
        lines.append(f"  {name}: {n_chain} found in {len(chains)} evenly spaced run(s) "
                     f"(+{len(isolated)} isolated matches)")
        for g, stride in chains[:6]:
            t = np.array([[v[p + t_idx[0]], v[p + t_idx[1]], v[p + t_idx[2]]] for p in g])
            lines.append(f"    run @{g[0] * 4}: {len(g)} matrices, every {stride * 4} bytes, "
                         f"translation x[{t[:, 0].min():.4g},{t[:, 0].max():.4g}] "
                         f"y[{t[:, 1].min():.4g},{t[:, 1].max():.4g}] z[{t[:, 2].min():.4g},{t[:, 2].max():.4g}]")
            for p in g[:3]:
                lines.append("      " + " ".join(f"{x:.4g}" for x in v[p:p + size]))
    return found, (["  matrices:"] + lines if lines else ["  matrices: none found"])


def chain_positions(pos, size, strides=None):
    """Group matrix matches into evenly spaced runs (bone tables).

    Tries several spacings (a matrix can sit inside a larger bone record) and
    takes the longest runs first; matches overlapping a run are dropped.
    """
    strides = strides or [size + k for k in (0, 1, 2, 3, 4, 5, 6, 8, 10, 12, 16, 20, 24, 32, 48)]
    ps = set(int(p) for p in pos)
    cands = []
    for st in strides:
        for p in ps:
            if p - st in ps:
                continue
            run = [p]
            while run[-1] + st in ps:
                run.append(run[-1] + st)
            if len(run) >= 2:
                cands.append((len(run), -st, run))
    cands.sort(reverse=True)
    used, chains = set(), []
    for n, neg_st, run in cands:
        span = set()
        for p in run:
            span.update(range(p, p + size))
        if span & used:
            continue
        used |= span
        chains.append((run, -neg_st))
    isolated = [p for p in ps if p not in used]
    return chains, isolated


def quaternions(b, min_count=8):
    v = _f32(b)
    n = len(v)
    lines = []
    if n < 8:
        return lines
    idx = np.arange(n - 3)
    norm = v[idx] ** 2 + v[idx + 1] ** 2 + v[idx + 2] ** 2 + v[idx + 3] ** 2
    unit = np.abs(norm - 1) < 2e-3
    unit &= ~((np.abs(v[idx]) == 1) | (np.abs(v[idx + 1]) == 1) | (np.abs(v[idx + 2]) == 1))  # skip trivial axis rows
    for stride in (4, 7, 8, 10, 12):
        best = []
        for phase in range(stride):
            m = unit[phase::stride]
            for s, l in _runs(m, min_count):
                best.append((l, phase + s * stride))
        best.sort(reverse=True)
        if best:
            total = sum(l for l, _ in best)
            lines.append(f"  unit quaternions at stride {stride} floats: {len(best)} runs, {total} quats; "
                         f"longest {[(f'@{p * 4}', l) for l, p in best[:5]]}")
    return ["  quaternion runs:"] + (lines or ["    none"])


def index_buffers(b, top=8):
    """u16 triangle lists: distinct indices per triangle, dense use of 0..max.

    Neighbouring float data also looks like "triangles" of random values, so
    runs are cut at several value ceilings and the densest fit is kept.
    """
    lines = ["  u16 index-buffer candidates (triangles, no repeats inside a triangle):"]
    if len(b) < 12:
        return lines
    w = np.frombuffer(b[:len(b) // 2 * 2], "<u2").astype(np.int64)
    found = {}
    for phase in (0, 1, 2):
        t = w[phase:]
        t = t[:len(t) // 3 * 3].reshape(-1, 3)
        distinct = (t[:, 0] != t[:, 1]) & (t[:, 1] != t[:, 2]) & (t[:, 0] != t[:, 2])
        tmax = t.max(axis=1)
        for ceiling in (64, 256, 1024, 4096, 16384, 65535):
            for s_, l in _runs(distinct & (tmax < ceiling), 32):
                seg = t[s_:s_ + l]
                mx = int(seg.max())
                used = len(np.unique(seg))
                if mx > 8 and used > 0.6 * (mx + 1) and l * 3 > 1.5 * used:
                    start = (phase + s_ * 3) * 2
                    key = (start, l)
                    found[key] = (l, start, mx, used)
    # keep the longest non-overlapping runs
    out, taken = [], []
    for l, start, mx, used in sorted(found.values(), reverse=True):
        end = start + l * 6
        if any(start < e and s_ < end for s_, e in taken):
            continue
        taken.append((start, end))
        out.append((l, start, mx, used))
    for l, p, mx, used in out[:top]:
        lines.append(f"    @{p:<8} {l} triangles, max index {mx}, {used} distinct vertices")
    if not out:
        lines.append("    none")
    return lines


def parent_arrays(b, counts, max_hits=20):
    """Arrays of length n where [0] is a root marker and every later value is an earlier index."""
    lines = ["  parent-index array candidates:"]
    hits = []
    for dt, size in (("<i1", 1), ("<i2", 2), ("<i4", 4), ("<u1", 1), ("<u2", 2)):
        for align in range(size):
            k = (len(b) - align) // size
            if k < 3:
                continue
            a = np.frombuffer(b, dt, k, align).astype(np.int64)
            roots = np.flatnonzero((a == -1) | (a == 255 if dt == "<u1" else a == -1) | (a == 65535 if dt == "<u2" else a == -1))
            for n in sorted(set(c for c in counts if 3 <= c <= 1024)):
                for r in roots:
                    if r + n > k:
                        break
                    rest = a[r + 1:r + n]
                    if rest[0] == 0 and np.all((rest >= 0) & (rest < np.arange(1, n))) and len(np.unique(rest)) > 1:
                        hits.append((n, dt, align + r * size, a[r:r + min(n, 40)].tolist()))
                        if len(hits) >= max_hits:
                            break
                if len(hits) >= max_hits:
                    break
    seen = set()
    for n, dt, p, arr in hits:
        if (p, n) in seen:
            continue
        seen.add((p, n))
        lines.append(f"    n={n} {dt} @{p}: {arr}{' …' if n > 40 else ''}")
    if not hits:
        lines.append(f"    none for counts {sorted(set(counts))[:16]}")
    return lines


def chunk_tags(b, limit=40):
    """FourCC-style tags followed by a plausible size (chunked formats)."""
    out = []
    for m in re.finditer(rb"[A-Z][A-Z0-9_]{3}", b):
        p = m.start()
        if p % 4 or p + 8 > len(b):
            continue
        for fmt in ("<I", ">I"):
            size = int.from_bytes(b[p + 4:p + 8], "little" if fmt == "<I" else "big")
            if 0 < size <= len(b) - p - 8:
                out.append(f"@{p} {m.group().decode()} size {size} ({'LE' if fmt == '<I' else 'BE'})")
                break
        if len(out) >= limit:
            break
    return ["  chunk-tag candidates: " + ("; ".join(out) if out else "none")]


def packed_quaternions(b):
    """Quantised rotation keys: 4 x int16 / 32767 or 4 x half-float of unit length."""
    lines = []
    for dt, scale, label in (("<i2", 32767.0, "int16/32767"), ("<f2", 1.0, "half-float")):
        k = len(b) // 2
        if k < 32:
            continue
        v = np.frombuffer(b[:k * 2], dt).astype(np.float64)
        v = np.where(np.isfinite(v), v, 9.0) / scale
        idx = np.arange(len(v) - 3)
        norm = v[idx] ** 2 + v[idx + 1] ** 2 + v[idx + 2] ** 2 + v[idx + 3] ** 2
        unit = np.abs(norm - 1) < 3e-3
        best = []
        for stride in (4, 6, 8):
            for phase in range(stride):
                for s_, l in _runs(unit[phase::stride], 12):
                    best.append((l, stride, (phase + s_ * stride) * 2))
        best.sort(reverse=True)
        if best:
            lines.append(f"    {label}: {len(best)} runs, longest {[(f'@{p}', l, f'stride {st}') for l, st, p in best[:5]]}")
    return ["  packed quaternion runs:"] + (lines or ["    none"])


def hashed_names(b, names):
    """Look for hashes of the model's bone names in this file (animations often
    refer to bones by hash)."""
    from .hashes import HASHES
    if not names:
        return []
    w32 = set(np.frombuffer(b[:len(b) // 4 * 4], "<u4").tolist())
    w64 = set(np.frombuffer(b[:len(b) // 8 * 8], "<u8").tolist()) if len(b) >= 8 else set()
    hits = Counter()
    for nm in names[:512]:
        for variant in dict.fromkeys((nm, nm.lower())):
            vb = variant.encode()
            for hname, h in HASHES.items():
                hv = h(vb)
                if hv in w32 or hv in w64:
                    hits[(hname, "lower" if variant != nm else "asis")] += 1
    if not hits:
        return ["  bone-name hashes from the model: none found in this file"]
    return ["  bone-name hashes from the model found here: "
            + ", ".join(f"{h} ({v}) x{c}" for (h, v), c in hits.most_common(5))]


def edge_samples(b, runs):
    """Bytes at the start and just past the end of the longest float runs:
    packed vertex attributes (bone indices/weights, normals) sit there."""
    lines = []
    for start, length, stride in sorted(runs, key=lambda r: -r[1])[:3]:
        end = start + length * 4
        lines.append(f"  bytes at float run @{start} (stride {stride * 4} B):")
        lines.append(hexdump(b[start:start + 96], start))
        lines.append(f"  bytes just after it @{end}:")
        lines.append(hexdump(b[end:end + 96], end))
    return lines


def scan(name, b, extra_counts=(), bone_names=None):
    # Arbitrary bytes are read as numbers on purpose; NaN/inf are expected.
    with np.errstate(all="ignore"):
        return _scan(name, b, extra_counts, bone_names)


def _scan(name, b, extra_counts=(), bone_names=None):
    lines = [f"\n### {name}  ({len(b)} bytes)", "  first 256 bytes:", hexdump(b[:256]), "  header words:"]
    lines += header_words(b)
    found, sl = strings(b)
    lines += sl
    lines += self_offsets(b)
    runs, fl = float_runs(b)
    lines += fl
    lines += edge_samples(b, runs)
    lines += chunk_tags(b)
    mats, ml = matrices(b)
    lines += ml
    lines += quaternions(b)
    lines += packed_quaternions(b)
    lines += hashed_names(b, bone_names)
    lines += index_buffers(b)
    # Candidate bone counts: clusters of strings, matrix group sizes, header words.
    counts = set(extra_counts)
    if found:
        offs = [o for o, _ in found]
        cluster = 1
        for a, c in zip(offs, offs[1:]):
            if c - a < 80:
                cluster += 1
            else:
                counts.add(cluster); cluster = 1
        counts.add(cluster)
    for pos, _ in mats.values():
        counts.add(len(pos))
    hw = np.frombuffer(b[:min(len(b), 256) // 4 * 4], "<u4")
    counts |= {int(x) for x in hw if 3 <= x <= 512}
    lines += parent_arrays(b, counts)
    return lines


def _entropy(b):
    if not b:
        return 0.0
    c = np.bincount(np.frombuffer(b, np.uint8), minlength=256).astype(np.float64)
    p = c[c > 0] / len(b)
    return float(-(p * np.log2(p)).sum())


def bulk_mask(b, min_floats=64):
    """Byte mask of bulk data: long float runs, triangle lists, keyframe
    runs and high-entropy (compressed/texture) blocks."""
    m = np.zeros(len(b), bool)
    v = _f32(b)
    if len(v):
        a = np.abs(v)
        ok = np.isfinite(v) & ((a == 0) | ((a > 1e-7) & (a < 1e5)))
        for s_, l in _runs(ok, min_floats):
            if np.count_nonzero(v[s_:s_ + l]) > l * 0.3:
                m[s_ * 4:(s_ + l) * 4] = True
    w = np.frombuffer(b[:len(b) // 2 * 2], "<u2").astype(np.int64)
    for phase in (0, 1, 2):
        t = w[phase:]
        t = t[:len(t) // 3 * 3].reshape(-1, 3)
        if not len(t):
            continue
        distinct = (t[:, 0] != t[:, 1]) & (t[:, 1] != t[:, 2]) & (t[:, 0] != t[:, 2])
        for ceiling in (256, 4096, 65535):
            for s_, l in _runs(distinct & (t.max(axis=1) < ceiling), 128):
                seg = t[s_:s_ + l]
                if len(np.unique(seg)) > 0.6 * (seg.max() + 1):
                    m[(phase + s_ * 3) * 2:(phase + (s_ + l) * 3) * 2] = True
    for off in range(0, len(b) - 255, 256):
        if _entropy(b[off:off + 256]) > 7.3:
            m[off:off + 256] = True
    return m


def structure_map(b, cap=24 << 10):
    """The file as segments: structural bytes in hex (up to `cap` bytes),
    bulk data as one summary line each."""
    with np.errstate(all="ignore"):
        m = bulk_mask(b)
    lines = ["  structure map (structural bytes in hex, bulk data summarised):"]
    shown = 0
    i = 0
    n = len(b)
    while i < n:
        j = i
        while j < n and m[j] == m[i]:
            j += 1
        if m[i]:
            seg = b[i:j]
            lines.append(f"    [{i}..{j}) bulk, {j - i} bytes, entropy {_entropy(seg[:65536]):.2f}")
        else:
            if shown < cap:
                take = min(j - i, cap - shown)
                lines.append(hexdump(b[i:i + take], i))
                if take < j - i:
                    lines.append(f"    … {j - i - take} more structural bytes to {j}")
                shown += take
            else:
                lines.append(f"    [{i}..{j}) structural, {j - i} bytes (over the hex budget)")
        i = j
    return lines
