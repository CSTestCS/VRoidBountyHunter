"""Structural analysis of the game's .buny archives.

Known layout (from player reports):
  0x00  16 bytes  magic "BunyArchTheForge"
  0x10  u64 x 8   header fields; [2] = 80 (table start), then three region
                  boundaries: table end, a small block, a third region end.
In both known archives the table length divides by 40, so the table
probably holds 40-byte file records.

This module only measures structure (field statistics, magic bytes, string
regions). It doesn't read out game content beyond file names.
"""
import math
import re
import struct
from collections import Counter
from pathlib import Path

import numpy as np

MAGIC = b"BunyArchTheForge"
HEADER_SIZE = 80

# First bytes of common compressed and asset formats.
SIGNATURES = [
    ("zstd", lambda b: b[:4] == b"\x28\xb5\x2f\xfd"),
    ("lz4-frame", lambda b: b[:4] == b"\x04\x22\x4d\x18"),
    ("gzip", lambda b: b[:2] == b"\x1f\x8b"),
    ("zlib", lambda b: len(b) > 1 and b[0] == 0x78 and b[1] in (0x01, 0x5e, 0x9c, 0xda)),
    ("oodle?", lambda b: len(b) > 1 and b[0] in (0x8c, 0xcc, 0x0c, 0x4c) and b[1] in (0x05, 0x06, 0x07, 0x0a, 0x0b, 0x0c)),
    ("DDS", lambda b: b[:4] == b"DDS "),
    ("PNG", lambda b: b[:4] == b"\x89PNG"),
    ("RIFF", lambda b: b[:4] == b"RIFF"),
    ("zero", lambda b: b[:8] == b"\0" * 8),
]


def signature(b):
    for name, test in SIGNATURES:
        if test(b):
            return name
    return "other"


def entropy(b):
    if not b:
        return 0.0
    c = Counter(b)
    n = len(b)
    return -sum(v / n * math.log2(v / n) for v in c.values())


def hexdump(b, base=0, width=16):
    out = []
    for i in range(0, len(b), width):
        row = b[i:i + width]
        asc = "".join(chr(c) if 32 <= c < 127 else "." for c in row)
        out.append(f"  {base + i:08x}  {row.hex(' '):<{width * 3}} {asc}")
    return "\n".join(out)


def read_header(f):
    f.seek(0)
    h = f.read(HEADER_SIZE)
    if h[:16] != MAGIC:
        raise ValueError(f"not a Buny archive (magic {h[:16]!r})")
    return list(struct.unpack_from("<8Q", h, 16)), h


def column_stats(table, size, entry, file_size, regions):
    """Statistics for each aligned u32 and u64 column of a table of records."""
    n = len(table) // entry
    raw = np.frombuffer(table[:n * entry], dtype=np.uint8).reshape(n, entry)
    lines = []
    for width, dt in ((8, "<u8"), (4, "<u4")):
        for off in range(0, entry - width + 1, width):
            col = raw[:, off:off + width].copy().view(dt).ravel().astype(np.float64)
            if n == 0:
                continue
            inc = float(np.mean(np.diff(col) >= 0)) if n > 1 else 1.0
            in_file = float(np.mean(col < file_size))
            notes = []
            if inc > 0.99:
                notes.append("ascending")
            if col.max() == 0:
                notes.append("always 0")
            if len(np.unique(col)) == n:
                notes.append("unique")
            for rname, (a, b) in regions.items():
                if np.mean((col >= a) & (col < b)) > 0.95:
                    notes.append(f"points into {rname}")
                if np.mean(col < (b - a)) > 0.99 and col.max() > 0 and rname != "data":
                    notes.append(f"fits {rname} length")
            if in_file > 0.99 and col.max() > file_size // 4:
                notes.append("could be a data offset")
            lines.append(f"    +{off:<2} u{width * 8:<2} min {int(col.min()):>12} max {int(col.max()):>14} "
                         f"distinct {len(np.unique(col)):>6} ascending {inc:4.2f} "
                         f"<filesize {in_file:4.2f}  {', '.join(notes)}")
    return lines


def probe_offsets(f, table, entry, file_size, count=300):
    """For each u64 column that could be an offset, what's at those offsets?"""
    n = min(len(table) // entry, count)
    lines = []
    for off in range(0, entry - 7, 8):
        vals = [struct.unpack_from("<Q", table, i * entry + off)[0] for i in range(n)]
        if not vals or max(vals) == 0 or any(v >= file_size for v in vals):
            continue
        sigs, ents = Counter(), []
        for v in vals:
            f.seek(v)
            b = f.read(256)
            sigs[signature(b)] += 1
            ents.append(entropy(b))
        lines.append(f"    column +{off}: {dict(sigs.most_common(6))}, mean entropy {np.mean(ents):.2f}")
        # Also the 16 bytes at the first few offsets, for the compression header.
        for v in vals[:4]:
            f.seek(v)
            lines.append(f"      @{v}: {f.read(16).hex(' ')}")
    return lines


def strings_region(b, limit=60):
    parts = [p for p in b.split(b"\0") if p]
    printable = [p for p in parts if all(32 <= c < 127 for c in p)]
    lines = [f"    NUL-separated pieces: {len(parts)}, printable: {len(printable)}"]
    lines += ["    " + p.decode("ascii") for p in printable[:limit]]
    return lines


def analyze_archive(path, entry_sizes=(20, 40)):
    path = Path(path)
    size = path.stat().st_size
    out = [f"== {path.name}  ({size} bytes)"]
    with open(path, "rb") as f:
        q, h = read_header(f)
        out.append("header:")
        out.append(hexdump(h))
        out.append("header u64 fields (after magic): " + ", ".join(str(v) for v in q))

        bounds = sorted({v for v in q if 0 < v <= size} | {HEADER_SIZE})
        regions = {}
        for a, b in zip(bounds, bounds[1:]):
            regions[f"[{a},{b})"] = (a, b)
        last = bounds[-1]
        regions["data"] = (last, size)
        out.append("regions between header offsets: "
                   + ", ".join(f"{k} {b - a} bytes" for k, (a, b) in regions.items()))

        for name, (a, b) in regions.items():
            if name == "data":
                continue
            f.seek(a)
            blob = f.read(min(b - a, 32 << 20))
            out.append(f"\n-- region {name}: {b - a} bytes, entropy {entropy(blob[:65536]):.2f}")
            out.append("  first bytes:")
            out.append(hexdump(blob[:256], a))
            if b - a > 256:
                out.append("  last bytes:")
                out.append(hexdump(blob[-96:], b - 96))
            sizes = [e for e in (8, 12, 16, 20, 24, 28, 32, 36, 40, 48, 56, 64) if (b - a) % e == 0]
            out.append(f"  record sizes that divide it evenly: {sizes}")
            for e in entry_sizes:
                if (b - a) % e == 0 and (b - a) // e > 4:
                    out.append(f"  as {e}-byte records ({(b - a) // e} records), column stats:")
                    out += column_stats(blob, b - a, e, size, regions)
                    out.append(f"  as {e}-byte records, what the offset-like columns point at:")
                    out += probe_offsets(f, blob, e, size)
            nul = blob.count(b"\0")
            if nul and (b - a) < (8 << 20):
                out.append(f"  string check ({nul} NUL bytes):")
                out += strings_region(blob)

        a = regions["data"][0]
        f.seek(a)
        out.append(f"\n-- first data at {a}:")
        out.append(hexdump(f.read(64), a))
        for align in (16, 64, 512, 2048, 4096):
            p = -(-a // align) * align
            f.seek(p)
            b = f.read(16)
            out.append(f"  aligned {align:>5} -> {p}: {b.hex(' ')}  [{signature(b)}]")
    return "\n".join(out)


EXE_KEYWORDS = re.compile(
    rb"(buny|data_%|\.aset|\.abin|\.ats\b|_bf\.bin|oodle|zstd|lz4|inflate|zlib|"
    rb"skeleton|skinn|bone|anim|jango|mod[s]?[/\\]|override|loose|archive)", re.I)


def analyze_exe(path, limit=400):
    path = Path(path)
    data = path.read_bytes()
    out = [f"== {path.name}  ({len(data)} bytes)"]
    seen = []
    for m in re.finditer(rb"[\x20-\x7e]{5,200}", data):
        s = m.group()
        if EXE_KEYWORDS.search(s) and s not in seen:
            seen.append(s)
            if len(seen) >= limit:
                break
    # UTF-16 strings too (Windows APIs, file paths).
    for m in re.finditer(rb"(?:[\x20-\x7e]\x00){5,200}", data):
        s = m.group().decode("utf-16-le").encode()
        if EXE_KEYWORDS.search(s) and s not in seen:
            seen.append(s)
            if len(seen) >= limit * 2:
                break
    out.append(f"matching strings ({len(seen)}):")
    out += ["  " + s.decode("ascii", "replace") for s in seen]
    return "\n".join(out)


def folder_listing(game_dir):
    game_dir = Path(game_dir)
    lines = [f"== files in game folder"]
    for p in sorted(game_dir.rglob("*")):
        if p.is_file():
            rel = p.relative_to(game_dir)
            if len(rel.parts) <= 3:
                lines.append(f"  {p.stat().st_size:>12}  {rel}")
    return "\n".join(lines)
