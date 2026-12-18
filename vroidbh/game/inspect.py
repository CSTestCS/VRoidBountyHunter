"""Describe an unknown archive without guessing its format.

The .buny layout isn't public, so this collects what reverse engineering
needs: header words, likely table fields, entropy per region (compressed or
encrypted data reads near 8 bits/byte), and readable strings such as file
names. The output is a text report the player can share.
"""
import math
import re
import struct
from collections import Counter
from pathlib import Path


def entropy(b):
    if not b:
        return 0.0
    c = Counter(b)
    n = len(b)
    return -sum(v / n * math.log2(v / n) for v in c.values())


def report(path, head=256, sample=1 << 16, max_strings=200):
    path = Path(path)
    size = path.stat().st_size
    lines = [f"file: {path.name}", f"size: {size} bytes"]
    with open(path, "rb") as f:
        h = f.read(head)
        lines.append("magic: " + repr(h[:4]) + "  hex " + h[:16].hex(" "))
        words = [struct.unpack_from("<I", h, i)[0] for i in range(0, min(len(h), 64) - 3, 4)]
        lines.append("first u32 (LE): " + " ".join(str(w) for w in words))
        plausible = [(i * 4, w) for i, w in enumerate(words) if 0 < w < size]
        lines.append("u32 that fit inside the file (offset: value): "
                     + ", ".join(f"{o}:{w}" for o, w in plausible[:16]))
        lines.append("entropy by region (bits/byte):")
        regions = 16
        for k in range(regions):
            off = size * k // regions
            f.seek(off)
            lines.append(f"  @{off:>12}  {entropy(f.read(min(sample, 4096))):.2f}")
        f.seek(0)
        names = Counter()
        exts = Counter()
        chunk = f.read(min(size, 64 << 20))
        for m in re.finditer(rb"[\x20-\x7e]{6,}", chunk):
            s = m.group().decode("ascii")
            e = re.search(r"\.([A-Za-z0-9]{2,5})$", s)
            if e:
                exts[e.group(1).lower()] += 1
            if len(names) < max_strings and ("/" in s or "\\" in s or e):
                names[s] += 1
        lines.append("extensions seen in the first 64 MiB: "
                     + ", ".join(f".{e} x{n}" for e, n in exts.most_common(40)))
        lines.append("path-like strings:")
        lines += [f"  {s}" for s in list(names)[:max_strings]]
    return "\n".join(lines)


def full_report(game_dir, archives, progress=lambda msg: None):
    """Everything a format backend needs to be written, as one text report."""
    from .buny import analyze_archive, analyze_exe, folder_listing
    game_dir = Path(game_dir)
    parts = ["vroidbh game report v2", folder_listing(game_dir)]
    for exe in sorted(game_dir.glob("*.exe")):
        progress(f"Reading {exe.name}…")
        parts.append(analyze_exe(exe))
    for name in archives:
        p = game_dir / name
        if p.is_file():
            progress(f"Reading {name}…")
            try:
                parts.append(analyze_archive(p))
            except Exception as e:  # keep going; the error itself is useful
                parts.append(f"== {name}: analysis failed: {e!r}")
            parts.append(report(p))
    return "\n\n".join(parts)
