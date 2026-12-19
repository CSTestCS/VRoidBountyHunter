"""Game report v4: reads the archives with the measured .buny format and
maps the player's model, animation-set and animation files.

Falls back to the automatic analysis (report.py) if the format checks fail.
"""
import struct
import hashlib
import re
import time
from collections import Counter
from pathlib import Path

import numpy as np

from . import blobscan, report as v3
from .buny import hexdump
from .buny_format import Archive, FormatMismatch
from .codecs import find_oodle
from .hashes import HASHES, variants
from .locate import _steam_roots, _libraries

REPORT_VERSION = 4
JANGO = "data/actors/characters/jango/"


def lookup_block(arc, sample=300):
    """Describe the hash block at the end of the archive and find its hash."""
    arc.f.seek(arc.lookup_off)
    blk = arc.f.read(arc.lookup_size)
    n = len(arc.entries)
    out = [f"{arc.path.name} lookup block: {len(blk)} bytes for {n} files "
           f"({(len(blk) - 32) / max(n, 1):.3f} bytes/file after a 32-byte header)",
           "  first 128 bytes:", hexdump(blk[:128], arc.lookup_off),
           "  as The Forge hash table {reserved, seed, slot count}: "
           + (" ".join(str(v) for v in struct.unpack_from("<QQQ", blk)) if len(blk) >= 24 else "too short")
           + f" (slots fit: {(len(blk) - 24) // 8})",
           "  last 64 bytes:", hexdump(blk[-64:], arc.lookup_off + len(blk) - 64)]
    w64 = set(np.frombuffer(blk[:len(blk) // 8 * 8], "<u8").tolist())
    w32 = set(np.frombuffer(blk[:len(blk) // 4 * 4], "<u4").tolist())
    rng = np.random.default_rng(0)
    idx = rng.choice(n, min(sample, n), replace=False) if n else []
    hits = Counter()
    for i in idx:
        nm = arc.entries[int(i)].name
        for vname, vb in variants(nm).items():
            for hname, h in HASHES.items():
                hv = h(vb)
                if hv in w64 or hv in w32:
                    hits[(hname, vname)] += 1
    out.append(f"  filename hashes found in the block (of {len(idx)} sampled names): "
               + (", ".join(f"{h}/{v} x{c}" for (h, v), c in hits.most_common(6)) or "none"))
    # u32/u64 columns that look like record indices
    for width, dt in ((8, "<u8"), (4, "<u4")):
        body = blk[32:32 + (len(blk) - 32) // 16 * 16]
        if not body:
            continue
        rows = np.frombuffer(body, np.uint8).reshape(-1, 16)
        for off in range(0, 16, width):
            col = rows[:, off:off + width].copy().view(dt).ravel()
            frac_idx = float(np.mean(col < n))
            out.append(f"  16-byte rows, column +{off} u{width * 8}: values < file count {frac_idx:.3f}, "
                       f"distinct {len(np.unique(col))}, sorted {bool(np.all(np.diff(col.astype(np.float64)) >= 0))}")
    return out


def archive_section(arc, with_oodle, progress):
    out = [arc.summary(), "header fields: " + ", ".join(str(x) for x in (
        arc.reserved0, arc.reserved1, arc.table_off, arc.table_size, arc.names_off, arc.names_size,
        arc.lookup_off, arc.lookup_size))]
    ents = [e for e in arc.entries if e.comp != 0 and 0 < e.csize < (8 << 20)]
    pick = [ents[int(i)] for i in np.unique(np.linspace(0, len(ents) - 1, min(300, len(ents))).astype(int))] if ents else []
    codecs, fails = Counter(), []
    for e in pick:
        try:
            c, _ = arc.read(e, with_oodle)
            codecs[f"type {e.comp}: {c}"] += 1
        except ValueError as err:
            codecs[f"type {e.comp}: FAILED"] += 1
            if len(fails) < 8:
                fails.append(str(err)[:300])
    out.append(f"decompression over {len(pick)} sampled files: {dict(codecs)}")
    out += ["  " + f for f in fails]
    sig = Counter()
    for e in [e for e in arc.entries if e.name.lower().endswith(".dds")][:60]:
        try:
            _, d = arc.read(e, with_oodle)
            sig["DDS OK" if d[:4] == b"DDS " else "DDS WRONG"] += 1
        except ValueError:
            sig["DDS undecodable"] += 1
    out.append(f"texture signature check: {dict(sig)}")
    return out, codecs


def names_section(arcs):
    out = []
    for arc in arcs:
        names = [e.name for e in arc.entries]
        exts = Counter(Path(n).suffix.lower() for n in names)
        top = Counter("/".join(n.lower().split("/")[:3]) for n in names)
        out.append(f"== {arc.path.name}: {len(names)} files")
        out.append("  extensions: " + ", ".join(f"{e} x{c}" for e, c in exts.most_common(40)))
        out.append("  top folders: " + ", ".join(f"{d} x{c}" for d, c in top.most_common(60)))
        keep = [e for e in arc.entries if "jango" in e.name.lower() or e.name.lower().endswith(".aset")
                or "/biped" in e.name.lower()]
        out.append(f"  player-related files ({len(keep)}):")
        out += [f"    {e.name}  [type {e.comp}, {e.usize} B]" for e in sorted(keep, key=lambda e: e.name.lower())[:2500]]
    if len(arcs) == 2:
        a, b = arcs
        both = sorted(set(a.by_name) & set(b.by_name))
        out.append(f"\nfiles in both archives: {len(both)}")
        for n in both:
            if "jango" in n or n.endswith((".aset", ".abin", ".bin")):
                ea, eb = a.by_name[n], b.by_name[n]
                out.append(f"  {n}: sizes {ea.usize} / {eb.usize}")
    return out


def pick_targets(arcs):
    """(archive, entry, mode) with mode 'full' or 'header'. data_1 wins over data
    for the same name (it is the update archive)."""
    order = sorted(arcs, key=lambda a: a.path.name != "data_1.buny")
    chosen, seen = [], set()

    def add(arc, e, mode):
        key = e.name.lower()
        if key not in seen:
            seen.add(key); chosen.append((arc, e, mode))

    for arc in order:
        for e in arc.entries:
            n = e.name.lower()
            if n.startswith(JANGO) and "/animations/" not in n:
                add(arc, e, "header" if n.endswith(".dds") else "full")
            elif n.startswith("data/actors/asets/") and ("biped_core_male" in n or "jango" in n):
                add(arc, e, "full")
            elif re.search(r"/ats/.*jango[^/]*\.ats$", n):
                add(arc, e, "full")
    anims = []
    for arc in order:
        anims += [(arc, e) for e in arc.entries
                  if e.name.lower().startswith(JANGO + "animations/") and e.name.lower().endswith(".abin")]
    pref = ("idle", "run", "walk", "breath", "jump", "fire")
    anims.sort(key=lambda t: (not any(p in t[1].name.lower() for p in pref), t[1].usize))
    # the preferred clips first, then an even spread over the rest by size,
    # so short, long, looping and one-off clips are all represented
    head = anims[:10]
    rest = sorted(anims[10:], key=lambda t: t[1].usize)
    step = max(1, len(rest) // 14)
    for arc, e in head + rest[::step][:14]:
        add(arc, e, "full")
    for arc in order:
        for e in arc.entries:
            n = e.name.lower()
            if re.match(r"data/actors/characters/(?!jango)[^/]+/[^/]+_bf\\.bin$", n):
                add(arc, e, "full")
                return chosen, anims
    return chosen, anims


def targets_section(arcs, with_oodle, progress):
    picks, anims = pick_targets(arcs)
    out = [f"{len(picks)} files picked; {len(anims)} Jango animation files in total:"]
    out += [f"  {e.name} [{e.usize} B]" for _, e in anims[:400]]
    bone_names = []
    for arc, e, mode in picks:
        progress(f"Analysing {e.name.rsplit('/', 1)[-1]}…")
        out.append(f"\n--- {arc.path.name} #{e.index} {e.name}\n  record: {e.raw.hex(' ')}")
        try:
            codec, data = arc.read(e, with_oodle)
        except ValueError as err:
            out.append(f"  COULD NOT DECODE: {err}")
            continue
        out.append(f"  codec {codec}, {len(data)} bytes, sha1 {hashlib.sha1(data).hexdigest()[:12]}")
        if mode == "header":
            out.append("  texture header:")
            out.append(hexdump(data[:148]))
            continue
        is_model = e.name.lower().endswith(".bin")
        out += blobscan.scan(e.name, data, bone_names=None if is_model else bone_names)
        out += blobscan.structure_map(data)
        if e.name.lower().endswith("jango/jango_bf.bin") or (is_model and not bone_names):
            bone_names[:] = [s for _, s in blobscan.strings(data)[0]][:1024]
    return out


def build(game_dir, archives, progress=lambda m: None):
    game_dir = Path(game_dir)
    out = [f"vroidbh game report v{REPORT_VERSION}", time.strftime("%Y-%m-%d %H:%M")]
    v3.section("Game folder", lambda: v3.folder_listing(game_dir), out, progress)
    paths = [game_dir / a for a in archives if (game_dir / a).is_file()]
    arcs, bad = [], []
    for p in paths:
        def open_it(p=p):
            try:
                arcs.append(Archive(p))
                return arcs[-1].summary()
            except FormatMismatch as e:
                bad.append(p)
                return f"FORMAT CHECK FAILED for {p.name}: {e}"
        v3.section(f"{p.name}: open", open_it, out, progress)
    if bad:
        out.append("\nFalling back to the automatic analysis for the archives that failed the checks.")
        out.append(v3.build(game_dir, [p.name for p in bad], progress))

    with_oodle = False
    results = {}
    for arc in arcs:
        def run(arc=arc):
            lines, codecs = archive_section(arc, False, progress)
            results[arc.path] = codecs
            return lines
        v3.section(f"{arc.path.name}: decompression", run, out, progress)
    if arcs and all(all("FAILED" in k for k in results.get(a.path, {"FAILED": 1})) for a in arcs):
        def oodle():
            nonlocal with_oodle
            roots = [game_dir]
            for r in _steam_roots():
                roots += [lib / "steamapps" / "common" for lib in _libraries(r)]
            found = find_oodle(roots, progress=progress)
            if not found:
                return "no Oodle library found on this PC"
            with_oodle = True
            res = [f"loaded {found}"]
            for arc in arcs:
                res += archive_section(arc, True, progress)[0]
            return res
        v3.section("Compression: trying Oodle", oodle, out, progress)
    for arc in arcs:
        v3.section(f"{arc.path.name}: lookup block", lambda arc=arc: lookup_block(arc), out, progress)
    v3.section("File names", lambda: names_section(arcs), out, progress)
    v3.section("Player model, animation sets and animations", lambda: targets_section(arcs, with_oodle, progress),
               out, progress)
    for arc in arcs:
        arc.close()
    out.append("\n(end of report)")
    return "\n".join(out)
