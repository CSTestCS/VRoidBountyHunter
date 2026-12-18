"""The one-pass game report: archive layout, names, compression, the player's
model/skeleton/animation formats, and how the game loads archives.

Every section is independent: a failure is written into the report with its
traceback and the next section still runs.
"""
import hashlib
import re
import struct
import time
import traceback
from collections import Counter
from pathlib import Path

from . import autobuny, blobscan
from .buny import analyze_archive, analyze_exe, folder_listing, hexdump
from .codecs import find_oodle
from .locate import _steam_roots, _libraries

REPORT_VERSION = 3
TARGET_PATTERNS = [
    r"data/actors/characters/jango/",
    r"data/actors/characters/jangocinematic/[^/]*\.bin$",
    r"data/actors/asets/biped_core_male\.aset$",
    r"data/actors/asets/biped_(pistol|evasiveroll|crouch|deathfall)\.aset$",
    r"data/actors/asets/jango[^/]*$",
    r"jango[^/]*\.(aset|abin|ats|srt)$",
]


def section(title, fn, out, progress):
    progress(title + "…")
    out.append(f"\n\n======== {title} ========")
    t = time.time()
    try:
        res = fn()
        if isinstance(res, str):
            out.append(res)
        elif res:
            out.extend(res)
    except Exception:  # noqa: BLE001
        out.append("SECTION FAILED:\n" + traceback.format_exc())
    out.append(f"({time.time() - t:.1f} s)")


def pe_imports(path):
    b = Path(path).read_bytes()
    pe = struct.unpack_from("<I", b, 0x3C)[0]
    nsec = struct.unpack_from("<H", b, pe + 6)[0]
    opt = pe + 24
    magic = struct.unpack_from("<H", b, opt)[0]
    dd = opt + (112 if magic == 0x20B else 96)
    imp_rva = struct.unpack_from("<I", b, dd + 8)[0]
    secs = []
    sh = opt + struct.unpack_from("<H", b, pe + 20)[0]
    for i in range(nsec):
        o = sh + 40 * i
        name = b[o:o + 8].rstrip(b"\0").decode("ascii", "replace")
        vsize, va, rsize, raw = struct.unpack_from("<IIII", b, o + 8)
        secs.append((name, va, max(vsize, rsize), raw))

    def off(rva):
        for _, va, sz, raw in secs:
            if va <= rva < va + sz:
                return rva - va + raw
        raise ValueError(rva)

    def cstr(o):
        return b[o:b.index(b"\0", o)].decode("ascii", "replace")

    lines = ["sections: " + ", ".join(f"{n}@{va:#x}+{sz:#x}" for n, va, sz, _ in secs)]
    d = off(imp_rva)
    interesting = re.compile(r"File|Find|Map|Oodle|ompress|nflate|zstd|LZ4|Read|Directory|Path", re.I)
    while True:
        oft, _, _, name_rva, ft = struct.unpack_from("<IIIII", b, d)
        if name_rva == 0:
            break
        dll = cstr(off(name_rva))
        funcs = []
        t = off(oft or ft)
        while True:
            thunk = struct.unpack_from("<Q" if magic == 0x20B else "<I", b, t)[0]
            if thunk == 0:
                break
            if not thunk >> (63 if magic == 0x20B else 31):
                funcs.append(cstr(off(thunk & 0x7FFFFFFF) + 2))
            t += 8 if magic == 0x20B else 4
        keep = [f for f in funcs if interesting.search(f)]
        lines.append(f"  {dll}: {len(funcs)} imports; relevant: {', '.join(keep[:40])}")
        d += 20
    return lines


def codec_strings(path):
    b = Path(path).read_bytes()
    pat = re.compile(rb"(?i)(oodle[^\x00]{0,60}|oo2[a-z0-9_]{0,40}|kraken|mermaid|selkie|leviathan|"
                     rb"deflate \d[^\x00]{0,60}|inflate \d[^\x00]{0,60}|zstd[^\x00]{0,40}|lz4[^\x00]{0,40}|"
                     rb"lzma[^\x00]{0,40}|lzham[^\x00]{0,40}|brotli[^\x00]{0,40}|zlib[^\x00]{0,40})")
    c = Counter(m.group().decode("ascii", "replace")[:80] for m in pat.finditer(b))
    return ["compression-library strings in the executable:"] + [f"  {n:>4} x {s}" for s, n in c.most_common(60)] \
        if c else ["no compression-library strings found in the executable"]


def describe_layout(lay):
    out = [f"== {lay.path.name}: header fields {lay.header}",
           f"regions: {[(a, b) for (a, b) in lay.regions]}  data starts {lay.data_start}"]
    out += ["  " + n for n in lay.notes]
    if not lay.table:
        return out
    a, b, e = lay.table
    col, base, mult = lay.offset
    out.append(f"CHOSEN: table [{a},{b}) of {lay.count} x {e}-byte records; data offset {col.label} "
               f"(base {base}, x{mult}); stored size {lay.csize.label if lay.csize else '?'}; "
               f"unpacked size {lay.usize.label if lay.usize else '?'}")
    out.append(f"names: {lay.name_method or 'NOT FOUND'}")
    if lay.names:
        named = sum(1 for n in lay.names if n)
        out.append(f"  {named} of {lay.count} records named")
    out.append(f"compression over a sample: {dict(lay.codec_counts)}")
    for i, p, cs, us, head, err in getattr(lay, "fails", [])[:12]:
        out.append(f"  undecoded record {i} @{p} stored {cs} unpacked {us}: {head}  errors {err}")
    out.append(f"name check by file signature: {getattr(lay, 'verify', '')}")
    out.append("first records (raw):")
    for i in range(min(8, lay.count)):
        out.append(f"  #{i:<6} {lay.raw[i].tobytes().hex(' ')}  {lay.names[i] if lay.names else ''}")
    out.append("last records (raw):")
    for i in range(max(0, lay.count - 4), lay.count):
        out.append(f"  #{i:<6} {lay.raw[i].tobytes().hex(' ')}  {lay.names[i] if lay.names else ''}")
    return out


def name_listing(lays, cap=5000):
    out = []
    for lay in lays:
        if not lay.names:
            continue
        dirs = Counter("/".join((n or "?").split("/")[:3]) for n in lay.names)
        exts = Counter(Path(n).suffix.lower() for n in lay.names if n)
        out.append(f"== {lay.path.name}: {len(lay.names)} names")
        out.append("  extensions: " + ", ".join(f"{e} x{c}" for e, c in exts.most_common(50)))
        out.append("  top folders: " + ", ".join(f"{d} x{c}" for d, c in dirs.most_common(80)))
        keep = [n for n in lay.names if n and (n.startswith("data/actors/") or n.endswith((".abin", ".aset", ".ats")))]
        out.append(f"  names under data/actors and all animation files ({len(keep)}, showing {min(cap, len(keep))}):")
        out += [f"    {n}" for n in sorted(keep)[:cap]]
    if len([l for l in lays if l.names]) == 2:
        a, b = (set(n for n in l.names if n) for l in lays)
        both = sorted(a & b)
        out.append(f"\nnames in both archives ({len(both)}): " + ", ".join(both[:200]))
    return out


def pick_targets(lays):
    picks = []
    for lay in lays:
        if not lay.names:
            continue
        for i, n in enumerate(lay.names):
            if n and any(re.search(p, n) for p in TARGET_PATTERNS):
                picks.append((lay, i, n))
    # One other character model of the same kind, for comparison.
    for lay in lays:
        if not lay.names:
            continue
        for i, n in enumerate(lay.names):
            if n and re.match(r"data/actors/characters/(?!jango)[^/]+/[^/]+_bf\.bin$", n):
                picks.append((lay, i, n + "  [comparison]"))
                break
        else:
            continue
        break
    return picks


def decode_targets(lays, f_by_lay, picks, with_oodle, progress, max_targets=40):
    out = []
    seen = {}
    aset_refs = set()
    model_names = []
    for lay, i, n in picks[:max_targets]:
        progress(f"Analysing {n.split('  ')[0].rsplit('/', 1)[-1]}…")
        f = f_by_lay[lay.path]
        out.append(f"\n--- {lay.path.name} #{i} {n}\n  record: {lay.raw[i].tobytes().hex(' ')}")
        codec, data = autobuny.read_entry(lay, f, i, with_oodle)
        if codec is None:
            p = lay.data_pos(i)
            f.seek(p)
            out.append(f"  COULD NOT DECODE ({data}); stored bytes start: {f.read(64).hex(' ')}")
            continue
        digest = hashlib.sha1(data).hexdigest()[:12]
        out.append(f"  codec {codec}, {len(data)} bytes, sha1 {digest}")
        key = n.split("  ")[0]
        if key in seen:
            out.append(f"  same name also in {seen[key][0]}; identical content: {seen[key][1] == digest}")
            if seen[key][1] == digest:
                continue
        seen[key] = (lay.path.name, digest)
        out += blobscan.scan(key, data, bone_names=model_names if not key.endswith(".bin") else None)
        if key.endswith("jango/jango_bf.bin") or (key.endswith("_bf.bin") and not model_names):
            model_names[:] = [s_ for _, s_ in blobscan.strings(data)[0]][:1024]
        if key.endswith(".aset"):
            aset_refs |= {m.decode() for m in re.findall(rb"[A-Za-z0-9_/\\.\-]{3,}\.(?:abin|ats|srt)", data)}
            aset_refs |= {m.decode() for m in re.findall(rb"[A-Za-z_][A-Za-z0-9_]{2,63}(?=\x00)", data)[:400]}
    # Animation files referenced by the animation sets (by name or base name).
    extra = []
    for lay in lays:
        if not lay.names:
            continue
        for i, n in enumerate(lay.names):
            if n and n.endswith(".abin"):
                base = n.rsplit("/", 1)[-1].rsplit(".", 1)[0]
                if n in aset_refs or base in aset_refs:
                    extra.append((lay, i, n))
    out.append(f"\nanimation files referenced by name in the sets: {len(extra)}")
    for word in ("jango", "biped", ""):
        for lay in lays:
            if lay.names:
                extra += [(lay, i, n) for i, n in enumerate(lay.names)
                          if n and n.endswith(".abin") and word in n.lower()][:4]
    uniq, seen_n = [], set()
    for item in extra:
        if item[2] not in seen_n:
            seen_n.add(item[2]); uniq.append(item)
    out.append(f"analysing {min(10, len(uniq))} animation files")
    out += decode_targets_simple(uniq[:10], f_by_lay, with_oodle, progress, bone_names=model_names)
    return out


def decode_targets_simple(items, f_by_lay, with_oodle, progress, bone_names=None):
    out = []
    for lay, i, n in items:
        progress(f"Analysing {n.rsplit('/', 1)[-1]}…")
        f = f_by_lay[lay.path]
        out.append(f"\n--- {lay.path.name} #{i} {n}\n  record: {lay.raw[i].tobytes().hex(' ')}")
        codec, data = autobuny.read_entry(lay, f, i, with_oodle)
        if codec is None:
            out.append(f"  COULD NOT DECODE ({data})")
            continue
        out.append(f"  codec {codec}, {len(data)} bytes")
        out += blobscan.scan(n, data, bone_names=bone_names)
    return out


def content_fallback(lay, f, with_oodle, progress, limit=400):
    """No names: classify the small archive's files by content instead."""
    out = [f"names unavailable for {lay.path.name}: classifying files by content"]
    feats = []
    for i in range(min(lay.count, limit)):
        codec, data = autobuny.read_entry(lay, f, i, with_oodle)
        if codec is None:
            continue
        head = data[:4]
        n_str = len(re.findall(rb"[A-Za-z_][A-Za-z0-9_]{2,40}\x00", data[:1 << 20]))
        jango = data.count(b"jango") + data.count(b"Jango")
        feats.append((i, len(data), head, n_str, jango))
    feats.sort(key=lambda t: (t[4], t[3]), reverse=True)
    for i, size, head, n_str, jango in feats[:80]:
        out.append(f"  #{i:<5} {size:>10} B  head {head!r:<14} identifiers {n_str:<6} 'jango' x{jango}")
    for i, *_ in feats[:6]:
        codec, data = autobuny.read_entry(lay, f, i, with_oodle)
        out += blobscan.scan(f"{lay.path.name} #{i} (content-picked)", data)
    return out


def build(game_dir, archives, progress=lambda m: None):
    game_dir = Path(game_dir)
    out = [f"vroidbh game report v{REPORT_VERSION}", time.strftime("%Y-%m-%d %H:%M")]
    section("Game folder", lambda: folder_listing(game_dir), out, progress)
    exes = sorted(game_dir.glob("*.exe"))
    for exe in exes:
        section(f"{exe.name}: imports", lambda exe=exe: pe_imports(exe), out, progress)
        section(f"{exe.name}: compression libraries", lambda exe=exe: codec_strings(exe), out, progress)
        section(f"{exe.name}: archive/animation strings", lambda exe=exe: analyze_exe(exe, limit=600), out, progress)

    paths = [game_dir / a for a in archives if (game_dir / a).is_file()]
    # include any other .buny files too (e.g. extra numbered archives)
    paths += [p for p in sorted(game_dir.glob("*.buny")) if p not in paths]
    for p in paths:
        section(f"{p.name}: raw structure", lambda p=p: analyze_archive(p), out, progress)

    lays = []
    for p in paths:
        def run(p=p):
            lay = autobuny.analyse(p, progress)
            lays.append(lay)
            return describe_layout(lay)
        section(f"{p.name}: layout", run, out, progress)

    with_oodle = False
    if lays and all(l.codec_counts and set(l.codec_counts) <= {"FAILED", "stored", "empty"} for l in lays):
        def oodle():
            roots = [game_dir]
            for r in _steam_roots():
                roots += [lib / "steamapps" / "common" for lib in _libraries(r)]
            found = find_oodle(roots, progress=progress)
            if not found:
                return "no Oodle library found on this PC (nothing decoded with the open formats either)"
            nonlocal with_oodle
            with_oodle = True
            res = [f"loaded {found}; analysing the archives again with it"]
            for k, lay in enumerate(list(lays)):
                new = autobuny.analyse(lay.path, progress, with_oodle=True)
                lays[k] = new
                res += describe_layout(new)
            return res
        section("Compression: trying Oodle", oodle, out, progress)

    section("File names", lambda: name_listing(lays), out, progress)

    files = {lay.path: open(lay.path, "rb") for lay in lays}
    try:
        picks = pick_targets(lays)
        section(f"Player model and animation formats ({len(picks)} files picked by name)",
                lambda: decode_targets(lays, files, picks, with_oodle, progress), out, progress)
        if not picks:
            for lay in sorted(lays, key=lambda l: l.count)[:1]:
                section(f"{lay.path.name}: content-based fallback",
                        lambda lay=lay: content_fallback(lay, files[lay.path], with_oodle, progress), out, progress)
    finally:
        for f in files.values():
            f.close()
    out.append("\n(end of report)")
    return "\n".join(out)
