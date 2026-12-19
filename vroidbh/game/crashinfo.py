"""Gather what Windows and the game recorded about a crash of TangoPC.exe.

Read-only. Looks at Windows Error Reporting (the crash's exception code and
the offset inside the game where it happened), the Application event log,
and log files the game may write. With the offset, a few bytes of the game's
code around it are included so the faulting instruction can be read.
Everything goes into the app's own install log; nothing is sent anywhere.
"""
import os
import re
import struct
import subprocess
import time
from pathlib import Path

EXE = "TangoPC.exe"
MAX_AGE_DAYS = 14


def _recent(p, days=MAX_AGE_DAYS):
    try:
        return time.time() - p.stat().st_mtime < days * 86400
    except OSError:
        return False


def _read_text(p, limit=200000):
    raw = p.read_bytes()[:limit]
    for enc in ("utf-16", "utf-8", "latin-1"):
        try:
            t = raw.decode(enc)
            if enc != "utf-16" or raw[:2] in (b"\xff\xfe", b"\xfe\xff"):
                return t
        except UnicodeDecodeError:
            continue
    return raw.decode("latin-1", "replace")


def wer_reports():
    """Windows Error Reporting folders for the game's crashes, newest first."""
    roots = []
    for base in (os.environ.get("ProgramData", r"C:\ProgramData"), os.environ.get("LOCALAPPDATA", "")):
        if base:
            for sub in ("ReportArchive", "ReportQueue"):
                roots.append(Path(base) / "Microsoft" / "Windows" / "WER" / sub)
    found = []
    for r in roots:
        try:
            for d in r.iterdir():
                if EXE.lower() in d.name.lower() and _recent(d):
                    found.append(d)
        except OSError:
            continue
    return sorted(found, key=lambda d: d.stat().st_mtime, reverse=True)


def _wer_fields(text):
    keep = {}
    for line in text.splitlines():
        if "=" in line:
            k, v = line.split("=", 1)
            keep[k.strip()] = v.strip()
    out = {}
    for k, v in keep.items():
        m = re.match(r"Sig\[(\d+)\]\.Name", k)
        if m:
            out[v] = keep.get(f"Sig[{m.group(1)}].Value", "")
    for k in ("EventTime", "AppPath", "FriendlyEventName", "EventType"):
        if k in keep:
            out[k] = keep[k]
    return out


def event_log(n=4):
    """Recent 'Application Error' events naming the game (Windows only)."""
    if os.name != "nt":
        return ""
    try:
        r = subprocess.run(
            ["wevtutil", "qe", "Application", "/q:*[System[Provider[@Name='Application Error']]]",
             "/c:20", "/rd:true", "/f:text"],
            capture_output=True, text=True, timeout=20,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    except (OSError, subprocess.SubprocessError):
        return ""
    events = r.stdout.split("Event[")
    hits = [e for e in events if EXE.lower() in e.lower()]
    return "\n".join("Event[" + e.strip() for e in hits[:n])


def code_near(exe_path, rva, before=48, after=80):
    """Bytes of the game's code around a crash offset (an RVA in the exe)."""
    data = Path(exe_path).read_bytes()
    pe = struct.unpack_from("<I", data, 0x3C)[0]
    nsec = struct.unpack_from("<H", data, pe + 6)[0]
    opt = struct.unpack_from("<H", data, pe + 20)[0]
    sec = pe + 24 + opt
    for i in range(nsec):
        name, vsize, va, rsize, rptr = struct.unpack_from("<8sIIII", data, sec + 40 * i)
        if va <= rva < va + max(vsize, rsize):
            off = rptr + rva - va
            lo = max(rptr, off - before)
            chunk = data[lo:off + after]
            rows = []
            for k in range(0, len(chunk), 16):
                a = rva - (off - lo) + k
                rows.append(f"  {a:08x}{'*' if a <= rva < a + 16 else ' '} {chunk[k:k + 16].hex(' ')}")
            return f"section {name.rstrip(bytes(1)).decode('latin-1')}, crash at {rva:#x}:\n" + "\n".join(rows)
    return f"offset {rva:#x} is outside the exe's sections"


def game_logs(game_dir):
    """Recent log files the game may have written."""
    places = [Path(game_dir)]
    for env in ("LOCALAPPDATA", "APPDATA", "USERPROFILE"):
        v = os.environ.get(env)
        if v:
            places.append(Path(v))
    out = []
    for base in places:
        depth = 3 if base == Path(game_dir) else 4
        for p in _walk(base, depth):
            low = str(p).lower()
            if p.suffix.lower() in (".log", ".txt") and _recent(p, 3) and (
                    base == Path(game_dir) or any(k in low for k in ("aspyr", "bounty", "tango", "swbh"))):
                if "vroid bounty hunter" in low:
                    continue
                out.append(p)
    return out[:6]


def _walk(base, depth):
    try:
        for p in base.iterdir():
            if p.is_file():
                yield p
            elif p.is_dir() and depth > 0 and not p.is_symlink():
                yield from _walk(p, depth - 1)
    except OSError:
        return


def collect(game_dir):
    """A text report; empty when nothing was found."""
    parts = []
    for d in wer_reports()[:3]:
        wer = d / "Report.wer"
        if not wer.exists():
            continue
        f = _wer_fields(_read_text(wer))
        parts.append(f"Windows crash report {d.name}:\n" + "\n".join(f"  {k}: {v}" for k, v in f.items()))
        mod = (f.get("Fault Module Name") or "").lower()
        off = f.get("Exception Offset")
        if game_dir and off and mod == EXE.lower():
            try:
                parts.append(code_near(Path(game_dir) / EXE, int(off, 16)))
            except (OSError, ValueError, struct.error) as err:
                parts.append(f"  (couldn't read the code at {off}: {err})")
    ev = event_log()
    if ev:
        parts.append("Windows event log:\n" + ev)
    if game_dir:
        for p in game_logs(game_dir):
            try:
                lines = _read_text(p).splitlines()
            except OSError:
                continue
            parts.append(f"Log file {p} (last {min(80, len(lines))} lines):\n" + "\n".join(lines[-80:]))
    return "\n\n".join(parts)
