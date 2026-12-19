"""Decompression attempts for archive entries.

Each codec takes (blob, expected_size or None) and returns bytes or raises.
Oodle is the one codec with no open-source decoder; if the game uses it, the
player's own copy of an Oodle DLL (many Steam games ship oo2core_*_win64.dll)
is loaded with ctypes.
"""
import bz2
import ctypes
import lzma
import os
import sys
import time
import zlib
from pathlib import Path

try:
    import zstandard
except ImportError:  # pragma: no cover
    zstandard = None
try:
    import lz4.block
    import lz4.frame
except ImportError:  # pragma: no cover
    lz4 = None


def _zlib(b, n):
    return _concat_streams(b, lambda: zlib.decompressobj(), n)


def _deflate(b, n):
    return _concat_streams(b, lambda: zlib.decompressobj(-15), n)


def _gzip(b, n):
    return _concat_streams(b, lambda: zlib.decompressobj(31), n)


def _concat_streams(b, make, n, max_skip=16):
    """Decompress one or more back-to-back streams (chunked archives often do
    this), allowing a small chunk header between them."""
    out, pos = bytearray(), 0
    while pos < len(b):
        last_err = None
        for skip in range(0, max_skip + 1, 4) if out else (0,):
            d = make()
            try:
                out += d.decompress(b[pos + skip:])
            except zlib.error as e:
                last_err = e
                continue
            if not d.eof:
                raise zlib.error("truncated stream")
            pos = len(b) - len(d.unused_data)
            break
        else:
            if out and (n is None or len(out) == n):
                return bytes(out)
            raise last_err or zlib.error("no stream")
        if n is not None and len(out) >= n:
            break
        if not d.unused_data.strip(b"\0"):
            break
    return bytes(out)


def _zstd(b, n):
    if zstandard is None:
        raise RuntimeError("zstandard not available")
    d = zstandard.ZstdDecompressor()
    return d.decompressobj(read_across_frames=True).decompress(b) if n is None else \
        d.decompress(b, max_output_size=max(n, 1))


def _zstd_magicless(b, n):
    """Zstandard frames with the 4-byte magic number stripped (a space-saving variant)."""
    if zstandard is None or n is None:
        raise RuntimeError("zstd magicless needs zstandard and the size")
    d = zstandard.ZstdDecompressor(format=zstandard.FORMAT_ZSTD1_MAGICLESS)
    return d.decompress(b, max_output_size=max(n, 1))


def _lz4f(b, n):
    if lz4 is None:
        raise RuntimeError("lz4 not available")
    return lz4.frame.decompress(b)


def _lz4b(b, n):
    if lz4 is None or n is None:
        raise RuntimeError("lz4 block needs the decompressed size")
    return lz4.block.decompress(b, uncompressed_size=n)


def _lzma(b, n):
    return lzma.decompress(b)


def _lzma_raw(b, n):
    # "LZMA alone" header variants used by some engines: 5 props bytes then data.
    if len(b) < 5:
        raise ValueError("short")
    props = b[0]
    lc, lp, pb = props % 9, (props // 9) % 5, props // 45
    dict_size = int.from_bytes(b[1:5], "little")
    filt = [{"id": lzma.FILTER_LZMA1, "lc": lc, "lp": lp, "pb": pb, "dict_size": max(dict_size, 4096)}]
    return lzma.LZMADecompressor(lzma.FORMAT_RAW, filters=filt).decompress(b[5:], max_length=n or -1)


def _bz2(b, n):
    return bz2.decompress(b)


CODECS = {
    "zlib": _zlib, "deflate": _deflate, "gzip": _gzip, "zstd": _zstd, "zstd-magicless": _zstd_magicless,
    "lz4-frame": _lz4f, "lz4-block": _lz4b, "lzma": _lzma, "bz2": _bz2,
    # Raw LZMA (no header, no checksum) is left out: given a target size it
    # turns any bytes into that many bytes of garbage, so it can't confirm a match.
}


# ---- Oodle (player's own DLL) ------------------------------------------
_oodle = None
_oodle_path = None


def find_oodle(search_roots, time_limit=90, progress=lambda m: None):
    """Look for an oo2core DLL under the given folders (Windows only)."""
    global _oodle, _oodle_path
    if _oodle is not None or sys.platform != "win32":
        return _oodle_path
    deadline = time.time() + time_limit
    for root in search_roots:
        root = Path(root)
        if not root.is_dir():
            continue
        progress(f"Looking for an Oodle library under {root}…")
        for dirpath, dirnames, filenames in os.walk(root):
            if time.time() > deadline:
                return None
            if dirpath.count(os.sep) - str(root).count(os.sep) > 4:
                dirnames[:] = []
            for fn in filenames:
                low = fn.lower()
                if low.startswith("oo2core") and low.endswith(".dll") and "win64" in low:
                    try:
                        lib = ctypes.WinDLL(os.path.join(dirpath, fn))
                        fn_ = lib.OodleLZ_Decompress
                        fn_.restype = ctypes.c_ssize_t
                        fn_.argtypes = [ctypes.c_void_p, ctypes.c_ssize_t, ctypes.c_void_p, ctypes.c_ssize_t,
                                        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_void_p,
                                        ctypes.c_ssize_t, ctypes.c_void_p, ctypes.c_void_p,
                                        ctypes.c_void_p, ctypes.c_ssize_t, ctypes.c_int]
                        _oodle, _oodle_path = fn_, os.path.join(dirpath, fn)
                        return _oodle_path
                    except (OSError, AttributeError):
                        continue
    return None


def _oodle_decode(b, n):
    if _oodle is None:
        raise RuntimeError("no Oodle library loaded")
    if not n:
        raise RuntimeError("Oodle needs the decompressed size")
    src = ctypes.create_string_buffer(bytes(b), len(b))
    dst = ctypes.create_string_buffer(n + 64)
    got = _oodle(src, len(b), dst, n, 1, 0, 0, None, 0, None, None, None, 0, 3)
    if got != n:
        raise RuntimeError(f"Oodle returned {got}")
    return dst.raw[:n]


def try_all(blob, expected=None, order=None, with_oodle=False, exclude=()):
    """Return (codec name, data) for the first codec that fits, else (None, errors).

    A result counts only if its length equals `expected` when that's known.
    "stored" means the blob already is the file.
    """
    errors = {}
    if expected is not None and len(blob) == expected:
        return "stored", bytes(blob)
    names = list(order or []) + [c for c in CODECS if c not in (order or [])]
    if with_oodle and "oodle" not in names:
        names.append("oodle")
    if expected is None:
        exclude = tuple(exclude) + ("lzma-raw",)  # no integrity check: needs an exact size
    for name in names:
        if name in exclude:
            continue
        fn = _oodle_decode if name == "oodle" else CODECS.get(name)
        if fn is None:
            continue
        try:
            out = fn(blob, expected)
        except Exception as e:  # noqa: BLE001 - every failure is data for the report
            errors[name] = type(e).__name__
            continue
        if out and (expected is None or len(out) == expected):
            return name, out
        errors[name] = f"size {len(out)}"
    return None, errors
