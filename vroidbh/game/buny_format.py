"""Reader for the .buny archives of the 2024 PC release, layout as measured
from the player's own game report (see docs/REVERSE_ENGINEERING.md).

Header (80 bytes):
  0x00  "BunyArchTheForge"
  0x10  u64 x2   reserved (0)
  0x20  u64 table offset     u64 table size   (40-byte records)
  0x30  u64 names offset     u64 names size   (NUL-terminated full paths)
  0x40  u64 lookup offset    u64 lookup size  (hash table at the end of the file)
Record (40 bytes):
  +0  u64 compression (0 = stored, 5 = compressed; zstd expected)
  +8  u64 unpacked size
  +16 u32 name offset (from names offset)   +20 u32 name length
  +24 u64 data offset (absolute)
  +32 u64 stored size
Every value is checked against the file before it is trusted.
"""
import struct
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from .codecs import try_all

MAGIC = b"BunyArchTheForge"
REC = struct.Struct("<QQIIQQ")


class FormatMismatch(ValueError):
    pass


@dataclass
class Entry:
    index: int
    comp: int
    usize: int
    name: str
    offset: int
    csize: int
    raw: bytes


class Archive:
    def __init__(self, path):
        self.path = Path(path)
        self.size = self.path.stat().st_size
        self.f = open(self.path, "rb")
        h = self.f.read(80)
        if h[:16] != MAGIC:
            raise FormatMismatch(f"magic {h[:16]!r}")
        (self.reserved0, self.reserved1, self.table_off, self.table_size, self.names_off, self.names_size,
         self.lookup_off, self.lookup_size) = struct.unpack_from("<8Q", h, 16)
        self._check_header()
        self.f.seek(self.names_off)
        self.names_blob = self.f.read(self.names_size)
        self.f.seek(self.table_off)
        table = self.f.read(self.table_size)
        self.entries = []
        for i in range(self.table_size // REC.size):
            raw = table[i * REC.size:(i + 1) * REC.size]
            comp, usize, noff, nlen, off, csize = REC.unpack(raw)
            if noff + nlen > self.names_size or self.names_blob[noff + nlen:noff + nlen + 1] not in (b"\0", b""):
                raise FormatMismatch(f"record {i}: name {noff}+{nlen} doesn't end at a NUL")
            if not (self.names_off + self.names_size <= off and off + csize <= self.lookup_off):
                raise FormatMismatch(f"record {i}: data {off}+{csize} outside the data region")
            if comp == 0 and csize != usize:
                raise FormatMismatch(f"record {i}: stored but sizes differ ({csize} vs {usize})")
            name = self.names_blob[noff:noff + nlen].decode("utf-8", "replace")
            self.entries.append(Entry(i, comp, usize, name, off, csize, raw))
        self.by_name = {}
        for e in self.entries:
            self.by_name.setdefault(e.name.lower().replace("\\", "/"), e)
        self.codec_for = {}  # compression type -> codec name that worked

    def _check_header(self):
        s = self.size
        if self.table_off != 80 or self.table_size % REC.size:
            raise FormatMismatch(f"table {self.table_off}+{self.table_size}")
        if self.names_off != self.table_off + self.table_size:
            raise FormatMismatch(f"names at {self.names_off}, expected right after the table")
        if self.lookup_off + self.lookup_size != s:
            raise FormatMismatch(f"lookup block {self.lookup_off}+{self.lookup_size} doesn't end the file ({s})")

    def close(self):
        self.f.close()

    def summary(self):
        comps = Counter(e.comp for e in self.entries)
        return (f"{self.path.name}: {len(self.entries)} files, names {self.names_off}+{self.names_size}, "
                f"data {self.names_off + self.names_size}..{self.lookup_off}, lookup block "
                f"{self.lookup_off}+{self.lookup_size}; compression types {dict(comps)}")

    def read(self, e, with_oodle=False):
        """Return (codec, bytes). Raises ValueError if nothing decodes."""
        self.f.seek(e.offset)
        blob = self.f.read(e.csize)
        if e.comp == 0:
            return "stored", blob
        order = [self.codec_for[e.comp]] if e.comp in self.codec_for else ["zstd"]
        codec, out = try_all(blob, e.usize, order=order, with_oodle=with_oodle)
        if codec is None or codec == "stored" and e.csize != e.usize:
            raise ValueError(f"{e.name}: type {e.comp}, nothing decoded ({out}); "
                             f"first bytes {blob[:32].hex(' ')}")
        self.codec_for.setdefault(e.comp, codec)
        return codec, out

    def find(self, name):
        return self.by_name.get(name.lower().replace("\\", "/"))
