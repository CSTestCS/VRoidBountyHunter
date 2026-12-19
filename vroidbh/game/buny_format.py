"""Reader for the .buny archives of the 2024 PC release, layout as measured
from the player's own game report (see docs/REVERSE_ENGINEERING.md).

Header (80 bytes):
  0x00  "BunyArchTheForge"
  0x10  u64 x2   reserved (0)
  0x20  u64 table offset     u64 table size   (40-byte records)
  0x30  u64 names offset     u64 names size   (NUL-terminated full paths)
  0x40  u64 lookup offset    u64 lookup size  (hash table at the end of the file)
Record (40 bytes):
  +0  u64 format (0 = raw, 3 = LZ4 blocks, 5 = Zstandard blocks)
  +8  u64 unpacked size
  +16 u32 name offset (from names offset)   +20 u32 name length
  +24 u64 data offset (absolute)
  +32 u64 stored size
Block formats (3, 5): a 24-byte header (u64 block size, u64 last block
size, u64 block count), then one u64 pointer per block: bit 0 = compressed,
bits 1-40 = offset from the end of the pointer table, bits 41-63 = stored
size minus one. Compressed blocks are standard Zstandard frames (5) or raw
LZ4 blocks (3); uncompressed blocks are stored as-is.

The layout matches The Forge's open-source "Buny archive" (BunyArchTheForge).
Every value is checked against the file before it is trusted.
"""
import struct
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from .codecs import try_all

try:
    import zstandard
except ImportError:  # pragma: no cover
    zstandard = None
try:
    import lz4.block as lz4block
except ImportError:  # pragma: no cover
    lz4block = None

RAW, LZ4_BLOCKS, ZSTD_BLOCKS = 0, 3, 5
BLOCK_HDR = struct.Struct("<QQQ")


def decode_blocks(blob, fmt, expected):
    """Decode a block-format file (formats 3 and 5)."""
    if len(blob) < BLOCK_HDR.size:
        raise ValueError("too short for a block header")
    block_size, last_size, count = BLOCK_HDR.unpack_from(blob)
    if count == 0:
        if expected:
            raise ValueError("no blocks but a non-zero size")
        return b""
    if last_size > block_size or block_size * (count - 1) + last_size != expected:
        raise ValueError(f"block header {block_size}/{last_size}/{count} doesn't add up to {expected}")
    table_end = BLOCK_HDR.size + 8 * count
    ptrs = struct.unpack_from(f"<{count}Q", blob, BLOCK_HDR.size)
    out = bytearray()
    zd = zstandard.ZstdDecompressor() if fmt == ZSTD_BLOCKS and zstandard else None
    for k, ptr in enumerate(ptrs):
        compressed = bool(ptr & 1)
        offset = (ptr >> 1) & ((1 << 40) - 1)
        size = ((ptr >> 41) & ((1 << 23) - 1)) + 1
        raw_size = block_size if k < count - 1 else last_size
        start = table_end + offset
        chunk = blob[start:start + size]
        if len(chunk) != size:
            raise ValueError(f"block {k} runs past the end of the file data")
        if not compressed:
            if size != raw_size:
                raise ValueError(f"stored block {k} is {size} bytes, expected {raw_size}")
            out += chunk
        elif fmt == ZSTD_BLOCKS:
            if zd is None:
                raise ValueError("zstandard not available")
            part = zd.decompress(chunk, max_output_size=raw_size)
            if len(part) != raw_size:
                raise ValueError(f"block {k} unpacked to {len(part)}, expected {raw_size}")
            out += part
        elif fmt == LZ4_BLOCKS:
            if lz4block is None:
                raise ValueError("lz4 not available")
            out += lz4block.decompress(chunk, uncompressed_size=raw_size)
        else:
            raise ValueError(f"unknown block format {fmt}")
    return bytes(out)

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
            data_ok = off + csize <= self.lookup_off or off >= self.lookup_off + self.lookup_size
            if not (self.names_off + self.names_size <= off and off + csize <= self.size and data_ok):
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
        # The lookup block ends the file as shipped; installed mods append file
        # data after it (the game reads each file at its record's offset).
        if self.lookup_off + self.lookup_size > s:
            raise FormatMismatch(f"lookup block {self.lookup_off}+{self.lookup_size} runs past the file ({s})")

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
        if e.comp == RAW:
            return "stored", blob
        if e.comp in (LZ4_BLOCKS, ZSTD_BLOCKS):
            try:
                return ("zstd blocks" if e.comp == ZSTD_BLOCKS else "lz4 blocks"), decode_blocks(blob, e.comp, e.usize)
            except Exception as err:  # noqa: BLE001 - fall through to the generic attempts, then report
                block_err = f"{type(err).__name__}: {err}"
        else:
            block_err = None
        order = [self.codec_for[e.comp]] if e.comp in self.codec_for else ["zstd"]
        codec, out = try_all(blob, e.usize, order=order, with_oodle=with_oodle)
        if codec is None or codec == "stored" and e.csize != e.usize:
            raise ValueError(f"{e.name}: type {e.comp}, nothing decoded (blocks: {block_err}; others: {out}); "
                             f"first bytes {blob[:64].hex(' ')}")
        self.codec_for.setdefault(e.comp, codec)
        return codec, out

    def find(self, name):
        return self.by_name.get(name.lower().replace("\\", "/"))


def encode_blocks(data, fmt=ZSTD_BLOCKS, block_size=262144, level=19, store_threshold=1.0):
    """Encode data in The Forge block format (the inverse of decode_blocks).

    A block is kept uncompressed when compressing doesn't make it smaller
    (times store_threshold), as The Forge's own tool does.
    """
    count = max(1, -(-len(data) // block_size)) if data else 0
    last = len(data) - block_size * (count - 1) if count else 0
    zc = zstandard.ZstdCompressor(level=level) if fmt == ZSTD_BLOCKS else None
    ptrs, body = [], bytearray()
    for k in range(count):
        raw = data[k * block_size:(k + 1) * block_size]
        packed = zc.compress(raw) if zc else lz4block.compress(raw, store_size=False)
        compressed = len(packed) < len(raw) * store_threshold
        chunk = packed if compressed else raw
        if not 1 <= len(chunk) <= 1 << 23 or len(body) >= 1 << 40:
            raise ValueError("block too large for the pointer format")
        ptrs.append(int(compressed) | (len(body) << 1) | ((len(chunk) - 1) << 41))
        body += chunk
    return BLOCK_HDR.pack(block_size if count else 0, last, count) + struct.pack(f"<{count}Q", *ptrs) + bytes(body)
