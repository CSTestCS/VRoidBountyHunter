"""Common filename hashes used by game archives, for matching record fields."""
import zlib

try:
    import xxhash
except ImportError:  # pragma: no cover
    xxhash = None

M32, M64 = 0xFFFFFFFF, 0xFFFFFFFFFFFFFFFF


def fnv1_32(b):
    h = 0x811C9DC5
    for c in b:
        h = (h * 0x01000193) & M32; h ^= c
    return h


def fnv1a_32(b):
    h = 0x811C9DC5
    for c in b:
        h ^= c; h = (h * 0x01000193) & M32
    return h


def fnv1_64(b):
    h = 0xCBF29CE484222325
    for c in b:
        h = (h * 0x100000001B3) & M64; h ^= c
    return h


def fnv1a_64(b):
    h = 0xCBF29CE484222325
    for c in b:
        h ^= c; h = (h * 0x100000001B3) & M64
    return h


def djb2(b):
    h = 5381
    for c in b:
        h = (h * 33 + c) & M32
    return h


def djb2a(b):
    h = 5381
    for c in b:
        h = ((h * 33) ^ c) & M32
    return h


def sdbm(b):
    h = 0
    for c in b:
        h = (c + (h << 6) + (h << 16) - h) & M32
    return h


def joaat(b):
    h = 0
    for c in b:
        h = (h + c) & M32; h = (h + (h << 10)) & M32; h ^= h >> 6
    h = (h + (h << 3)) & M32; h ^= h >> 11; h = (h + (h << 15)) & M32
    return h


def murmur3_32(b, seed=0):
    c1, c2 = 0xCC9E2D51, 0x1B873593
    h = seed
    n = len(b) // 4 * 4
    for i in range(0, n, 4):
        k = int.from_bytes(b[i:i + 4], "little")
        k = (k * c1) & M32; k = ((k << 15) | (k >> 17)) & M32; k = (k * c2) & M32
        h ^= k; h = ((h << 13) | (h >> 19)) & M32; h = (h * 5 + 0xE6546B64) & M32
    k = 0
    tail = b[n:]
    for i, c in enumerate(tail):
        k |= c << (8 * i)
    if tail:
        k = (k * c1) & M32; k = ((k << 15) | (k >> 17)) & M32; k = (k * c2) & M32; h ^= k
    h ^= len(b)
    h ^= h >> 16; h = (h * 0x85EBCA6B) & M32; h ^= h >> 13; h = (h * 0xC2B2AE35) & M32; h ^= h >> 16
    return h


HASHES = {
    "crc32": lambda b: zlib.crc32(b) & M32,
    "fnv1_32": fnv1_32, "fnv1a_32": fnv1a_32, "fnv1_64": fnv1_64, "fnv1a_64": fnv1a_64,
    "djb2": djb2, "djb2a": djb2a, "sdbm": sdbm, "joaat": joaat, "murmur3_32": murmur3_32,
}
if xxhash is not None:
    HASHES["xxh32"] = lambda b: xxhash.xxh32_intdigest(b)
    HASHES["xxh64"] = lambda b: xxhash.xxh64_intdigest(b)
    HASHES["xxh3_64"] = lambda b: xxhash.xxh3_64_intdigest(b)


def variants(name):
    """Spellings a game might hash: case, slash direction, prefix."""
    out = {"asis": name, "lower": name.lower(), "upper": name.upper(),
           "backslash": name.replace("/", "\\"), "lower_backslash": name.lower().replace("/", "\\"),
           "upper_backslash": name.upper().replace("/", "\\")}
    if name.lower().startswith("data/"):
        out["nodata"] = name[5:]
        out["nodata_lower"] = name[5:].lower()
    out["slash_prefix"] = "/" + name
    return {k: v.encode("utf-8", "replace") for k, v in out.items()}
