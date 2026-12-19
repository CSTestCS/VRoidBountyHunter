"""Minimal DDS writer: uncompressed RGBA8 sRGB with a full mip chain (DX10 header).

The game's own textures use the DX10 header (BC7 sRGB). Uncompressed RGBA8
sRGB is a standard DXGI format every DDS loader handles, so the avatar's
texture keeps full quality without a block-compression encoder.
"""
import struct

import numpy as np

DXGI_R8G8B8A8_UNORM_SRGB = 29
_DDSD = 0x1 | 0x2 | 0x4 | 0x8 | 0x1000 | 0x20000      # caps, height, width, pitch, pixelformat, mipmapcount
_CAPS = 0x8 | 0x1000 | 0x400000                         # complex, texture, mipmap


def _srgb_to_linear(c):
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def _linear_to_srgb(c):
    return np.where(c <= 0.0031308, c * 12.92, 1.055 * np.power(np.maximum(c, 0), 1 / 2.4) - 0.055)


def mip_chain(rgba):
    """List of uint8 (h, w, 4) levels down to 1x1, filtered in linear light."""
    levels = [np.ascontiguousarray(rgba, np.uint8)]
    lin = np.concatenate([_srgb_to_linear(rgba[..., :3] / 255.0), rgba[..., 3:] / 255.0], axis=2)
    while lin.shape[0] > 1 or lin.shape[1] > 1:
        h, w = lin.shape[:2]
        if h > 1:
            lin = lin[: h // 2 * 2]
            lin = (lin[0::2] + lin[1::2]) / 2
        if w > 1:
            lin = lin[:, : w // 2 * 2]
            lin = (lin[:, 0::2] + lin[:, 1::2]) / 2
        out = np.concatenate([_linear_to_srgb(lin[..., :3]), lin[..., 3:]], axis=2)
        levels.append(np.clip(np.round(out * 255), 0, 255).astype(np.uint8))
    return levels


def write_dds(rgba):
    rgba = np.asarray(rgba, np.uint8)
    h, w = rgba.shape[:2]
    levels = mip_chain(rgba)
    head = struct.pack("<4sIIIIIII", b"DDS ", 124, _DDSD, h, w, w * 4, 0, len(levels))
    head += b"\0" * 44
    head += struct.pack("<II4sIIIII", 32, 0x4, b"DX10", 0, 0, 0, 0, 0)
    head += struct.pack("<IIIII", _CAPS, 0, 0, 0, 0)
    head += struct.pack("<IIIII", DXGI_R8G8B8A8_UNORM_SRGB, 3, 0, 1, 0)
    assert len(head) == 148
    return head + b"".join(l.tobytes() for l in levels)


def read_dds_header(blob):
    """(width, height, mip count, dxgi format or None) of a DDS file."""
    if blob[:4] != b"DDS ":
        raise ValueError("not a DDS file")
    h, w = struct.unpack_from("<II", blob, 12)
    mips = struct.unpack_from("<I", blob, 28)[0]
    fourcc = blob[84:88]
    fmt = struct.unpack_from("<I", blob, 128)[0] if fourcc == b"DX10" else None
    return w, h, mips, fmt


# ---- BC7 (the game's own texture format) ---------------------------------
#
# Mode 6 only: one colour line per 4x4 block, RGBA endpoints of 7 bits plus a
# shared-per-endpoint p-bit, and 4-bit indices. Simple, and close to what the
# game's own textures look like on a single-material avatar atlas.

DXGI_BC7_UNORM, DXGI_BC7_UNORM_SRGB = 98, 99
_W4 = np.array([0, 4, 9, 13, 17, 21, 26, 30, 34, 38, 43, 47, 51, 55, 60, 64], np.int32)


def _blocks(level):
    h, w = level.shape[:2]
    ph, pw = -(-h // 4) * 4, -(-w // 4) * 4
    if (ph, pw) != (h, w):
        level = np.pad(level, ((0, ph - h), (0, pw - w), (0, 0)), mode="edge")
    b = level.reshape(ph // 4, 4, pw // 4, 4, 4).transpose(0, 2, 1, 3, 4)
    return b.reshape(-1, 16, 4).astype(np.float32)


def _quant_endpoint(e):
    """(n, 4) floats 0..255 -> (7-bit values (n, 4), p-bit (n,), reconstructed (n, 4))."""
    best = None
    for p in (0, 1):
        q = np.clip(np.round((e - p) / 2), 0, 127).astype(np.int32)
        rec = q * 2 + p
        err = ((rec - e) ** 2).sum(1)
        if best is None:
            best = [q, np.full(len(e), p, np.int32), rec, err]
        else:
            take = err < best[3]
            best[0][take], best[1][take], best[2][take], best[3][take] = q[take], p, rec[take], err[take]
    return best[0], best[1], best[2]


def _encode_mode6(px):
    """px: (n, 16, 4) float32 -> (n, 16) uint8 BC7 blocks."""
    n = len(px)
    mean = px.mean(1, keepdims=True)
    d = px - mean
    cov = np.einsum("nki,nkj->nij", d, d)
    axis = np.ones((n, 4), np.float32) / 2
    for _ in range(8):
        axis = np.einsum("nij,nj->ni", cov, axis)
        axis /= np.linalg.norm(axis, axis=1, keepdims=True) + 1e-12
    t = np.einsum("nki,ni->nk", d, axis)
    e0 = np.clip(mean[:, 0] + t.min(1, keepdims=True) * axis, 0, 255)
    e1 = np.clip(mean[:, 0] + t.max(1, keepdims=True) * axis, 0, 255)
    q0, p0, r0 = _quant_endpoint(e0)
    q1, p1, r1 = _quant_endpoint(e1)
    line = (r1 - r0).astype(np.float32)
    ll = (line ** 2).sum(1)
    tt = np.einsum("nki,ni->nk", px - r0[:, None], line) / np.maximum(ll, 1e-6)[:, None]
    idx = np.abs(tt[..., None] * 64 - _W4).argmin(-1).astype(np.int32)
    idx[ll < 1e-6] = 0
    # The first pixel's index must have its top bit clear: swap the endpoints if not.
    sw = idx[:, 0] >= 8
    q0[sw], q1[sw] = q1[sw].copy(), q0[sw].copy()
    p0[sw], p1[sw] = p1[sw].copy(), p0[sw].copy()
    idx[sw] = 15 - idx[sw]

    cols = []
    def put(v, nbits):
        for k in range(nbits):
            cols.append((v >> k) & 1)
    put(np.full(n, 1 << 6, np.int32), 7)                 # mode 6
    for c in range(4):
        put(q0[:, c], 7); put(q1[:, c], 7)
    put(p0, 1); put(p1, 1)
    put(idx[:, 0], 3)
    for k in range(1, 16):
        put(idx[:, k], 4)
    bits = np.stack(cols, 1).astype(np.uint8)
    return np.packbits(bits, axis=1, bitorder="little")


def encode_bc7(level, chunk=32768):
    px = _blocks(np.asarray(level, np.uint8))
    return b"".join(_encode_mode6(px[i:i + chunk]).tobytes() for i in range(0, len(px), chunk))


def decode_bc7_mode6(data, w, h):
    """Decoder for the blocks written above (tests and self-checks)."""
    raw = np.frombuffer(data, np.uint8)[: (-(-w // 4)) * (-(-h // 4)) * 16].reshape(-1, 16)
    bits = np.unpackbits(raw, axis=1, bitorder="little").astype(np.int32)
    pos = [0]
    def get(nbits):
        v = sum(bits[:, pos[0] + k] << k for k in range(nbits))
        pos[0] += nbits
        return v
    if np.any(get(7) != 1 << 6):
        raise ValueError("not a BC7 mode 6 block")
    e = np.zeros((len(raw), 2, 4), np.int32)
    for c in range(4):
        e[:, 0, c] = get(7); e[:, 1, c] = get(7)
    pb = [get(1), get(1)]
    e = e * 2 + np.stack(pb, 1)[:, :, None]
    idx = np.stack([get(3)] + [get(4) for _ in range(15)], 1)
    wgt = _W4[idx][..., None]
    px = ((64 - wgt) * e[:, None, 0] + wgt * e[:, None, 1] + 32) >> 6
    bw, bh = -(-w // 4), -(-h // 4)
    img = px.reshape(bh, bw, 4, 4, 4).transpose(0, 2, 1, 3, 4).reshape(bh * 4, bw * 4, 4)
    return img[:h, :w].astype(np.uint8)


def write_bc7_dds(rgba, template=None, srgb=True):
    """BC7 DDS with a full mip chain. With template (an original DDS of the same
    size and format), its 148-byte header is kept as it is."""
    rgba = np.asarray(rgba, np.uint8)
    h, w = rgba.shape[:2]
    levels = mip_chain(rgba)
    body = b"".join(encode_bc7(l) for l in levels)
    if template is not None:
        tw, th, tm, tf = read_dds_header(template)
        if (tw, th, tm) == (w, h, len(levels)) and tf in (DXGI_BC7_UNORM, DXGI_BC7_UNORM_SRGB):
            out = bytes(template[:148]) + body
            return out
    fmt = DXGI_BC7_UNORM_SRGB if srgb else DXGI_BC7_UNORM
    flags = 0x1 | 0x2 | 0x4 | 0x1000 | 0x20000 | 0x80000  # caps, h, w, pixelformat, mipcount, linearsize
    head = struct.pack("<4sIIIIIII", b"DDS ", 124, flags, h, w, (-(-w // 4)) * (-(-h // 4)) * 16, 0, len(levels))
    head += b"\0" * 44
    head += struct.pack("<II4sIIIII", 32, 0x4, b"DX10", 0, 0, 0, 0, 0)
    head += struct.pack("<IIIII", _CAPS, 0, 0, 0, 0)
    head += struct.pack("<IIIII", fmt, 3, 0, 1, 0)
    return head + body


def bc7_alpha_estimate(blob):
    """Typical alpha (0..255) of a BC7 DDS's top mip level, from the blocks'
    alpha endpoints (no full decode). Modes 0-3 have no alpha (255)."""
    w, h, _, fmt = read_dds_header(blob)
    if fmt not in (DXGI_BC7_UNORM, DXGI_BC7_UNORM_SRGB):
        raise ValueError("not a BC7 texture")
    n = (-(-w // 4)) * (-(-h // 4))
    raw = np.frombuffer(blob, np.uint8, n * 16, 148).reshape(n, 16)
    bits = np.unpackbits(raw, axis=1, bitorder="little").astype(np.int64)

    def field(sel, start, nbits):
        v = np.zeros(sel.sum(), np.int64)
        for k in range(nbits):
            v |= bits[sel, start + k] << k
        return v

    def expand(v, nbits):
        v = v << (8 - nbits)
        return v | (v >> nbits)

    mode = np.argmax(bits[:, :8] == 1, axis=1)
    mode[bits[:, :8].sum(1) == 0] = 8          # reserved/invalid
    alpha = np.full(n, 255.0)
    for m in (4, 5):
        sel = mode == m
        if not sel.any():
            continue
        start = m + 1
        rot = field(sel, start, 2)
        if m == 4:
            start += 3
            cbits, abits = 5, 6
        else:
            start += 2
            cbits, abits = 7, 8
        ch = [(field(sel, start + 2 * c * cbits, cbits), field(sel, start + (2 * c + 1) * cbits, cbits))
              for c in range(3)]
        astart = start + 6 * cbits
        a = (expand(field(sel, astart, abits), abits) + expand(field(sel, astart + abits, abits), abits)) / 2
        cav = [(expand(x, cbits) + expand(y, cbits)) / 2 for x, y in ch]
        res = a.astype(float)
        for r in (1, 2, 3):   # rotation swaps alpha with a colour channel
            res[rot == r] = cav[r - 1][rot == r]
        alpha[sel] = res
    sel = mode == 6
    if sel.any():
        a0 = field(sel, 7 + 6 * 7, 7); a1 = field(sel, 7 + 7 * 7, 7)
        p0 = field(sel, 63, 1); p1 = field(sel, 64, 1)
        alpha[sel] = ((a0 * 2 + p0) + (a1 * 2 + p1)) / 2
    sel = mode == 7
    if sel.any():
        start = 8 + 6 + 12 * 5
        a = sum(expand(field(sel, start + k * 5, 5), 5) for k in range(4)) / 4
        alpha[sel] = a
    return int(round(float(np.median(alpha))))
