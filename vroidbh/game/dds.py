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
