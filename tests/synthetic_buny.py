"""Synthetic .buny archives in several plausible layouts, for testing the
automatic analysis. The layouts are invented: they exercise each detection
path, not the real game's format."""
import random
import struct
import zlib

import numpy as np
import zstandard
import lz4.block

from vroidbh.game.buny import MAGIC
from vroidbh.game.hashes import fnv1a_64
from vroidbh.mathutil import qnorm

BONES = ["root", "pelvis", "spine1", "spine2", "neck", "head",
         "l_clavicle", "l_upperarm", "l_forearm", "r_clavicle", "r_upperarm", "r_forearm"]
PARENTS = [-1, 0, 1, 2, 3, 4, 3, 6, 7, 3, 9, 10]


def model_blob():
    n = len(BONES)
    names = b"".join(s.encode() + b"\0" for s in BONES)
    parents = np.array(PARENTS, "<i2").tobytes()
    mats = b""
    y = 0.0
    for i in range(n):
        y += 0.15
        m = np.eye(4); m[:3, 3] = [0.05 * (i % 3), y, 0.0]
        mats += m.T.astype("<f4").tobytes()  # column-major
    rng = np.random.default_rng(1)
    verts = np.zeros((300, 8), "<f4")
    verts[:, 0:3] = rng.uniform([-0.3, 0, -0.2], [0.3, 1.8, 0.2], (300, 3))
    nrm = rng.normal(size=(300, 3)); verts[:, 3:6] = nrm / np.linalg.norm(nrm, axis=1)[:, None]
    verts[:, 6:8] = rng.uniform(0, 1, (300, 2))
    tris = []
    for i in range(298):
        tris += [i, i + 1, i + 2]
    idx = np.array(tris, "<u2").tobytes()
    parts = [names, parents, mats, verts.tobytes(), idx]
    off, offs = 64, []
    for p in parts:
        offs.append(off); off += (len(p) + 15) // 16 * 16
    hdr = b"MDL1" + struct.pack("<IIIIIIII", n, 300, len(tris), *offs[:5]).ljust(60, b"\0")
    body = b"".join(p.ljust((len(p) + 15) // 16 * 16, b"\0") for p in parts)
    return hdr + body


def anim_blob(frames=30):
    n = len(BONES)
    q = []
    for f in range(frames):
        for b in range(n):
            a = 0.1 * np.sin(f / 5 + b)
            q.append(qnorm([np.sin(a / 2), 0, 0, np.cos(a / 2)]))
    return b"ANM1" + struct.pack("<II", n, frames) + b"\0" * 4 + np.array(q, "<f4").tobytes()


def aset_blob():
    return b"ASET" + struct.pack("<I", 2) + b"biped_run\0anims/biped_run.abin\0biped_idle\0"


def dds_blob(k):
    return b"DDS " + struct.pack("<I", 124) + bytes(range(256)) * (k + 1)


def files():
    fs = [(f"data/actors/characters/thug/textures/t{k}.dds", dds_blob(k)) for k in range(6)]
    fs += [
        ("data/actors/characters/jango/jango_bf.bin", model_blob()),
        ("data/actors/characters/jango/textures/jangomap_rgba_bf.dds", dds_blob(9)),
        ("data/actors/characters/thug/thug_bf.bin", model_blob()[::-1][::-1]),
        ("data/actors/asets/biped_core_male.aset", aset_blob()),
        ("anims/biped_run.abin", anim_blob()),
        ("anims/other.abin", anim_blob(10)),
        ("compiledshaders/vulkan/ui.frag", b"#version 450\nvoid main(){}\n" * 20),
    ]
    return fs


COMP = {
    "zlib": zlib.compress,
    "zstd": lambda b: zstandard.ZstdCompressor().compress(b),
    "lz4": lambda b: lz4.block.compress(b, store_size=False),
    "stored": lambda b: b,
}


def build(path, layout="offset", codec="zlib", mult=1):
    fs = files()
    random.Random(3).shuffle(fs)
    recs, names_region, data = [], b"", b""
    if layout == "tree":
        # directories become records; each record has a component name and a parent index
        nodes, index = [], {}
        def node(parts):
            key = "/".join(parts)
            if key in index:
                return index[key]
            parent = node(parts[:-1]) if len(parts) > 1 else -1
            index[key] = len(nodes); nodes.append((parts[-1], parent, None))
            return index[key]
        for name, blob in fs:
            parts = name.split("/")
            parent = node(parts[:-1])
            index[name] = len(nodes); nodes.append((parts[-1], parent, blob))
        entries = nodes
    else:
        entries = [(n, -1, b) for n, b in fs]

    blobs = []
    for name, parent, blob in entries:
        comp = COMP[codec](blob) if blob is not None else b""
        blobs.append(comp)
    n = len(entries)
    table_end = 80 + 40 * n
    block_end = table_end + 80
    if layout in ("offset", "tree"):
        name_offs = []
        for name, _, _ in entries:
            name_offs.append(len(names_region)); names_region += name.encode() + b"\0"
    elif layout == "hash":
        shuffled = [e[0] for e in entries]; random.Random(9).shuffle(shuffled)
        names_region = b"".join(s.encode() + b"\0" for s in shuffled)
    names_end = block_end + len(names_region)
    data_start = (names_end + 4095) // 4096 * 4096
    pos = data_start
    for k, ((name, parent, blob), comp) in enumerate(zip(entries, blobs)):
        if layout == "adjacent":
            data += name.encode() + b"\0"; pos += len(name) + 1
        pad = (-pos) % (16 * mult)
        data += b"\0" * pad; pos += pad
        usize = len(blob) if blob is not None else 0
        if layout == "offset":
            recs.append(struct.pack("<QQQQQ", name_offs[k], pos, len(comp), usize, 0))
        elif layout == "tree":
            recs.append(struct.pack("<IIQIIQQ", name_offs[k], parent & 0xFFFFFFFF, pos if blob is not None else data_start,
                                    len(comp), usize, 0, 0))
        elif layout == "hash":
            recs.append(struct.pack("<QQIIQQ", fnv1a_64(name.lower().encode()), pos - data_start, len(comp), usize, 0, 0))
        elif layout in ("adjacent", "nonames"):
            recs.append(struct.pack("<QQQQQ", (pos // mult) if mult > 1 else pos, len(comp), usize, k * 7919 % 65536, 0))
        data += comp; pos += len(comp)
    hdr = MAGIC + struct.pack("<8Q", 0, 0, 80, table_end, block_end, names_end, 0, 0)
    out = hdr + b"".join(recs) + b"\0" * 80 + names_region
    out += b"\0" * (data_start - len(out)) + data
    with open(path, "wb") as f:
        f.write(out)
    return path
