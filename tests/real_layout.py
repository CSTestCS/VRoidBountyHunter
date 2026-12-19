"""Synthetic archives in the measured .buny layout (header offset/size pairs,
40-byte records, names after the table, absolute data offsets, lookup block
at the end). File contents are generic stand-ins."""
import struct

import numpy as np
import zstandard
from vroidbh.game.buny_format import encode_blocks

from vroidbh.game.buny_format import MAGIC, REC
from vroidbh.game.hashes import fnv1a_64
from tests.synthetic_buny import model_blob, anim_blob, aset_blob, dds_blob

J = "data/actors/characters/jango/"


def files(update=False):
    fs = [
        ("compiledshaders/direct3d11/alpha_tested.frag", b"// shader\n" * 30, 5),
        (J + "jango_bf.bin", model_blob(), 5),
        (J + "jangopack_bf.bin", model_blob(), 5),
        (J + "textures/jangomap_rgba_bf.dds", dds_blob(9), 5),
        ("data/actors/characters/thug/thug_bf.bin", model_blob(), 5),
        ("data/materials/test_decal.dds", dds_blob(3), 0),
    ]
    if not update:
        fs += [
            ("data/actors/asets/biped_core_male.aset", aset_blob(), 5),
            (J + "animations/jango_standidle01.abin", anim_blob(), 5),
            (J + "animations/jango_run.abin", anim_blob(20), 5),
            (J + "animations/jango_breathrelax.abin", anim_blob(12), 0),
        ]
    return fs


def build(path, update=False, corrupt=False):
    fs = files(update)
    n = len(fs)
    names = b""
    noffs = []
    for name, _, _ in fs:
        noffs.append((len(names), len(name)))
        names += name.encode() + b"\0"
    table_off, table_size = 80, 40 * n
    names_off = table_off + table_size
    data = b""
    recs = []
    pos = names_off + len(names)
    for (name, blob, comp), (no, nl) in zip(fs, noffs):
        stored = encode_blocks(blob, comp, block_size=4096) if comp in (3, 5) else blob
        recs.append(REC.pack(comp, len(blob), no, nl, pos, len(stored)))
        data += stored
        pos += len(stored)
    lookup = b"\0" * 16 + struct.pack("<QQ", n * 2 + 1, n)
    lookup += b"".join(struct.pack("<QQ", fnv1a_64(name.lower().encode()), i) for i, (name, _, _) in enumerate(fs))
    lookup_off = pos
    hdr = MAGIC + struct.pack("<8Q", 0, 0, table_off, table_size, names_off, len(names), lookup_off, len(lookup))
    if corrupt:
        hdr = MAGIC + struct.pack("<8Q", 0, 0, table_off, table_size + 8, names_off, len(names), lookup_off, len(lookup))
    with open(path, "wb") as f:
        f.write(hdr + b"".join(recs) + names + data + lookup)
    return path
