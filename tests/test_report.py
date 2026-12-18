import re

import pytest

from vroidbh.game import autobuny
from vroidbh.game.report import build as build_report
from tests.synthetic_buny import build, BONES


@pytest.mark.parametrize("layout,codec", [
    ("offset", "zlib"), ("tree", "zstd"), ("hash", "lz4"), ("adjacent", "stored"), ("offset", "stored"),
])
def test_layout_detection(tmp_path, layout, codec):
    p = build(tmp_path / "data.buny", layout, codec)
    lay = autobuny.analyse(p)
    assert lay.table and lay.table[2] == 40, lay.notes
    assert lay.names, (lay.notes, lay.name_method)
    named = [n for n in lay.names if n]
    assert any(n.endswith("jango/jango_bf.bin") for n in named), (lay.name_method, named[:20])
    assert "FAILED" not in lay.codec_counts, (lay.codec_counts, lay.fails)
    if layout != "tree":
        assert "WRONG" not in str(lay.verify) and "OK" in str(lay.verify), lay.verify


@pytest.mark.parametrize("layout,codec", [("offset", "zlib"), ("tree", "zstd"), ("hash", "lz4")])
def test_full_report_finds_formats(tmp_path, layout, codec):
    build(tmp_path / "data.buny", layout, codec)
    (tmp_path / "TangoPC.exe").write_bytes(b"MZ" + b"\0" * 100)
    rep = build_report(tmp_path, ["data.buny", "data_1.buny"])
    assert "SECTION FAILED" in rep  # the fake exe has no PE header; the report must carry on
    model = rep[rep.index("### data/actors/characters/jango/jango_bf.bin"):]
    model = model[:model.index("\n### ") if "\n### " in model else None]
    for b in BONES:
        assert b in model
    assert "4x4 column-major: 12 found in 1 evenly spaced run" in model
    assert re.search(r"n=12 <i2 @\d+: \[-1, 0, 1, 2, 3, 4, 3, 6, 7, 3, 9, 10\]", model), model[-2000:]
    assert "stride guess 8 floats" in model
    assert "296 triangles" in model or "triangles, max index 299" in model
    anim = rep[rep.index("### anims/biped_run.abin"):]
    assert "unit quaternions at stride 4 floats" in anim
    assert "names in both archives" not in rep  # single archive


def test_nonames_falls_back_to_content(tmp_path):
    build(tmp_path / "data.buny", "nonames", "zlib", mult=16)
    rep = build_report(tmp_path, ["data.buny"])
    assert "content-based fallback" in rep
    assert "content-picked" in rep
    assert "4x4 column-major: 12 found in 1 evenly spaced run" in rep


def test_bone_hashes_found_in_animation():
    import struct
    import numpy as np
    from vroidbh.game import blobscan
    from vroidbh.game.hashes import HASHES
    bones = ["root", "pelvis", "spine1"]
    anim = struct.pack("<I", 3) + b"".join(struct.pack("<I", HASHES["crc32"](b.encode())) for b in bones)
    anim += np.zeros(64, "<f4").tobytes()
    text = "\n".join(blobscan.scan("a.abin", anim, bone_names=bones))
    assert "crc32 (asis) x3" in text


def test_scan_survives_random_bytes():
    import numpy as np
    from vroidbh.game import blobscan
    rng = np.random.default_rng(5)
    for n in (0, 1, 3, 7, 100, 4097, 200000):
        blobscan.scan("r", rng.integers(0, 256, n, dtype=np.uint8).tobytes(), bone_names=["a"])
