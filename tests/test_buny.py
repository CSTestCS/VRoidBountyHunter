"""Analyzer mechanics on a synthetic archive built to the observed header layout.

The record layout here is invented for the test; it only checks that the
analyzer reads the header, splits regions and finds offset columns.
"""
import struct
import zlib

from vroidbh.game.buny import MAGIC, analyze_archive, read_header, analyze_exe, signature
from vroidbh.game.inspect import full_report


def make_archive(path, n=50):
    names = b"".join(f"file{i}.bin\0".encode() for i in range(n))
    table_off = 80
    table_end = table_off + 40 * n
    block_end = table_end + 80
    names_end = block_end + len(names)
    data, recs, pos = b"", b"", names_end
    for i in range(n):
        blob = zlib.compress(bytes(range(256)) * (i + 1))
        recs += struct.pack("<QQQQQ", i * 7, pos, len(blob), 256 * (i + 1), 0)
        data += blob; pos += len(blob)
    hdr = MAGIC + struct.pack("<8Q", 0, 0, table_off, table_end, block_end, names_end, 0, 0)
    path.write_bytes(hdr + recs + b"\0" * 80 + names + data)


def test_analyze_synthetic(tmp_path):
    p = tmp_path / "data.buny"; make_archive(p)
    with open(p, "rb") as f:
        q, _ = read_header(f)
    assert q[2] == 80
    rep = analyze_archive(p)
    assert "as 40-byte records (50 records)" in rep
    assert "column +8: {'zlib': 50}" in rep
    assert "file0.bin" in rep


def test_full_report_and_exe(tmp_path):
    make_archive(tmp_path / "data.buny")
    (tmp_path / "Game.exe").write_bytes(b"\0junk\0data_%d.buny\0" + "anim/skeleton".encode("utf-16-le") + b"\0\0")
    rep = full_report(tmp_path, ["data.buny", "data_1.buny"])
    assert "data_%d.buny" in rep and "anim/skeleton" in rep
    assert "== files in game folder" in rep


def test_signature():
    assert signature(b"\x28\xb5\x2f\xfd....") == "zstd"
    assert signature(zlib.compress(b"x")) == "zlib"
