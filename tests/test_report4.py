import pytest

from vroidbh.game.buny_format import Archive, FormatMismatch
from vroidbh.game.report4 import build as build_report
from tests.real_layout import build, J
from tests.synthetic_buny import BONES


def test_reader(tmp_path):
    arc = Archive(build(tmp_path / "data.buny"))
    assert len(arc.entries) == 10
    e = arc.find(J.upper() + "JANGO_BF.BIN")  # the exe uses upper-case backslash paths
    assert e is not None
    codec, data = arc.read(e)
    assert codec == "zstd blocks" and data[:4] == b"MDL1"
    stored = arc.find("data/materials/test_decal.dds")
    assert arc.read(stored)[0] == "stored"


def test_reader_rejects_wrong_layout(tmp_path):
    with pytest.raises(FormatMismatch):
        Archive(build(tmp_path / "data.buny", corrupt=True))


def test_report_v4(tmp_path):
    build(tmp_path / "data.buny")
    build(tmp_path / "data_1.buny", update=True)
    rep = build_report(tmp_path, ["data.buny", "data_1.buny"])
    assert "SECTION FAILED" not in rep, rep[rep.find("SECTION FAILED"):][:2000]
    assert "type 5: zstd blocks" in rep
    assert "texture signature check: {'DDS OK'" in rep
    assert "fnv1a_64/lower" in rep  # lookup-block hash identified
    # the update archive's copy of the model is the one analysed
    assert "--- data_1.buny" in rep and f"{J}jango_bf.bin" in rep
    model = rep[rep.index(f"### {J}jango_bf.bin"):]
    model = model[:model.index("\n--- ")]
    for b in BONES:
        assert b in model
    assert "4x4 column-major: 12 found in 1 evenly spaced run" in model
    assert "structure map" in model and "bulk" in model
    anim = rep[rep.index(f"### {J}animations/jango_standidle01.abin"):]
    assert "unit quaternions at stride 4" in anim
    assert "Jango animation files in total" in rep and "jango_run.abin" in rep
    assert "files in both archives: 6" in rep


def test_report_v4_falls_back(tmp_path):
    build(tmp_path / "data.buny", corrupt=True)
    rep = build_report(tmp_path, ["data.buny"])
    assert "FORMAT CHECK FAILED" in rep and "Falling back" in rep
