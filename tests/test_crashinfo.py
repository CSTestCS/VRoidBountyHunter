import struct

from vroidbh.game import crashinfo as ci


def test_wer_fields():
    text = ("Version=1\nEventType=APPCRASH\nSig[0].Name=Application Name\nSig[0].Value=TangoPC.exe\n"
            "Sig[3].Name=Fault Module Name\nSig[3].Value=TangoPC.exe\n"
            "Sig[6].Name=Exception Code\nSig[6].Value=c0000005\n"
            "Sig[7].Name=Exception Offset\nSig[7].Value=00000000000a1234\n")
    f = ci._wer_fields(text)
    assert f["Fault Module Name"] == "TangoPC.exe" and f["Exception Code"] == "c0000005"
    assert int(f["Exception Offset"], 16) == 0xa1234


def test_code_near_reads_the_right_bytes(tmp_path):
    # A minimal PE: one .text section at RVA 0x1000, file offset 0x400.
    data = bytearray(0x400 + 0x200)
    data[:2] = b"MZ"
    struct.pack_into("<I", data, 0x3C, 0x80)
    data[0x80:0x84] = b"PE\0\0"
    struct.pack_into("<H", data, 0x86, 1)          # one section
    struct.pack_into("<H", data, 0x94, 0xF0)       # optional header size
    struct.pack_into("<8sIIII", data, 0x80 + 24 + 0xF0, b".text", 0x200, 0x1000, 0x200, 0x400)
    for i in range(0x200):
        data[0x400 + i] = i & 0xFF
    exe = tmp_path / "TangoPC.exe"
    exe.write_bytes(bytes(data))
    out = ci.code_near(exe, 0x1080)
    assert "crash at 0x1080" in out and "00001080*" in out
    assert "80 81 82 83" in out


def test_collect_without_anything_is_quiet(tmp_path, monkeypatch):
    monkeypatch.setenv("ProgramData", str(tmp_path / "pd"))
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "la"))
    monkeypatch.setenv("APPDATA", str(tmp_path / "ad"))
    monkeypatch.setenv("USERPROFILE", str(tmp_path / "up"))
    assert ci.collect(tmp_path) == ""


def test_collect_finds_a_wer_report(tmp_path, monkeypatch):
    pd = tmp_path / "pd"
    d = pd / "Microsoft" / "Windows" / "WER" / "ReportArchive" / "AppCrash_TangoPC.exe_abc"
    d.mkdir(parents=True)
    (d / "Report.wer").write_bytes("Sig[6].Name=Exception Code\nSig[6].Value=c0000005\n".encode("utf-16"))
    for k, v in (("ProgramData", pd), ("LOCALAPPDATA", tmp_path / "la"), ("APPDATA", tmp_path / "a"),
                 ("USERPROFILE", tmp_path / "u")):
        monkeypatch.setenv(k, str(v))
    out = ci.collect(tmp_path)
    assert "Exception Code: c0000005" in out
