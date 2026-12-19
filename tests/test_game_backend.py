import struct

import numpy as np
import pytest

from vroidbh.game import sbh_model as sm, sbh_anim as sa
from vroidbh.game.buny_format import Archive
from vroidbh.game.convert import Options
from vroidbh.game import install as inst
from vroidbh.game.dds import write_dds, read_dds_header
from vroidbh.vrm import Vrm
from tests import synthetic_game as sg
from tests.make_humanoid import make_humanoid


def test_model_round_trip_exact():
    data = sg.model_bytes()
    assert sm.check_round_trip(data) is None
    m = sm.read(data)
    assert len(m.bones) == 47 and m.bones[0].parent == -1 and m.bones[0].name == "godnode"
    assert [len(x.indices) % 3 for x in m.meshes] == [0, 0, 0]
    assert sm.write(m) == data


def test_model_layout_matches_measured_offsets():
    data = sg.model_bytes()
    m0, sec = struct.unpack_from("<II", data)
    bones_p, names_p = struct.unpack_from("<QQ", data, 0x14)
    slots_p, rt_p = struct.unpack_from("<QQ", data, 0x28)
    # Offsets measured on the player model: same counts give the same layout.
    assert (bones_p, names_p, rt_p, slots_p, sec) == (0x70, 0x2F70, 0x3790, 0x3800, 0x3D00)
    six = sm.write(sg.model(n_meshes=6))
    assert struct.unpack_from("<I", six, 4)[0] == 0x41E0


def test_round_trip_notices_a_change():
    data = bytearray(sg.model_bytes())
    m = sm.read(bytes(data))
    off = 8 + 0x70 + 256 * 3 + 12 * 4 + 8   # a translation float of bone 3's local matrix
    data[off] ^= 0x40
    assert sm.check_round_trip(bytes(data)) is None  # still self-consistent: it's data, not layout
    assert sm.read(bytes(data)).bones[3].local[2, 3] != m.bones[3].local[2, 3]


def test_clip_read_both_layouts_and_patch():
    for old in (False, True):
        tracks = sg.sample_tracks(1.0, old=old)
        blob = sg.clip_old(tracks, 1.0) if old else sg.clip_new(tracks, 1.0)
        c = sa.read(blob)
        assert c.new == (not old) and len(c.tracks) == len(tracks)
        root_t = next(t for t in c.tracks if t.is_translation and t.bone == "root_joint")
        v = c.values(root_t)
        assert np.allclose(c.times(root_t), np.linspace(0, 1, 7), atol=1 / 128)
        rot = np.tile([0, 0, 0, 1.0], (31, 1))
        out = sa.patch(c, {"root_joint": 1.5}, {"Hair1": rot})
        c2 = sa.read(out)
        assert len(c2.tracks) == len(c.tracks) + 1
        assert out[:len(blob)][200:] == blob[200:] or not old  # old data untouched beyond the header
        t2 = next(t for t in c2.tracks if t.is_translation and t.bone == "root_joint")
        assert np.allclose(c2.values(t2), v * 1.5, atol=2 ** -12)
        h = next(t for t in c2.tracks if t.bone == "Hair1")
        assert np.allclose(c2.values(h)[:, 3], 1, atol=1e-3)
        assert np.isclose(c2.times(h)[-1], 1.0, atol=1 / 64)


def test_new_clip_keeps_events():
    blob = sg.clip_new(sg.sample_tracks(0.7), 0.7)
    ev = struct.unpack_from("<Q", blob, 24)[0]
    out = sa.patch(sa.read(blob), {"root_joint": 0.9}, {})
    assert struct.unpack_from("<Q", out, 24)[0] == ev and out[ev:len(blob)] == blob[ev:]


def test_dds_header():
    d = write_dds(np.zeros((64, 32, 4), np.uint8))
    assert read_dds_header(d) == (32, 64, 7, 29)
    assert len(d) == 148 + 4 * sum(max(1, 32 >> k) * max(1, 64 >> k) for k in range(7))


@pytest.mark.parametrize("version", [1, 0])
def test_convert_keeps_proportions_and_height(tmp_path, version):
    from vroidbh.game.convert import convert
    from vroidbh.scale import rescale_vrm
    vrm = Vrm.load(make_humanoid(tmp_path / "a.vrm", version=version))
    jango = sm.read(sg.model_bytes())
    rescale_vrm(vrm, jango.height())
    conv = convert(vrm, jango, Options())
    m = conv.model
    assert [b.name for b in m.bones[:47]] == [b.name for b in jango.bones]
    assert conv.stats["spring_bones"] == 3 and len(conv.rig.chains) == 1
    w = m.world()
    jw = jango.world()
    # Orientation is Jango's, positions are the avatar's.
    for i in range(47):
        assert np.allclose(w[i][:3, :3], jw[i][:3, :3], atol=1e-5)
    # The avatar's upper/lower arm ratio survives (sources: 0.24 and 0.22).
    up = np.linalg.norm(w[m.bone_index("arm_R2")][:3, 3] - w[m.bone_index("arm_R1")][:3, 3])
    lo = np.linalg.norm(w[m.bone_index("SOCK_hand_R")][:3, 3] - w[m.bone_index("arm_R2")][:3, 3])
    assert abs(up / lo - 0.24 / 0.22) < 0.02
    # Arms point the way Jango's do.
    d_avatar = w[m.bone_index("arm_R2")][:3, 3] - w[m.bone_index("arm_R1")][:3, 3]
    d_jango = jw[jango.bone_index("arm_R2")][:3, 3] - jw[jango.bone_index("arm_R1")][:3, 3]
    assert np.dot(d_avatar / np.linalg.norm(d_avatar), d_jango / np.linalg.norm(d_jango)) > 0.999
    # Right is right: the avatar's right hand ends up on Jango's right side.
    assert np.dot(w[m.bone_index("SOCK_hand_R")][:3, 3] - w[m.bone_index("SOCK_hand_L")][:3, 3],
                  jw[jango.bone_index("SOCK_hand_R")][:3, 3] - jw[jango.bone_index("SOCK_hand_L")][:3, 3]) > 0
    # Height after the skinned re-pose stays close to Jango's (the pose changes it slightly).
    assert abs(m.height() - jango.height()) / jango.height() < 0.12
    # Every vertex is skinned once; the whole model reads back.
    for mesh in m.meshes:
        assert sum(r.count for g in mesh.groups for r in g.runs) == len(mesh.pos)
    back = sm.read(sm.write(m))
    assert len(back.bones) == 50 and back.meshes[0].material.tex == "jangomap_rgba.tga"
    assert conv.stats["transparent_triangles_dropped"] > 0
    assert 0.5 < conv.translation_scale["root_joint"] < 2


def test_physics_bake_moves_hair(tmp_path):
    from vroidbh.game.convert import convert
    from vroidbh.game.bake import Baker
    from vroidbh.scale import rescale_vrm
    vrm = Vrm.load(make_humanoid(tmp_path / "a.vrm"))
    jango = sm.read(sg.model_bytes())
    rescale_vrm(vrm, jango.height())
    conv = convert(vrm, jango, Options())
    clip = sa.read(sg.clip_new(sg.sample_tracks(1.0, wobble=0.6), 1.0))
    rot = Baker(conv.model, conv.rig, 47).bake(clip, conv.translation_scale)
    assert set(rot) == {b.name for b in conv.model.bones[47:]}
    q = np.array(list(rot.values()))
    assert q.shape == (3, 31, 4) and np.allclose(np.linalg.norm(q, axis=2), 1)
    assert np.ptp(q, axis=1).max() > 0.01  # the hair actually swings


def test_install_and_restore_round_trip(tmp_path):
    game = sg.build_game(tmp_path / "game")
    before = {p.name: p.read_bytes() for p in game.glob("*.buny")}
    stats, skipped = inst.install(game, make_humanoid(tmp_path / "a.vrm"), Options())
    assert not skipped and stats["animations"] == 4
    assert inst.installed(game)
    a = Archive(game / "data_1.buny")
    m = sm.read(a.read(a.find(sg.J + "jango_bf.bin"))[1])
    assert len(m.bones) == 50 and m.meshes[0].material.tex == "jangomap_rgba.tga"
    tex = a.read(a.find(sg.J + "textures/jangomap_rgba.dds"))[1]
    assert read_dds_header(tex)[3] == 99 and len(tex) == len(sg.bc7())
    a.close()
    b = Archive(game / "data.buny")
    c = sa.read(b.read(b.find(sg.J + "animations/jango_leanleft.abin"))[1])
    assert any(t.bone == "Hair1" for t in c.tracks) and not c.new
    assert b.read(b.find("data/actors/characters/thug/thug.bin"))[1] == sg.model_bytes()
    b.close()
    with pytest.raises(inst.InstallError):
        inst.install(game, tmp_path / "a.vrm", Options())
    msg = inst.restore(game)
    assert msg.startswith("Original game files restored")
    assert {p.name: p.read_bytes() for p in game.glob("*.buny")} == before
    assert not inst.installed(game)


def test_install_refuses_when_model_check_fails(tmp_path, monkeypatch):
    game = sg.build_game(tmp_path / "game")
    before = {p.name: p.read_bytes() for p in game.glob("*.buny")}
    monkeypatch.setattr(sm, "check_round_trip", lambda data: "differs")
    with pytest.raises(inst.InstallError, match="Nothing was changed"):
        inst.install(game, make_humanoid(tmp_path / "a.vrm"), Options())
    assert {p.name: p.read_bytes() for p in game.glob("*.buny")} == before
    assert not inst.installed(game)


def test_install_skips_a_secondary_model_that_fails_the_check(tmp_path, monkeypatch):
    game = sg.build_game(tmp_path / "game")
    real = sm.check_round_trip
    monkeypatch.setattr(sm, "check_round_trip",
                        lambda data: "differs" if len(sm.read(data).meshes) == 6 else real(data))
    stats, _ = inst.install(game, make_humanoid(tmp_path / "a.vrm"), Options())
    assert len(stats["models_left_unchanged"]) == 2
    a = Archive(game / "data_1.buny")
    assert len(sm.read(a.read(a.find(sg.J + "jangowithhead_bf.bin"))[1]).meshes) == 6
    assert len(sm.read(a.read(a.find(sg.J + "jango_bf.bin"))[1]).bones) == 50
    a.close()
    inst.restore(game)


def test_collider_pushes_hair_out():
    from vroidbh.game.bake import Baker
    from vroidbh.game.convert import SpringRig
    m = sm.read(sg.model_bytes())
    head = m.bone_index("SOCK_head")
    loc = np.eye(4); loc[:3, 3] = [0, 0, 0.1]
    m.bones.append(sm.Bone("tuft", head, loc, np.eye(4)))
    # Rest tail points straight through a big sphere sitting on the head bone.
    tail = np.array([0.06, 0, -0.19]); tail *= 0.2 / np.linalg.norm(tail)
    joint = {"bone": 47, "tail": tail, "length": 0.2, "stiffness": 1.0,
             "gravity": np.zeros(3), "drag": 0.4, "hit_radius": 0.0, "colliders": [0]}
    col = {"bone": head, "offset": np.array([0, 0, 0.0]), "tail": None, "radius": 0.15}
    clip = sa.read(sg.clip_new(sg.sample_tracks(0.5, wobble=0.0), 0.5))
    from vroidbh.game.bake import quat_to_mat
    w = m.world()

    def tip_distance(colliders):
        j = dict(joint, colliders=colliders)
        rot = Baker(m, SpringRig([j], [col], [[0]]), 47).bake(clip, {})["tuft"]
        d = quat_to_mat(rot[-1]) @ (tail / 0.2)
        return np.linalg.norm(w[head][:3, :3] @ (np.array([0, 0, 0.1]) + d * 0.2))

    free, blocked = tip_distance([]), tip_distance([0])
    assert free < 0.12 and blocked > free + 0.02  # the sphere pushes the tip outward



def test_skin_record_matches_the_game_layout():
    # Measured in the player's jango_bf.bin: the skin record is 16 bytes,
    # {u32 lead, u32 group count, u64 groups}, and the 24-byte groups follow it.
    data = sg.model_bytes()
    m = sm.read(data)
    streams = struct.unpack_from("<Q", data, 8 + struct.unpack_from("<IiHHQQ", data, 8 + struct.unpack_from(
        "<QQI", data, 8 + struct.unpack_from("<Q", data, 0x28)[0])[1])[5])[0]
    lead, count, groups = struct.unpack_from("<IIQ", data, 8 + streams)
    assert count == len(m.meshes[0].groups) and groups == streams + 16
    nb, bl, nr, runs = struct.unpack_from("<IQIQ", data, 8 + groups)
    assert bl == -(-(groups + 24 * count) // 16) * 16 and runs == bl + 16


@pytest.mark.parametrize("rule", ["zero", "vertices", "runs", "constant"])
def test_skin_lead_follows_the_games_files(tmp_path, rule):
    m = sm.read(sg.model_bytes())
    for mesh in m.meshes:
        mesh.skin_lead = 7 if rule == "constant" else sm.SKIN_LEAD_RULES[rule](mesh)
    back = sm.read(sm.write(m))
    assert [x.skin_lead for x in back.meshes] == [x.skin_lead for x in m.meshes]
    name, f = sm.skin_lead_rule([back])
    assert name == ("constant 7" if rule == "constant" else rule)
    assert all(f(x) == x.skin_lead for x in back.meshes)


def test_install_uses_the_games_skin_lead(tmp_path, monkeypatch):
    real_model = sg.model

    def model_with_leads(*a, **kw):
        m = real_model(*a, **kw)
        for mesh in m.meshes:
            mesh.skin_lead = len(mesh.pos)
        return m
    monkeypatch.setattr(sg, "model", model_with_leads)
    game = sg.build_game(tmp_path / "game")
    stats, _ = inst.install(game, make_humanoid(tmp_path / "a.vrm"), Options())
    assert stats["skin_lead"] == "vertices"
    a = Archive(game / "data_1.buny")
    new = sm.read(a.read(a.find(sg.J + "jango_bf.bin"))[1])
    a.close()
    assert all(x.skin_lead == len(x.pos) for x in new.meshes)


def test_mesh_data_offsets_match_the_players_jango_bf():
    # Stream pointers read from the player's jango_bf.bin (report v5):
    # mesh 0 has 16326 indices and 4005 vertices; its skin record sits at
    # 0x2b140 right after the normals. Mesh 2 (54 indices, 20 vertices, one
    # run) ends the file at 0x46c20.
    m = sm.read(sg.model_bytes())
    def sized(mesh, nidx, nv, groups):
        mesh.indices = (np.arange(nidx) % nv).astype(np.uint16)
        mesh.pos = np.zeros((nv, 3), np.float32)
        mesh.uv = np.zeros((nv, 2), np.float32)
        mesh.nrm = np.zeros((nv, 3), np.float32)
        mesh.groups = groups
    sized(m.meshes[0], 16326, 4005, [sm.Group((1,), [sm.Run(0, 4005, (1, 0, 0, 0))])])
    sized(m.meshes[2], 54, 20, [sm.Group((6,), [sm.Run(0, 20, (1, 0, 0, 0))])])
    data = sm.write(m)
    st = 8 + 0x3900
    assert struct.unpack_from("<5Q", data, st) == (0x2b140, 0x3d00, 0xbc90, 0x1f580, 0x17850)
    skin2, ib2, vb2, nb2, uv2 = struct.unpack_from("<5Q", data, st + 2 * 56)
    assert (vb2 - ib2, uv2 - vb2, nb2 - uv2, skin2 - nb2) == (0x70, 0xf0, 0xa0, 0xf0)
    assert len(data) - 8 - skin2 == 0x46c20 - 0x46bc0


def test_meshes_stay_inside_jangos_sizes(tmp_path, monkeypatch):
    from vroidbh.game import convert as cv
    monkeypatch.setattr(cv, "MAX_TRIS", 40)
    monkeypatch.setattr(cv, "MAX_VERTS", 60)
    vrm = Vrm.load(make_humanoid(tmp_path / "a.vrm"))
    jango = sm.read(sg.model_bytes())
    conv = cv.convert(vrm, jango, Options())
    assert len(conv.model.meshes) > 3
    for mesh in conv.model.meshes:
        assert len(mesh.indices) // 3 <= 40 and len(mesh.pos) <= 60
        # Jango's body material, copied byte for byte.
        assert mesh.material.raw == jango.meshes[0].material.raw
        assert sm.write(conv.model).count(jango.meshes[0].material.raw) == len(conv.model.meshes)
    assert sm.read(sm.write(conv.model))


def test_avatar_stays_inside_the_games_limits(tmp_path):
    game = sg.build_game(tmp_path / "game")
    stats, _ = inst.install(game, make_humanoid(tmp_path / "a.vrm"), Options())
    env = stats["game_limits"]
    assert env["bones"] == 67 and env["tracks"] == 120
    assert stats["bones"] <= env["bones"]
    a = Archive(game / "data_1.buny")
    m = sm.read(a.read(a.find(sg.J + "jango_bf.bin"))[1])
    a.close()
    assert env["group_bones"] == 2 and env["groups_mesh"] == 2 and env["runs_mesh"] == 3
    for mesh in m.meshes:
        assert len(mesh.pos) <= env["verts_mesh"] and len(mesh.indices) // 3 <= env["tris_mesh"]
        assert max(len(g.bones) for g in mesh.groups) <= env["group_bones"]
        assert len(mesh.groups) <= env["groups_mesh"]
        assert sum(len(g.runs) for g in mesh.groups) <= env["runs_mesh"]
        assert mesh.material.raw == sm.read(sg.model_bytes()).meshes[0].material.raw
    inst.restore(game)


def test_no_room_for_bones_means_no_physics_bones(tmp_path, monkeypatch):
    monkeypatch.setattr(sg, "big_model", lambda extra=20: sg.model_bytes())
    game = sg.build_game(tmp_path / "game")
    stats, _ = inst.install(game, make_humanoid(tmp_path / "a.vrm"), Options())
    assert stats["bones"] == 47 and stats["spring_bones"] == 0
    inst.restore(game)


@pytest.mark.parametrize("stage", ["jango", "texture", "model", "anims", "full"])
def test_install_stages(tmp_path, stage):
    game = sg.build_game(tmp_path / "game")
    before = {p.name: p.read_bytes() for p in game.glob("*.buny")}
    stats, _ = inst.install(game, make_humanoid(tmp_path / "a.vrm"), Options(), stage=stage)
    a = Archive(game / "data_1.buny")
    m_bytes = a.read(a.find(sg.J + "jango_bf.bin"))[1]
    tex = a.read(a.find(sg.J + "textures/jangomap_rgba.dds"))[1]
    a.close()
    b = Archive(game / "data.buny")
    clip = sa.read(b.read(b.find(sg.J + "animations/jango_leanleft.abin"))[1])
    clip_raw = b.read(b.find(sg.J + "animations/jango_leanleft.abin"))[1]
    b.close()
    if stage in ("jango", "texture"):
        assert sm.check_round_trip(m_bytes) is None and len(sm.read(m_bytes).bones) == 47
        assert (tex == sg.bc7()) == (stage == "jango") and len(tex) == len(sg.bc7())
        assert clip_raw == sg.game_files(False)[6][1]
    else:
        m = sm.read(m_bytes)
        assert m.meshes[0].material.tex == "jangomap_rgba.tga"
        assert stats["stage"] == stage
        if stage == "model":
            assert len(m.bones) == 47 and stats["animations"] == 0
            assert clip_raw == sg.game_files(False)[6][1]
        elif stage == "anims":
            assert len(m.bones) == 47 and stats["animations"] == 4
            assert not any(t.bone == "Hair1" for t in clip.tracks)
        else:
            assert len(m.bones) == 50 and any(t.bone == "Hair1" for t in clip.tracks)
    inst.restore(game)
    assert {p.name: p.read_bytes() for p in game.glob("*.buny")} == before


def test_skin_conventions():
    m = sm.read(sg.model_bytes())
    assert inst.skin_conventions([m]) is False      # (2, 3) ascending: index order
    m.meshes[0].groups = [sm.Group((5, 2), [sm.Run(0, 10, (0.7, 0.3, 0, 0))])]
    for mesh in m.meshes[1:]:
        mesh.groups = [g for g in mesh.groups if len(g.bones) < 2]
    assert inst.skin_conventions([m]) is True       # heaviest first, not by index
