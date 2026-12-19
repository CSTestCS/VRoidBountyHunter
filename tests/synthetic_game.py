"""A made-up stand-in for the game's player files, in the measured layouts.

Bone names and parents follow the game's player skeleton (they are what the
mod has to match); every position, rotation, mesh and key is invented.
"""
import struct

import numpy as np

from vroidbh.game import sbh_model as sm
from vroidbh.game.buny_format import MAGIC, REC, encode_blocks
from vroidbh.game.hashes import fnv1a_64
from vroidbh.mathutil import trs_matrix

# name, parent name, rough world position (x right, y forward, z up), metres
SKELETON = [
    ("godnode", None, (0, 0, 0)), ("root_joint", "godnode", (0, 0, 1.0)),
    ("spine_01", "root_joint", (0, 0, 1.12)), ("spine_02", "spine_01", (0, 0, 1.25)),
    ("spine_03", "spine_02", (0, 0, 1.38)), ("neck", "spine_03", (0, 0, 1.52)),
    ("SOCK_head", "neck", (0, 0, 1.6)),
]
for s, x in (("R", 1), ("L", -1)):
    SKELETON += [
        (f"shoulder_{s}", "spine_03", (0.05 * x, 0, 1.45)), (f"arm_{s}1", f"shoulder_{s}", (0.18 * x, 0, 1.45)),
        (f"arm_{s}2", f"arm_{s}1", (0.30 * x, 0, 1.24)), (f"SOCK_hand_{s}", f"arm_{s}2", (0.40 * x, 0, 1.04)),
        (f"ring_{s}1", f"SOCK_hand_{s}", (0.43 * x, 0, 0.96)), (f"ring_{s}2", f"ring_{s}1", (0.45 * x, 0, 0.92)),
        (f"index_{s}1", f"SOCK_hand_{s}", (0.43 * x, 0.02, 0.96)), (f"index_{s}2", f"index_{s}1", (0.45 * x, 0.02, 0.92)),
        (f"thumb_{s}1", f"SOCK_hand_{s}", (0.41 * x, 0.04, 1.0)), (f"thumb_{s}2", f"thumb_{s}1", (0.42 * x, 0.06, 0.97)),
        (f"AT_Hand{s}", f"SOCK_hand_{s}", (0.43 * x, 0.03, 1.0)),
        (f"SOCK_wrist_pad_{s}", f"arm_{s}2", (0.36 * x, 0, 1.1)),
        (("EM_Snare_R" if s == "R" else "EM_Flame_L"), f"SOCK_wrist_pad_{s}", (0.37 * x, 0.03, 1.1)),
        (f"shoulder_pad_{s}", f"shoulder_{s}", (0.2 * x, 0, 1.5)),
    ]
SKELETON += [("AT_Pack", "spine_03", (0, -0.15, 1.35)), ("pelvis", "root_joint", (0, 0, 0.98))]
for s, x in (("R", 1), ("L", -1)):
    SKELETON += [
        (f"leg_{s}1", "pelvis", (0.1 * x, 0, 0.92)), (f"leg_{s}2", f"leg_{s}1", (0.11 * x, 0.02, 0.5)),
        (f"ankle_{s}", f"leg_{s}2", (0.12 * x, 0, 0.09)), (f"heel_{s}", f"ankle_{s}", (0.12 * x, -0.04, 0.0)),
        (f"ball_{s}", f"heel_{s}", (0.12 * x, 0.15, 0.02)),
    ]


def _rot(seed):
    rng = np.random.default_rng(seed)
    q = rng.normal(size=4)
    return q / np.linalg.norm(q)


def model(n_meshes=3, seed=1):
    idx = {n: i for i, (n, _, _) in enumerate(SKELETON)}
    world = []
    for i, (n, p, pos) in enumerate(SKELETON):
        q = _rot(seed * 100 + i) if i else np.array([0, 0, 0, 1.0])
        world.append(trs_matrix(pos, q, [1, 1, 1]))
    bones = []
    for i, (n, p, pos) in enumerate(SKELETON):
        pi = idx[p] if p else -1
        local = world[i] if pi < 0 else np.linalg.inv(world[pi]) @ world[i]
        raw = (n.encode() + b"\0" + bytes([0xEA, 0xF7, 0x7F, 0, 0])).ljust(32, b"\x5a")[:32]
        bones.append(sm.Bone(n, pi, local.astype(np.float32).astype(float),
                             np.linalg.inv(world[i]).astype(np.float32).astype(float), raw,
                             (0, 0x0F800000), 0, (np.eye(4), np.eye(4))))
    meshes = []
    rng = np.random.default_rng(seed)
    for k in range(n_meshes):
        nv = 30 + 7 * k
        pos = rng.uniform([-0.3, -0.15, 0], [0.3, 0.15, 1.8], (nv, 3)).astype(np.float32)
        # Outward-ish normals and counter-clockwise (right-hand) winding, like a convex blob.
        nrm = pos - np.array([0, 0, 0.9], np.float32)
        nrm /= np.linalg.norm(nrm, axis=1, keepdims=True)
        tris = []
        for t in range(nv - 2):
            a, b, c = 0, t + 1, t + 2
            face = np.cross(pos[b] - pos[a], pos[c] - pos[a])
            tris += [a, b, c] if face @ (nrm[a] + nrm[b] + nrm[c]) >= 0 else [a, c, b]
        uv = rng.uniform(0, 1, (nv, 2)).astype(np.float32)
        groups = [sm.Group((1,), [sm.Run(0, 10, (1.0, 0, 0, 0))]),
                  sm.Group((2, 3), [sm.Run(10, 5, (0.5, 0.5, 0, 0)), sm.Run(15, nv - 15, (0.25, 0.75, 0, 0))])]
        kind, tex = (2, "ref_glass.tga") if k == 2 else (3, "jangomap_rgba.tga")
        mat = sm.Material(kind, tex, "ref_glass.tga" if k == 2 else "jangochrome.tga")
        meshes.append(sm.Mesh(np.array(tris, np.uint16), pos, uv, nrm.astype(np.float32), groups, mat))
    return sm.Model(0x80000000, np.eye(4), bones, meshes, 0, b"\0" * 112, [b"\0" * 32] * n_meshes)


def model_bytes(**kw):
    return sm.write(model(**kw))


def big_model(extra=20):
    """An invented character with more bones than Jango (sets the game's limits)."""
    m = model(n_meshes=2, seed=3)
    for k in range(extra):
        m.bones.append(sm.Bone(f"tail{k:02d}", len(m.bones) - 1 if k else 1, np.eye(4), np.eye(4), None,
                               (0, 0x0F800000), 0, (np.eye(4), np.eye(4))))
    return sm.write(m)


def big_clip(n=120):
    tracks = [(0x20, f"tail{k:02d}", np.array([0.0, 0.5]), np.tile([0, 0, 0, 16384], (2, 1)), 0)
              for k in range(n)]
    return clip_new(tracks, 0.5, events=False)


# ---- clips ---------------------------------------------------------------

def clip_new(tracks, duration, events=True):
    """tracks: list of (flags, bone, times seconds, values, shift)."""
    n = len(tracks)
    head = bytearray(48)
    struct.pack_into("<IIfIQQ", head, 0, 0xABADDEED, 0, duration, n, 48, 0)
    struct.pack_into("<i", head, 36, -1)
    body = bytearray(head) + bytearray(64 * n)
    recs = []
    for flags, bone, times, values, shift in tracks:
        body += b"\0" * (-len(body) % 16)
        vp = len(body)
        if flags & 0x20:
            body += np.round(np.asarray(values) * 16384).astype("<i2").tobytes()
        elif flags & 0x40:
            body += np.round(np.asarray(values) * (1 << shift)).astype("<i2").tobytes()
        else:
            body += np.asarray(values, "<f4").tobytes()
        body += b"\0" * (-len(body) % 16)
        tp = len(body)
        if flags & 0x60:
            body += np.round(np.asarray(times) * 128).astype("<u2").tobytes()
        else:
            body += np.asarray(times, "<f4").tobytes()
        body += b"\xab" * 24  # unreferenced bytes, as seen between key arrays
        name = bone.encode().ljust(32, b"\0")
        recs.append(struct.pack("<I", flags) + name + struct.pack("<fHHQQHH", duration, len(times), 1, tp, vp, 1,
                                                                   shift if flags & 0x40 else (0 if flags & 0x20 else 0xCDCD)))
    for k, r in enumerate(recs):
        body[48 + 64 * k:48 + 64 * (k + 1)] = r
    if events:
        body += b"\0" * (-len(body) % 16)
        ev = len(body)
        body += struct.pack("<QI", ev + 32, 1) + b"\0" * 20
        body += b"FOOTSTEP_LEFT".ljust(32, b"\0") + struct.pack("<HhIf", 1, -1, 4, 0.1)
        struct.pack_into("<Q", body, 24, ev)
    return bytes(body)


def clip_old(tracks, duration):
    n = len(tracks)
    body = bytearray(b"ABin file Version 18Mar00.001\0".ljust(64, b"\xcd"))
    body += struct.pack("<IfIII", 0, duration, n, 0x60, 0).ljust(32, b"\xcd")
    body += bytearray(56 * n)
    recs = []
    for flags, bone, times, values, _ in tracks:
        body += b"\xcd" * (-len(body) % 16)
        tp = len(body)
        body += np.asarray(times, "<f4").tobytes()
        body += b"\xcd" * (-len(body) % 16)
        vp = len(body)
        body += np.asarray(values, "<f4").tobytes()
        name = bone.encode() + b"\0"
        name = name.ljust(32, b"\xcd")
        recs.append(struct.pack("<I", flags) + name + struct.pack("<fHHIIH", duration, len(times), 1, tp, vp, 1)
                    + b"\xcd\xcd")
    for k, r in enumerate(recs):
        body[0x60 + 56 * k:0x60 + 56 * (k + 1)] = r
    return bytes(body)


def bind_rotations():
    m = model()
    from vroidbh.mathutil import mat_to_quat
    return {b.name: mat_to_quat(b.local) for b in m.bones}, {b.name: b.local[:3, 3] for b in m.bones}


def sample_tracks(duration=1.0, old=False, wobble=0.2):
    rots, trans = bind_rotations()
    times = np.linspace(0, duration, 7)
    out = []
    for bone in ("root_joint", "spine_01", "neck", "SOCK_head", "arm_R1", "leg_L1", "AT_HandR", "JangoGun"):
        q0 = rots.get(bone, np.array([0, 0, 0, 1.0]))
        qs = []
        for k, t in enumerate(times):
            q = q0 + wobble * np.array([np.sin(3 * t + k), 0.3 * np.cos(2 * t), 0, 0])
            qs.append(q / np.linalg.norm(q))
        out.append(((0x01 if old else 0x20), bone, times, np.array(qs), 0))
    rt = trans["root_joint"]
    tv = np.array([rt + [0.02 * np.sin(4 * t), 0.01 * t, 0.03 * np.cos(4 * t)] for t in times])
    out.insert(0, ((0x02 if old else 0x40), "root_joint", times, tv, 13))
    if not old:
        out.append((0x02, "godnode", times[:2], np.zeros((2, 3)), 0))
    return out


# ---- game folder ---------------------------------------------------------

J = "data/actors/characters/jango/"


def dds(w=8, h=8):
    from vroidbh.game.dds import write_dds
    return write_dds(np.full((h, w, 4), 128, np.uint8))


def bc7(side=256):
    from vroidbh.game.dds import write_bc7_dds
    return write_bc7_dds(np.full((side, side, 4), 90, np.uint8))


def game_files(update):
    m = model_bytes()
    fs = [("compiledshaders/x.frag", b"// shader\n" * 30, 5)]
    if update:
        fs += [(J + "jango_bf.bin", m, 5), (J + "jangowithhead_bf.bin", sm.write(model(n_meshes=6, seed=1)), 5),
               (J + "textures/jangofett_head_bf.dds", dds(), 0), (J + "textures/jangomap_rgba.dds", bc7(), 0),
               (J + "animations/jango_run.abin", clip_new(sample_tracks(0.7), 0.7), 5)]
    else:
        fs += [(J + "jango.bin", m, 5), (J + "jangowithhead.bin", sm.write(model(n_meshes=6, seed=1)), 5),
               (J + "jangopack.bin", b"\0" * 64, 5),
               (J + "animations/jango_run.abin", clip_new(sample_tracks(0.7), 0.7), 5),
               (J + "animations/jango_standidle01.abin", clip_new(sample_tracks(2.0), 2.0, events=False), 5),
               (J + "animations/jango_leanleft.abin", clip_old(sample_tracks(1.6, old=True), 1.6), 5),
               ("data/actors/characters/thug/thug.bin", m, 5),
               ("data/actors/characters/boss/boss.bin", big_model(), 5),
               ("data/actors/characters/boss/animations/boss_idle.abin", big_clip(), 5)]
    return fs


def build_archive(path, fs):
    n = len(fs)
    names, noffs = b"", []
    for name, _, _ in fs:
        noffs.append((len(names), len(name)))
        names += name.encode() + b"\0"
    table_off, table_size = 80, 40 * n
    names_off = table_off + table_size
    data, recs = b"", []
    pos = names_off + len(names)
    for (name, blob, comp), (no, nl) in zip(fs, noffs):
        stored = encode_blocks(blob, comp, block_size=4096) if comp in (3, 5) else blob
        recs.append(REC.pack(comp, len(blob), no, nl, pos, len(stored)))
        data += stored
        pos += len(stored)
    lookup = b"\0" * 8 + struct.pack("<QQ", 7, n * 2 + 1)
    lookup += b"".join(struct.pack("<Q", fnv1a_64(name.lower().encode())) for name, _, _ in fs)
    hdr = MAGIC + struct.pack("<8Q", 0, 0, table_off, table_size, names_off, len(names), pos, len(lookup))
    with open(path, "wb") as f:
        f.write(hdr + b"".join(recs) + names + data + lookup)
    return path


def build_game(folder):
    from pathlib import Path
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    build_archive(folder / "data.buny", game_files(False))
    build_archive(folder / "data_1.buny", game_files(True))
    (folder / "TangoPC.exe").write_bytes(b"MZ")
    return folder
