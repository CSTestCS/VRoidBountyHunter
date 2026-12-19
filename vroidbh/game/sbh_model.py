"""Reader and writer for the game's character models (``*.bin`` / ``*_bf.bin``).

Layout, measured on the player's own files (all pointers are u64 offsets
counted from byte 8 of the file; every block starts 16-byte aligned):

  0x00 u32 0xAAAAAAAA, u32 size of the description section (from byte 8)
  0x08 u32 0xAAAAAAAA, u32 flags (0x80000000 = skinned), u32 mesh count,
       u64 bones, u64 bone names, u16 bone count, u16 extra,
       u64 material slots, u64 runtime block
  0x38 4x4 root matrix
  bones       count x {4x4 local, 4x4 scratch, 4x4 inverse bind, 4x4 scratch}
              (2 matrices per bone in unskinned props)
  bone names  count x {char name[32], u32, u32, i16 parent, u16}
  runtime     112 bytes, zero in the files
  slots       meshes x {u64 material, u64 submesh, u32 0xFFFF}
  submeshes   meshes x {u32, i32 -1, u16 index count, u16 vertex count,
                        u64 runtime, u64 streams, u32 0}
  runtime     meshes x 32 bytes, zero in the files
  streams     meshes x {u64 skin, indices, positions, normals, uvs, 0, 0}
  materials   meshes x {u32 type, i32 -1 x3, u64 0, char tex[128], char tex2[128]}
  then per mesh: u16 triangle list, float3 positions, float2 uvs,
  float3 normals, skin.
  skin        {u32 lead, u32 group count, u64 groups} (16 bytes; see
              skin_lead_rule for the first word)
              groups x {u32 bone count, u64 bones, u32 run count, u64 runs}
              per group: bones (u64 pointers to bone records), runs
              {u32 first vertex, u32 vertex count, u64 weights}, weights float4

Matrices are stored column by column; positions are in metres, Z up.
"""
import struct
from dataclasses import dataclass, field

import numpy as np

MAGIC = 0xAAAAAAAA
BASE = 8
SKINNED = 0x80000000
NAME_REC = 44
SLOT_REC = 20
SUB_REC = 32
RT_REC = 32
STREAM_REC = 56
MAT_REC = 280
TEX_LEN = 128


class ModelFormatError(ValueError):
    pass


def _mat(b, off):
    return np.frombuffer(b, "<f4", 16, off).reshape(4, 4).T.astype(np.float64)


def _mat_bytes(m):
    return np.asarray(m, "<f4").T.reshape(16).tobytes()


def _align(n, a=16):
    return n + (-n % a)


@dataclass
class Bone:
    name: str
    parent: int
    local: np.ndarray
    inv_bind: np.ndarray = None
    name_raw: bytes = None       # original 32-byte field, kept for an exact rewrite
    words: tuple = (0, 0x0F800000)
    tail: int = 0
    scratch: tuple = None        # (m1, m3) when skinned, else ()


@dataclass
class Run:
    first: int
    count: int
    weights: tuple


@dataclass
class Group:
    bones: tuple
    runs: list


@dataclass
class Material:
    kind: int
    tex: str
    tex2: str
    ints: tuple = (-1, -1, -1)
    raw: bytes = None


@dataclass
class Mesh:
    indices: np.ndarray       # (n,) uint16, triangle list
    pos: np.ndarray           # (v, 3) float32
    uv: np.ndarray            # (v, 2) float32
    nrm: np.ndarray           # (v, 3) float32
    groups: list              # Group
    material: Material
    sub_word: int = 0x4140
    sub_int: int = -1
    slot_tail: int = 0xFFFF
    stream_tail: tuple = (0, 0)
    has_skin: bool = True
    skin_lead: int = None     # first word of the skin record; None = fill by rule


@dataclass
class Model:
    flags: int
    root: np.ndarray
    bones: list
    meshes: list
    count_extra: int = 0
    runtime: bytes = b"\0" * 112
    sub_rt: list = field(default_factory=list)

    @property
    def skinned(self):
        return bool(self.flags & SKINNED)

    def bone_index(self, name):
        for i, b in enumerate(self.bones):
            if b.name == name:
                return i
        return None

    def world(self):
        out = [None] * len(self.bones)
        for i, b in enumerate(self.bones):
            if b.parent >= i:
                raise ModelFormatError(f"bone {b.name} listed before its parent")
            out[i] = b.local if b.parent < 0 else out[b.parent] @ b.local
        return out

    def height(self):
        """Lowest to highest vertex along Z, over every mesh (bind pose)."""
        zs = [m.pos[:, 2] for m in self.meshes if len(m.pos)]
        if not zs:
            raise ModelFormatError("model has no vertices")
        z = np.concatenate(zs)
        return float(z.max() - z.min())


# ---- reading ------------------------------------------------------------

class _Reader:
    def __init__(self, data):
        self.d = bytes(data)

    def at(self, ptr, size, what):
        o = ptr + BASE
        if ptr < 0 or o + size > len(self.d):
            raise ModelFormatError(f"{what} at {ptr:#x}+{size} is outside the file ({len(self.d)} bytes)")
        return o

    def u(self, fmt, off):
        return struct.unpack_from("<" + fmt, self.d, off)


def read(data):
    r = _Reader(data)
    d = r.d
    if len(d) < 0x78:
        raise ModelFormatError("too short for a model header")
    m0, sec, m1, flags, nmesh = struct.unpack_from("<IIIII", d, 0)
    if m0 != MAGIC or m1 != MAGIC:
        raise ModelFormatError(f"bad magic {m0:#x}/{m1:#x}")
    bones_p, names_p = struct.unpack_from("<QQ", d, 0x14)
    nbones, extra = struct.unpack_from("<HH", d, 0x24)
    slots_p, rt_p = struct.unpack_from("<QQ", d, 0x28)
    root = _mat(d, 0x38)
    skinned = bool(flags & SKINNED)
    brec = 256 if skinned else 128
    if not 0 < nbones < 4096 or not 0 < nmesh < 1024:
        raise ModelFormatError(f"implausible counts: {nbones} bones, {nmesh} meshes")

    bones = []
    bo = r.at(bones_p, brec * nbones, "bones")
    no = r.at(names_p, NAME_REC * nbones, "bone names")
    for i in range(nbones):
        rec = bo + brec * i
        local = _mat(d, rec)
        if skinned:
            scratch = (_mat(d, rec + 64), _mat(d, rec + 192))
            inv = _mat(d, rec + 128)
        else:
            scratch, inv = (_mat(d, rec + 64),), None
        nrec = no + NAME_REC * i
        raw = d[nrec:nrec + 32]
        name = raw.split(b"\0")[0].decode("latin-1")
        w0, w1, parent, tail = struct.unpack_from("<IIhH", d, nrec + 32)
        if parent >= i or parent < -1:
            raise ModelFormatError(f"bone {i} ({name}) has parent {parent}")
        bones.append(Bone(name, parent, local, inv, raw, (w0, w1), tail, scratch))

    runtime = d[r.at(rt_p, 0, "runtime"):r.at(slots_p, 0, "slots")]
    meshes, sub_rt = [], []
    so = r.at(slots_p, SLOT_REC * nmesh, "material slots")
    for k in range(nmesh):
        mat_p, sub_p, slot_tail = struct.unpack_from("<QQI", d, so + SLOT_REC * k)
        mo = r.at(mat_p, MAT_REC, "material")
        kind, i1, i2, i3 = struct.unpack_from("<Iiii", d, mo)
        tex = d[mo + 24:mo + 24 + TEX_LEN].split(b"\0")[0].decode("latin-1")
        tex2 = d[mo + 24 + TEX_LEN:mo + MAT_REC].split(b"\0")[0].decode("latin-1")
        mat = Material(kind, tex, tex2, (i1, i2, i3), d[mo:mo + MAT_REC])
        sub = r.at(sub_p, SUB_REC, "submesh")
        word, sint, nidx, nvtx, rtm_p, st_p = struct.unpack_from("<IiHHQQ", d, sub)
        sub_rt.append(d[r.at(rtm_p, RT_REC, "submesh runtime"):][:RT_REC])
        st = r.at(st_p, STREAM_REC, "streams")
        skin_p, ib_p, vb_p, nb_p, uv_p, z1, z2 = struct.unpack_from("<7Q", d, st)
        idx = np.frombuffer(d, "<u2", nidx, r.at(ib_p, 2 * nidx, "indices")).copy()
        pos = np.frombuffer(d, "<f4", 3 * nvtx, r.at(vb_p, 12 * nvtx, "positions")).reshape(-1, 3).copy()
        nrm = np.frombuffer(d, "<f4", 3 * nvtx, r.at(nb_p, 12 * nvtx, "normals")).reshape(-1, 3).copy()
        uv = np.frombuffer(d, "<f4", 2 * nvtx, r.at(uv_p, 8 * nvtx, "uvs")).reshape(-1, 2).copy()
        if len(idx) and int(idx.max()) >= nvtx:
            raise ModelFormatError(f"mesh {k}: index {int(idx.max())} >= vertex count {nvtx}")
        lead, groups = _read_skin(r, skin_p, nbones, bones_p, brec, nvtx, k) if skin_p else (None, [])
        meshes.append(Mesh(idx, pos, uv, nrm, groups, mat, word, sint, slot_tail, (z1, z2), bool(skin_p), lead))
    return Model(flags, root, bones, meshes, extra, runtime, sub_rt)


def _read_skin(r, skin_p, nbones, bones_p, brec, nvtx, k):
    d = r.d
    lead, ngroups, groups_p = struct.unpack_from("<IIQ", d, r.at(skin_p, 16, "skin"))
    go = r.at(groups_p, 24 * ngroups, "skin groups")
    groups, covered = [], 0
    for g in range(ngroups):
        nb, bl_p, nr, runs_p = struct.unpack_from("<IQIQ", d, go + 24 * g)
        if not 1 <= nb <= 4:
            raise ModelFormatError(f"mesh {k} skin group {g}: {nb} bones")
        bo = r.at(bl_p, 8 * nb, "skin bone list")
        ids = []
        for p in struct.unpack_from(f"<{nb}Q", d, bo):
            i, rem = divmod(p - bones_p, brec)
            if rem or not 0 <= i < nbones:
                raise ModelFormatError(f"mesh {k} skin group {g}: bone pointer {p:#x} isn't a bone record")
            ids.append(i)
        ro = r.at(runs_p, 16 * nr, "skin runs")
        runs = []
        for j in range(nr):
            first, cnt, w_p = struct.unpack_from("<IIQ", d, ro + 16 * j)
            if first + cnt > nvtx:
                raise ModelFormatError(f"mesh {k} skin run past the vertex count")
            w = struct.unpack_from("<4f", d, r.at(w_p, 16, "skin weights"))
            runs.append(Run(first, cnt, w))
            covered += cnt
        groups.append(Group(tuple(ids), runs))
    if covered != nvtx:
        raise ModelFormatError(f"mesh {k}: skin covers {covered} of {nvtx} vertices")
    return lead, groups


# ---- writing ------------------------------------------------------------

class _Writer:
    def __init__(self):
        self.b = bytearray()
        self.used = []  # (start, end) of bytes written on purpose; the rest is padding

    def rel(self):
        return len(self.b) - BASE

    def align(self, a=16):
        self.b += b"\0" * (-(len(self.b) - BASE) % a)

    def put(self, data):
        start = len(self.b)
        self.b += data
        self.used.append((start, len(self.b)))
        return start - BASE

    def patch(self, rel_off, fmt, *vals):
        struct.pack_into("<" + fmt, self.b, rel_off + BASE, *vals)


def _name_field(bone):
    enc = bone.name.encode("latin-1")
    if len(enc) > 31:
        raise ModelFormatError(f"bone name too long: {bone.name}")
    if bone.name_raw is not None and bone.name_raw.split(b"\0")[0] == enc:
        return bone.name_raw
    return enc + b"\0" * (32 - len(enc))


def _tex_field(s):
    enc = s.encode("latin-1")
    if len(enc) >= TEX_LEN:
        raise ModelFormatError(f"texture name too long: {s}")
    return enc + b"\0" * (TEX_LEN - len(enc))


def _material_bytes(m):
    if m.raw is not None:
        old = Material(*struct.unpack_from("<I", m.raw)[:1],
                       m.raw[24:24 + TEX_LEN].split(b"\0")[0].decode("latin-1"),
                       m.raw[24 + TEX_LEN:].split(b"\0")[0].decode("latin-1"))
        if (old.kind, old.tex, old.tex2) == (m.kind, m.tex, m.tex2):
            return m.raw
    return struct.pack("<Iiii", m.kind, *m.ints) + b"\0" * 8 + _tex_field(m.tex) + _tex_field(m.tex2)


def write(model, return_used=False):
    """Serialise a Model in the game's layout. Returns bytes (and the written ranges)."""
    w = _Writer()
    nb, nm = len(model.bones), len(model.meshes)
    if not 0 < nb < 65536 or not 0 < nm < 1024:
        raise ModelFormatError(f"{nb} bones / {nm} meshes out of range")
    skinned = model.skinned
    brec = 256 if skinned else 128
    w.put(struct.pack("<II", MAGIC, 0))                   # section size patched below
    w.put(struct.pack("<IIIQQHHQQ", MAGIC, model.flags, nm, 0, 0, nb, model.count_extra, 0, 0))
    w.put(_mat_bytes(model.root))
    w.align()
    bones_p = w.rel()
    for b in model.bones:
        if skinned:
            m1, m3 = b.scratch if b.scratch else (np.eye(4), np.eye(4))
            inv = b.inv_bind if b.inv_bind is not None else np.linalg.inv(np.eye(4))
            w.put(_mat_bytes(b.local) + _mat_bytes(m1) + _mat_bytes(inv) + _mat_bytes(m3))
        else:
            m1 = b.scratch[0] if b.scratch else np.eye(4)
            w.put(_mat_bytes(b.local) + _mat_bytes(m1))
    w.align()
    names_p = w.rel()
    for b in model.bones:
        w.put(_name_field(b) + struct.pack("<IIhH", b.words[0], b.words[1], b.parent, b.tail))
    w.align()
    rt_p = w.rel()
    w.put(model.runtime)
    w.align()
    slots_p = w.rel()
    w.put(b"\0" * (SLOT_REC * nm))
    w.align()
    subs_p = w.rel()
    w.put(b"\0" * (SUB_REC * nm))
    w.align()
    subrt_p = w.rel()
    for k in range(nm):
        rt = model.sub_rt[k] if k < len(model.sub_rt) else b"\0" * RT_REC
        w.put(rt)
    w.align()
    streams_p = w.rel()
    w.put(b"\0" * (STREAM_REC * nm))
    w.align()
    mats_p = w.rel()
    for m in model.meshes:
        w.put(_material_bytes(m.material))
    w.align()
    section = w.rel()

    for k, m in enumerate(model.meshes):
        nidx, nvtx = len(m.indices), len(m.pos)
        if nidx > 0xFFFF or nvtx > 0xFFFF:
            raise ModelFormatError(f"mesh {k}: {nidx} indices / {nvtx} vertices (max 65535)")
        if nidx % 3:
            raise ModelFormatError(f"mesh {k}: index count {nidx} isn't a whole number of triangles")
        w.patch(slots_p + SLOT_REC * k, "QQI", mats_p + MAT_REC * k, subs_p + SUB_REC * k, m.slot_tail)
        w.patch(subs_p + SUB_REC * k, "IiHHQQ", m.sub_word, m.sub_int, nidx, nvtx,
                subrt_p + RT_REC * k, streams_p + STREAM_REC * k)
        ib = w.put(np.asarray(m.indices, "<u2").tobytes()); w.align()
        vb = w.put(np.asarray(m.pos, "<f4").tobytes()); w.align()
        uv = w.put(np.asarray(m.uv, "<f4").tobytes()); w.align()
        nr = w.put(np.asarray(m.nrm, "<f4").tobytes()); w.align()
        skin = _write_skin(w, m, bones_p, brec, nb) if m.has_skin else 0
        w.patch(streams_p + STREAM_REC * k, "7Q", skin, ib, vb, nr, uv, *m.stream_tail)

    struct.pack_into("<I", w.b, 4, section)
    w.patch(0, "IIIQQHHQQ", MAGIC, model.flags, nm, bones_p, names_p, nb, model.count_extra, slots_p, rt_p)
    out = bytes(w.b)
    return (out, w.used) if return_used else out


def _write_skin(w, m, bones_p, brec, nb):
    covered = sum(r.count for g in m.groups for r in g.runs)
    if covered != len(m.pos):
        raise ModelFormatError(f"skin covers {covered} of {len(m.pos)} vertices")
    lead = m.skin_lead if m.skin_lead is not None else SKIN_LEAD_RULES["zero"](m)
    skin = w.put(struct.pack("<IIQ", lead, len(m.groups), 0)); w.align()
    groups_p = w.put(b"\0" * (24 * len(m.groups))); w.align()
    w.patch(skin, "IIQ", lead, len(m.groups), groups_p)
    for g, grp in enumerate(m.groups):
        if not 1 <= len(grp.bones) <= 4 or max(grp.bones) >= nb or min(grp.bones) < 0:
            raise ModelFormatError(f"bad skin group bones {grp.bones}")
        bl = w.put(struct.pack(f"<{len(grp.bones)}Q", *[bones_p + brec * i for i in grp.bones])); w.align()
        runs_p = w.rel()
        w.put(b"\0" * (16 * len(grp.runs)))
        weights_p = w.rel()
        for j, run in enumerate(grp.runs):
            wt = tuple(run.weights) + (0.0,) * (4 - len(run.weights))
            w.put(struct.pack("<4f", *wt))
            w.patch(runs_p + 16 * j, "IIQ", run.first, run.count, weights_p + 16 * j)
        w.align()
        w.patch(groups_p + 24 * g, "IQIQ", len(grp.bones), bl, len(grp.runs), runs_p)
    return skin


# What the first word of a skin record could count. The game's files decide
# which one it is (skin_lead_rule); new meshes then get their value the same way.
SKIN_LEAD_RULES = {
    "zero": lambda m: 0,
    "vertices": lambda m: len(m.pos),
    "groups": lambda m: len(m.groups),
    "runs": lambda m: sum(len(g.runs) for g in m.groups),
    "indices": lambda m: len(m.indices),
    "triangles": lambda m: len(m.indices) // 3,
    "group bones": lambda m: sum(len(g.bones) for g in m.groups),
    "distinct bones": lambda m: len({b for g in m.groups for b in g.bones}),
    "max group bones": lambda m: max((len(g.bones) for g in m.groups), default=0),
    "group bytes": lambda m: 24 * len(m.groups),
}


def skin_lead_rule(models):
    """Find the rule that gives the skin records' first word in the game's models.

    Returns (name, function). A constant shared by every mesh counts as a rule.
    Falls back to the most common value when nothing fits (name starts with "?").
    """
    meshes = [m for mod in models for m in mod.meshes if m.has_skin and m.skin_lead is not None]
    if not meshes:
        return "zero", SKIN_LEAD_RULES["zero"]
    for name, f in SKIN_LEAD_RULES.items():
        if all(f(m) == m.skin_lead for m in meshes):
            return name, f
    leads = [m.skin_lead for m in meshes]
    if len(set(leads)) == 1:
        c = leads[0]
        return f"constant {c}", lambda m: c
    c = max(set(leads), key=leads.count)
    return f"? most common {c} of {leads}", lambda m: c


def check_round_trip(data):
    """Rewrite a model read from the game and compare it with the original.

    Returns None when the rewrite matches byte for byte (padding and the
    unused tail of bone-name fields excepted), else a description of the
    first difference. Used before installing, so nothing is written into the
    game unless the writer reproduces the game's own files.
    """
    model = read(data)
    out, used = write(model, return_used=True)
    if len(out) != len(data):
        return f"rewritten size {len(out)} != original {len(data)}"
    a = np.frombuffer(out, np.uint8)
    b = np.frombuffer(bytes(data), np.uint8)
    diff = np.nonzero(a != b)[0]
    if not len(diff):
        return None
    mask = np.zeros(len(a), bool)
    for s, e in used:
        mask[s:e] = True
    real = diff[mask[diff]]
    if len(real):
        o = int(real[0])
        return (f"{len(real)} bytes differ, first at {o:#x}: "
                f"{bytes(b[o:o + 16]).hex(' ')} vs {bytes(a[o:o + 16]).hex(' ')}")
    return None
