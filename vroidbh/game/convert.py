"""Turn a VRM avatar into a replacement for the player model.

The game's clips store each bone's full local rotation, so the avatar keeps
Jango's bone orientations and joint names, and only the bone *positions*
come from the avatar. To make that hold, the avatar is first posed into
Jango's bind pose (each limb aimed along Jango's limb), its mesh is skinned
into that pose, and the joints are placed where the avatar's own joints end
up. Proportions stay the avatar's; the clips then move it as they move Jango.

Spring-bone chains (hair, skirts, ...) become extra bones under the bone
they hang from, and the physics is baked into every clip (see bake.py).
"""
import io
from dataclasses import dataclass, field

import numpy as np

from ..mathutil import qfrom_to, qmul, qinv, qrot, mat_to_quat, trs_matrix
from . import sbh_model as sm

# Jango's gameplay models use jangomap_rgba (2048x2048 BC7); it is loaded in
# every level he appears in, so the avatar's atlas replaces it and the meshes
# use the plain diffuse material type (1) on it.
TEXTURE = "jangomap_rgba.tga"
# Per-mesh sizes stay inside what the game's own Jango models use
# (largest: 5167 vertices, 6500 triangles in jango.bin).
MAX_TRIS = 6500
MAX_VERTS = 5000

# VRM humanoid bone -> game bone whose position it gives, per side.
_SIDES = {"right": "R", "left": "L"}


def human_to_game(version):
    m = {"hips": "root_joint", "spine": "spine_01", "chest": "spine_02", "upperChest": "spine_03",
         "neck": "neck", "head": "SOCK_head"}
    for side, s in _SIDES.items():
        m.update({
            f"{side}Shoulder": f"shoulder_{s}", f"{side}UpperArm": f"arm_{s}1",
            f"{side}LowerArm": f"arm_{s}2", f"{side}Hand": f"SOCK_hand_{s}",
            f"{side}UpperLeg": f"leg_{s}1", f"{side}LowerLeg": f"leg_{s}2",
            f"{side}Foot": f"ankle_{s}", f"{side}Toes": f"ball_{s}",
            f"{side}IndexProximal": f"index_{s}1", f"{side}IndexIntermediate": f"index_{s}2",
            f"{side}MiddleProximal": f"ring_{s}1", f"{side}MiddleIntermediate": f"ring_{s}2",
            f"{side}RingProximal": f"ring_{s}1", f"{side}RingIntermediate": f"ring_{s}2",
            f"{side}LittleProximal": f"ring_{s}1", f"{side}LittleIntermediate": f"ring_{s}2",
        })
        if version == 1:
            m.update({f"{side}ThumbMetacarpal": f"thumb_{s}1", f"{side}ThumbProximal": f"thumb_{s}2"})
        else:
            m.update({f"{side}ThumbProximal": f"thumb_{s}1", f"{side}ThumbIntermediate": f"thumb_{s}2"})
    return m


def aims(version):
    """(vrm bone, vrm child) aimed along (game bone, game child)."""
    a = [("spine", "chest", "spine_01", "spine_02"),
         ("neck", "head", "neck", "SOCK_head")]
    for side, s in _SIDES.items():
        th = ("ThumbMetacarpal", "ThumbProximal") if version == 1 else ("ThumbProximal", "ThumbIntermediate")
        a += [(f"{side}Shoulder", f"{side}UpperArm", f"shoulder_{s}", f"arm_{s}1"),
              (f"{side}UpperArm", f"{side}LowerArm", f"arm_{s}1", f"arm_{s}2"),
              (f"{side}LowerArm", f"{side}Hand", f"arm_{s}2", f"SOCK_hand_{s}"),
              (f"{side}Hand", f"{side}MiddleProximal", f"SOCK_hand_{s}", f"ring_{s}1"),
              (f"{side}IndexProximal", f"{side}IndexIntermediate", f"index_{s}1", f"index_{s}2"),
              (f"{side}MiddleProximal", f"{side}MiddleIntermediate", f"ring_{s}1", f"ring_{s}2"),
              (f"{side}RingProximal", f"{side}RingIntermediate", f"ring_{s}1", f"ring_{s}2"),
              (f"{side}LittleProximal", f"{side}LittleIntermediate", f"ring_{s}1", f"ring_{s}2"),
              (f"{side}{th[0]}", f"{side}{th[1]}", f"thumb_{s}1", f"thumb_{s}2"),
              (f"{side}UpperLeg", f"{side}LowerLeg", f"leg_{s}1", f"leg_{s}2"),
              (f"{side}LowerLeg", f"{side}Foot", f"leg_{s}2", f"ankle_{s}"),
              (f"{side}Foot", f"{side}Toes", f"ankle_{s}", f"ball_{s}")]
    return a


@dataclass
class Options:
    max_bones: int = 120          # total bones in the model, Jango's included
    physics: bool = True
    flip_v: bool = False          # flip texture rows (if it shows scrambled in game)
    atlas_size: int = 2048        # the size of the game texture it replaces
    # Limits taken from the game's own models (install.game_envelope); None = module defaults.
    max_meshes: int = None
    max_tris_mesh: int = None
    max_verts_mesh: int = None
    bone_names: dict = field(default_factory=dict)


@dataclass
class SpringRig:
    """Physics description in game space, for bake.py."""
    joints: list        # dicts: bone, parent, local_t, tail, length, stiffness, gravity, drag, hit_radius, colliders
    colliders: list     # dicts: bone, offset, tail (or None), radius
    chains: list        # lists of joint indices, root to tip


@dataclass
class Converted:
    model: sm.Model
    texture: np.ndarray            # (h, w, 4) uint8
    rig: SpringRig
    translation_scale: dict        # game bone -> factor for translation keys
    bind_local: list               # 4x4 per bone (avatar bind, game space)
    stats: dict


# ---- small helpers --------------------------------------------------------

def _unit(v):
    n = np.linalg.norm(v)
    return v / n if n > 1e-9 else v


def _rot_from_to(a, b):
    q = qfrom_to(a, b)
    return trs_matrix([0, 0, 0], q, [1, 1, 1])[:3, :3]


def _horiz(v, up):
    return v - up * np.dot(v, up)


def _basis(right, fwd, up):
    """Orthonormal columns (right, forward, up), up kept exact."""
    up = _unit(up)
    right = _unit(_horiz(right, up))
    fwd = _unit(_horiz(fwd, up) - right * np.dot(fwd, right))
    return np.stack([right, fwd, up], axis=1)


# ---- main ----------------------------------------------------------------

def convert(vrm, jango, opts=None, progress=lambda m: None):
    """vrm: Vrm already scaled to the player's height. jango: sbh_model.Model."""
    opts = opts or Options()
    version = vrm.version
    vsk = vrm.skeleton()
    vrest = vsk.world_matrices()
    nnodes = len(vsk.bones)
    human = vrm.humanoid
    jw = jango.world()
    jidx = {b.name: i for i, b in enumerate(jango.bones)}
    need = ["root_joint", "pelvis", "spine_01", "neck", "SOCK_head", "shoulder_R", "shoulder_L",
            "arm_R1", "arm_R2", "SOCK_hand_R", "leg_R1", "leg_R2", "ankle_R", "ball_R", "leg_L1"]
    missing = [n for n in need if n not in jidx]
    if missing:
        raise sm.ModelFormatError(f"player skeleton lacks bones {missing}")
    for h in ("hips", "spine", "head", "leftUpperArm", "rightUpperArm", "leftUpperLeg", "rightUpperLeg",
              "leftFoot", "rightFoot"):
        if h not in human:
            raise ValueError(f"the avatar has no '{h}' humanoid bone")

    def jpos(n):
        return jw[jidx[n]][:3, 3]

    def vpos(h):
        return vrest[human[h]][:3, 3]

    # 1. Axis map: anatomical right/forward/up of the avatar onto Jango's.
    up_g = np.array([0.0, 0.0, 1.0])
    right_g = jpos("shoulder_R") - jpos("shoulder_L")
    fwd_g = jpos("ball_R") - jpos("ankle_R")
    up_v = np.array([0.0, 1.0, 0.0])
    right_v = vpos("rightUpperArm") - vpos("leftUpperArm")
    toes = "rightToes" if "rightToes" in human else None
    fwd_v = (vpos(toes) - vpos("rightFoot")) if toes else np.cross(up_v, right_v)
    if np.linalg.norm(_horiz(fwd_v, up_v)) < 1e-4:
        fwd_v = np.cross(up_v, right_v)
    Bg, Bv = _basis(right_g, fwd_g, up_g), _basis(right_v, fwd_v, up_v)
    R = Bg @ Bv.T
    mirrored = np.linalg.det(R) < 0
    Rinv = R.T

    # 2. Pose the avatar into Jango's bind pose (in VRM space).
    node_of = {h: n for h, n in human.items()}
    aim_for = {}
    for vb, vc, gb, gc in aims(version):
        if vb in node_of and vc in node_of and gb in jidx and gc in jidx:
            d = jpos(gc) - jpos(gb)
            if np.linalg.norm(d) > 1e-4:
                aim_for[node_of[vb]] = (node_of[vc], Rinv @ _unit(d))
    if "chest" in node_of and "spine_02" in jidx:
        nxt = "upperChest" if "upperChest" in node_of else "neck"
        gnext = "spine_03" if nxt == "upperChest" else "neck"
        if nxt in node_of and gnext in jidx:
            aim_for[node_of["chest"]] = (node_of[nxt], Rinv @ _unit(jpos(gnext) - jpos("spine_02")))
    if "upperChest" in node_of and "neck" in node_of and "spine_03" in jidx:
        aim_for[node_of["upperChest"]] = (node_of["neck"], Rinv @ _unit(jpos("neck") - jpos("spine_03")))

    order = vsk._order()
    D = [np.eye(3)] * nnodes
    P = [None] * nnodes
    for n in order:
        par = vsk.bones[n].parent
        Dp = D[par] if par >= 0 else np.eye(3)
        P[n] = vrest[n][:3, 3] if par < 0 else P[par] + Dp @ (vrest[n][:3, 3] - vrest[par][:3, 3])
        Dn = Dp
        if n in aim_for:
            child, target = aim_for[n]
            seg = vrest[child][:3, 3] - vrest[n][:3, 3]
            if np.linalg.norm(seg) > 1e-6:
                Dn = _rot_from_to(Dp @ seg, target) @ Dp
        D[n] = Dn
    pose_world = []
    for n in range(nnodes):
        m = np.eye(4)
        rs = vrest[n][:3, :3]
        m[:3, :3] = D[n] @ rs
        m[:3, 3] = P[n]
        pose_world.append(m)

    # 3. Game skeleton: Jango's bones at the avatar's joints.
    h2g = human_to_game(version)
    sources = {}
    for h, g in h2g.items():
        if h in node_of and g in jidx:
            sources.setdefault(g, []).append(node_of[h])
    pos_g = [None] * len(jango.bones)
    for i, b in enumerate(jango.bones):
        src = sources.get(b.name)
        if src:
            p = np.mean([P[n] for n in src], axis=0)
            pos_g[i] = R @ p
        elif b.parent < 0:
            pos_g[i] = jw[i][:3, 3].copy()
        else:
            pos_g[i] = pos_g[b.parent] + (jw[i][:3, 3] - jw[b.parent][:3, 3])
    # Bones whose avatar source is missing were placed from their parent; a
    # missing upper chest goes between chest and neck instead.
    if "spine_03" in jidx and "spine_03" not in sources and "spine_02" in jidx and "neck" in sources:
        pos_g[jidx["spine_03"]] = (pos_g[jidx["spine_02"]] + pos_g[jidx["neck"]]) / 2
    world_g = []
    for i in range(len(jango.bones)):
        m = np.eye(4)
        m[:3, :3] = jw[i][:3, :3]
        m[:3, 3] = pos_g[i]
        world_g.append(m)

    # 4. Which game bone each avatar node's weights go to; spring joints get their own.
    spring_nodes, chains_v = [], []
    if opts.physics:
        for ch in vrm.chains:
            nodes = [j.node for j in ch.joints]
            chains_v.append((ch, nodes))
            spring_nodes += [n for n in nodes if n not in spring_nodes]
    human_nodes = {n: h for h, n in node_of.items()}
    budget = max(0, opts.max_bones - len(jango.bones))
    spring_nodes = _prune_springs(vsk, spring_nodes, budget)
    sset = set(spring_nodes)

    target = [None] * nnodes   # game bone index (Jango) or ("s", node)
    for n in order:
        h = human_nodes.get(n)
        g = h2g.get(h) if h else None
        if n in sset:
            target[n] = ("s", n)
        elif g in jidx:
            target[n] = jidx[g]
        else:
            par = vsk.bones[n].parent
            target[n] = target[par] if par >= 0 else jidx["root_joint"]

    # Spring bones appended after Jango's, parents first.
    bones = []
    for i, b in enumerate(jango.bones):
        local = world_g[i] if b.parent < 0 else np.linalg.inv(world_g[b.parent]) @ world_g[i]
        bones.append(sm.Bone(b.name, b.parent, local, np.linalg.inv(world_g[i]), b.name_raw, b.words, b.tail,
                             b.scratch))
    used_names = {b.name.lower() for b in bones}
    spring_index = {}
    for n in [n for n in order if n in sset]:
        par = vsk.bones[n].parent
        pt = target[par] if par >= 0 else jidx["root_joint"]
        pidx = spring_index[pt[1]] if isinstance(pt, tuple) else pt
        m = np.eye(4)
        m[:3, :3] = world_g[pidx][:3, :3]
        m[:3, 3] = R @ P[n]
        name = _game_name(vsk.bones[n].name, used_names)
        spring_index[n] = len(bones)
        world_g.append(m)
        bones.append(sm.Bone(name, pidx, np.linalg.inv(world_g[pidx]) @ m, np.linalg.inv(m), None,
                             jango.bones[min(1, len(jango.bones) - 1)].words, 0,
                             (np.eye(4), np.eye(4))))
    gidx = [spring_index[t[1]] if isinstance(t, tuple) else t for t in target]

    # 5. Meshes.
    progress("Building the avatar's mesh and texture…")
    verts, tris, atlas, astats = _gather_meshes(vrm, vsk, vrest, pose_world, gidx, R, opts)
    max_t = opts.max_tris_mesh or MAX_TRIS
    max_v = opts.max_verts_mesh or MAX_VERTS
    astats["triangles_before_simplifying"] = int(len(tris))
    if opts.max_meshes:
        # Room for the pieces the game allows, with a margin for uneven cuts.
        budget = int(opts.max_meshes * min(max_t, max_v * 1.2) * 0.85)
        for _ in range(6):
            if len(tris) <= budget:
                break
            progress(f"Simplifying the avatar's mesh to fit the game ({len(tris)} → {budget} triangles)…")
            verts, tris = _decimate(verts, tris, budget)
    meshes = _split_meshes(verts, tris, jango, mirrored, max_t, max_v)
    if opts.max_meshes and len(meshes) > opts.max_meshes:
        raise ValueError(f"the avatar needs {len(meshes)} mesh pieces; the game's models have at most "
                         f"{opts.max_meshes}")

    model = sm.Model(jango.flags, jango.root.copy(), bones, meshes, jango.count_extra, jango.runtime,
                     [b"\0" * sm.RT_REC] * len(meshes))
    model.meshes = meshes

    # 6. Physics rig in game space.
    rig = _rig(vrm, vsk, chains_v, sset, spring_index, gidx, pose_world, world_g, R) if spring_index else \
        SpringRig([], [], [])

    # 7. Translation keys scale with the avatar's bone lengths.
    scale = {}
    for i, b in enumerate(jango.bones):
        jt = np.linalg.norm(b.local[:3, 3])
        at = np.linalg.norm(bones[i].local[:3, 3])
        if b.parent >= 0 and jt > 1e-4:
            scale[b.name] = float(at / jt)
    stats = {"bones": len(bones), "spring_bones": len(spring_index), "meshes": len(meshes),
             "triangles": int(sum(len(m.indices) for m in meshes) // 3),
             "vertices": int(sum(len(m.pos) for m in meshes)), "mirrored_axes": bool(mirrored),
             "hip_scale": scale.get("root_joint"), **astats}
    return Converted(model, atlas, rig, scale, [b.local for b in bones], stats)


def _game_name(name, used):
    base = "".join(c if 32 < ord(c) < 127 else "_" for c in name)[:28] or "spring"
    cand, k = base, 1
    while cand.lower() in used:
        k += 1
        cand = f"{base[:26]}_{k}"
    used.add(cand.lower())
    return cand


def _prune_springs(vsk, nodes, budget):
    """Keep at most `budget` spring joints, dropping the deepest ones first."""
    if len(nodes) <= budget:
        return list(nodes)
    sset = set(nodes)

    def depth(n):
        d, p = 0, vsk.bones[n].parent
        while p >= 0 and p in sset:
            d += 1
            p = vsk.bones[p].parent
        return d

    ranked = sorted(nodes, key=lambda n: (depth(n), nodes.index(n)))
    keep = set(ranked[:budget])
    return [n for n in nodes if n in keep]


# ---- meshes ----------------------------------------------------------------

@dataclass
class _Verts:
    pos: list = field(default_factory=list)
    nrm: list = field(default_factory=list)
    uv: list = field(default_factory=list)
    bones: list = field(default_factory=list)    # (v, 4) int
    weights: list = field(default_factory=list)  # (v, 4) float


def _normalised(vrm, acc_idx):
    a = vrm.read_accessor(acc_idx)
    acc = vrm.gltf["accessors"][acc_idx]
    if a.dtype == np.uint8:
        a = a / 255.0
    elif a.dtype == np.uint16 and acc.get("normalized", True):
        a = a / 65535.0
    return a.astype(np.float64)


def _load_image(vrm, tex_index):
    from PIL import Image
    g = vrm.gltf
    tex = g["textures"][tex_index]
    src = tex.get("source")
    if src is None:
        src = tex.get("extensions", {}).get("KHR_texture_basisu", {}).get("source")
    img = g["images"][src]
    view = g["bufferViews"][img["bufferView"]]
    o = view.get("byteOffset", 0)
    data = bytes(vrm.bin[o:o + view["byteLength"]])
    return Image.open(io.BytesIO(data)).convert("RGBA")


def _material_image(vrm, mat_index, cache):
    """RGBA uint8 image of a material's base colour (texture x factor), alpha mode, cutoff."""
    if mat_index in cache:
        return cache[mat_index]
    g = vrm.gltf
    mat = g.get("materials", [])[mat_index] if mat_index is not None else {}
    pbr = mat.get("pbrMetallicRoughness", {})
    factor = np.array(pbr.get("baseColorFactor", [1, 1, 1, 1]), float)
    ti = pbr.get("baseColorTexture", {}).get("index")
    if ti is None and vrm.version == 0:
        props = g["extensions"]["VRM"].get("materialProperties", [])
        name = mat.get("name")
        for p in props:
            if p.get("name") == name:
                ti = p.get("textureProperties", {}).get("_MainTex")
                col = p.get("vectorProperties", {}).get("_Color")
                if col:
                    factor = np.array(col, float)
    if ti is not None:
        try:
            img = np.asarray(_load_image(vrm, ti), np.float64)
        except Exception:  # noqa: BLE001 - unreadable image: fall back to the colour
            img = np.full((4, 4, 4), 255.0)
    else:
        img = np.full((4, 4, 4), 255.0)
    # baseColorFactor is linear; apply it in linear light.
    lin = np.where(img[..., :3] / 255 <= 0.04045, img[..., :3] / 255 / 12.92,
                   ((img[..., :3] / 255 + 0.055) / 1.055) ** 2.4) * factor[:3]
    srgb = np.where(lin <= 0.0031308, lin * 12.92, 1.055 * np.power(np.clip(lin, 0, None), 1 / 2.4) - 0.055)
    out = np.concatenate([np.clip(srgb * 255, 0, 255), img[..., 3:] * factor[3]], axis=2)
    res = (np.round(out).astype(np.uint8), mat.get("alphaMode", "OPAQUE"), mat.get("alphaCutoff", 0.5))
    cache[mat_index] = res
    return res


def _pack(sizes, side):
    """Shelf-pack (w, h) rectangles into side x side; returns positions or None."""
    order = sorted(range(len(sizes)), key=lambda i: -sizes[i][1])
    pos = [None] * len(sizes)
    x = y = shelf = 0
    for i in order:
        w, h = sizes[i]
        if w > side:
            return None
        if x + w > side:
            x, y, shelf = 0, y + shelf, 0
        if y + h > side:
            return None
        pos[i] = (x, y)
        x += w
        shelf = max(shelf, h)
    return pos


def _build_atlas(images, opts):
    from PIL import Image
    area = sum(im.shape[0] * im.shape[1] for im in images)
    side = opts.atlas_size or (4096 if area > 2048 * 2048 * 1.2 else 2048)
    pad = 4
    f = min(1.0, (side * side * 0.9 / max(area, 1)) ** 0.5)
    while True:
        sizes = [(max(8, int(im.shape[1] * f) // 4 * 4), max(8, int(im.shape[0] * f) // 4 * 4)) for im in images]
        pos = _pack([(w + 2 * pad, h + 2 * pad) for w, h in sizes], side)
        if pos is not None:
            break
        f *= 0.9
    atlas = np.zeros((side, side, 4), np.uint8)
    rects = []
    for im, (w, h), (x, y) in zip(images, sizes, pos):
        r = np.asarray(Image.fromarray(im).resize((w, h), Image.LANCZOS)) if (w, h) != im.shape[1::-1] else im
        r = np.pad(r, ((pad, pad), (pad, pad), (0, 0)), mode="edge")
        atlas[y:y + h + 2 * pad, x:x + w + 2 * pad] = r
        rects.append((x + pad, y + pad, w, h))
    return atlas, rects, side


def _sample_alpha(img, uv):
    h, w = img.shape[:2]
    x = np.clip((uv[:, 0] % 1.0) * w, 0, w - 1).astype(int)
    y = np.clip((uv[:, 1] % 1.0) * h, 0, h - 1).astype(int)
    return img[y, x, 3] / 255.0


def _gather_meshes(vrm, vsk, vrest, pose_world, gidx, R, opts):
    g = vrm.gltf
    skin_mats = {}
    prims, mats = [], {}
    cache = {}
    for ni, node in enumerate(g["nodes"]):
        if "mesh" not in node:
            continue
        mesh = g["meshes"][node["mesh"]]
        for prim in mesh["primitives"]:
            if prim.get("mode", 4) != 4:
                continue
            mi = prim.get("material")
            if mi not in mats:
                mats[mi] = len(mats)
            prims.append((ni, node, prim, mi))
    images = []
    infos = {}
    for mi, k in sorted(mats.items(), key=lambda kv: kv[1]):
        img, mode, cutoff = _material_image(vrm, mi, cache)
        images.append(img)
        infos[mi] = (k, img, mode, cutoff)
    atlas, rects, side = _build_atlas(images, opts)
    atlas[..., 3] = 255

    v = _Verts()
    tris = []
    base = 0
    dropped = 0
    for ni, node, prim, mi in prims:
        at = prim["attributes"]
        pos = vrm.read_accessor(at["POSITION"]).astype(np.float64)
        nv = len(pos)
        nrm = vrm.read_accessor(at["NORMAL"]).astype(np.float64) if "NORMAL" in at else np.zeros((nv, 3))
        uv = _normalised(vrm, at["TEXCOORD_0"]) if "TEXCOORD_0" in at else np.zeros((nv, 2))
        if "indices" in prim:
            idx = vrm.read_accessor(prim["indices"]).astype(np.int64).reshape(-1, 3)
        else:
            idx = np.arange(nv).reshape(-1, 3)
        if "skin" in node and "JOINTS_0" in at and "WEIGHTS_0" in at:
            skin = g["skins"][node["skin"]]
            if node["skin"] not in skin_mats:
                ibm = vrm.read_accessor(skin["inverseBindMatrices"]).astype(np.float64).reshape(-1, 4, 4).transpose(0, 2, 1) \
                    if "inverseBindMatrices" in skin else np.tile(np.eye(4), (len(skin["joints"]), 1, 1))
                skin_mats[node["skin"]] = (np.array(skin["joints"]),
                                           np.stack([pose_world[j] for j in skin["joints"]]) @ ibm)
            joints_nodes, M = skin_mats[node["skin"]]
            J = vrm.read_accessor(at["JOINTS_0"]).astype(np.int64)
            W = _normalised(vrm, at["WEIGHTS_0"])
            s = W.sum(1, keepdims=True)
            W = np.where(s > 0, W / np.where(s > 0, s, 1), np.array([1.0, 0, 0, 0]))
            Mv = np.einsum("vk,vkij->vij", W, M[J])
            nodes_of = joints_nodes[J]
        else:
            Mv = np.tile(pose_world[ni], (nv, 1, 1))
            nodes_of = np.full((nv, 4), ni)
            W = np.tile([1.0, 0, 0, 0], (nv, 1))
        p = np.einsum("vij,vj->vi", Mv[:, :3, :3], pos) + Mv[:, :3, 3]
        n = np.einsum("vij,vj->vi", Mv[:, :3, :3], nrm)
        n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-9)
        k, img, mode, cutoff = infos[mi]
        if mode in ("MASK", "BLEND") and len(idx):
            a = _sample_alpha(img, uv)
            cen = (uv[idx[:, 0]] + uv[idx[:, 1]] + uv[idx[:, 2]]) / 3
            ac = _sample_alpha(img, cen)
            lim = min(cutoff, 0.5) * 0.25 if mode == "MASK" else 0.05
            keep = ~((a[idx] < lim).all(1) & (ac < lim))
            dropped += int((~keep).sum())
            idx = idx[keep]
        x0, y0, w, h = rects[k]
        u = np.clip(uv[:, 0], 0, 1)
        vv = np.clip(uv[:, 1], 0, 1)
        auv = np.stack([(x0 + 0.5 + u * (w - 1)) / side, (y0 + 0.5 + vv * (h - 1)) / side], 1)
        gb = np.array(gidx)[nodes_of]
        v.pos.append(p @ R.T); v.nrm.append(n @ R.T); v.uv.append(auv)
        v.bones.append(gb); v.weights.append(W)
        tris.append(idx + base)
        base += nv
    if opts.flip_v:
        # For a renderer whose texture origin is bottom-left: store rows flipped.
        atlas = atlas[::-1].copy()
    if not tris:
        raise ValueError("the avatar has no triangle meshes")
    verts = {k: np.concatenate(getattr(v, k)) for k in ("pos", "nrm", "uv", "bones", "weights")}
    stats = {"materials": len(mats), "texture_size": side, "transparent_triangles_dropped": dropped}
    return verts, np.concatenate(tris), atlas, stats


def _winding_sign(pos, idx, nrm):
    a, b, c = pos[idx[:, 0]], pos[idx[:, 1]], pos[idx[:, 2]]
    face = np.cross(b - a, c - a)
    vn = nrm[idx[:, 0]] + nrm[idx[:, 1]] + nrm[idx[:, 2]]
    return float(np.sign(np.sum(np.einsum("ij,ij->i", face, vn))))


def _decimate(verts, tris, target):
    """Quadric simplification to about `target` triangles; each kept vertex
    keeps its own UV, normal and skin weights."""
    import fast_simplification as fs
    pos = np.ascontiguousarray(verts["pos"], np.float64)
    t = np.ascontiguousarray(tris, np.int32)
    _, _, collapses = fs.simplify(pos, t, target_count=int(target), return_collapses=True)
    _, new_tris, mapping = fs.replay_simplification(pos, t, collapses)
    mapping = np.asarray(mapping)
    # The surviving original vertex of each new vertex: the one a collapse kept.
    survivor = np.full(int(mapping.max()) + 1, -1, np.int64)
    kept = np.ones(len(pos), bool)
    if len(collapses):
        kept[np.asarray(collapses)[:, 1]] = False
    idx = np.nonzero(kept)[0]
    survivor[mapping[idx]] = idx
    missing = survivor < 0
    if missing.any():   # fall back to any original vertex that maps there
        first = np.full(len(survivor), -1, np.int64)
        first[mapping[::-1]] = np.arange(len(mapping))[::-1]
        survivor[missing] = first[missing]
    new_tris = np.asarray(new_tris, np.int64)
    new_tris = new_tris[(new_tris[:, 0] != new_tris[:, 1]) & (new_tris[:, 1] != new_tris[:, 2])
                        & (new_tris[:, 0] != new_tris[:, 2])]
    used = np.unique(new_tris)
    remap = np.full(len(survivor), -1, np.int64)
    remap[used] = np.arange(len(used))
    src = survivor[used]
    out = {k: np.asarray(v)[src] for k, v in verts.items()}
    return out, remap[new_tris]


def _split_meshes(verts, tris, jango, mirrored, max_tris=None, max_verts=None):
    """Cut into meshes the game can index (16-bit), each with its skin groups."""
    # Follow the game's own winding convention, measured on the player model.
    ref = [(_winding_sign(m.pos.astype(float), m.indices.reshape(-1, 3).astype(int), m.nrm.astype(float)),
            len(m.indices)) for m in jango.meshes if len(m.indices)]
    game_sign = np.sign(sum(s * n for s, n in ref)) or 1.0
    ours = _winding_sign(verts["pos"], tris, verts["nrm"]) or 1.0
    if ours != game_sign:
        tris = tris[:, [0, 2, 1]]

    # Per-vertex weights summed per game bone, top four kept.
    vb, vw = verts["bones"], verts["weights"]
    nv = len(vb)
    keys = []
    bw = np.zeros((nv, 4)); bb = np.zeros((nv, 4), np.int64)
    for i in range(nv):
        acc = {}
        for b, w in zip(vb[i], vw[i]):
            if w > 0:
                acc[int(b)] = acc.get(int(b), 0.0) + float(w)
        top = sorted(acc.items(), key=lambda t: -t[1])[:4] or [(int(vb[i][0]), 1.0)]
        top.sort()
        s = sum(w for _, w in top)
        for k, (b, w) in enumerate(top):
            bb[i, k], bw[i, k] = b, w / s
        keys.append(tuple(b for b, _ in top))

    template = jango.meshes[0]
    out = []
    start = 0
    while start < len(tris):
        chunk, used = [], {}
        for t in tris[start:]:
            new = [x for x in t if x not in used]
            if len(chunk) >= (max_tris or MAX_TRIS) or len(used) + len(set(new)) > (max_verts or MAX_VERTS):
                break
            for x in t:
                if x not in used:
                    used[x] = len(used)
            chunk.append(t)
        start += len(chunk)
        old = np.array(list(used.keys()))
        # Order vertices by skin group so equal weights form runs.
        order = sorted(range(len(old)), key=lambda j: (keys[old[j]], tuple(np.round(bw[old[j]], 6))))
        old = old[order]
        remap = {int(o): k for k, o in enumerate(old)}
        idx = np.array([[remap[int(x)] for x in t] for t in chunk], np.uint16).reshape(-1)
        groups, cur = [], None
        for k, o in enumerate(old):
            key = keys[o]
            wt = tuple(float(x) for x in bw[o][:len(key)])
            if cur is None or cur.bones != key:
                cur = sm.Group(key, [])
                groups.append(cur)
            if cur.runs and cur.runs[-1].weights[:len(key)] == wt and cur.runs[-1].first + cur.runs[-1].count == k:
                cur.runs[-1].count += 1
            else:
                cur.runs.append(sm.Run(k, 1, wt + (0.0,) * (4 - len(wt))))
        mat = sm.Material(1, TEXTURE, "")
        out.append(sm.Mesh(idx, verts["pos"][old].astype(np.float32), verts["uv"][old].astype(np.float32),
                           verts["nrm"][old].astype(np.float32), groups, mat, template.sub_word,
                           template.sub_int, template.slot_tail, (0, 0), True))
    return out


# ---- physics rig --------------------------------------------------------------

def _rig(vrm, vsk, chains_v, sset, spring_index, gidx, pose_world, world_g, R):
    joints, chains = [], []
    jid = {}
    for ch, nodes in chains_v:
        nodes = [n for n in nodes if n in sset]
        if not nodes:
            continue
        ids = []
        for k, n in enumerate(nodes):
            if n in jid:
                ids.append(jid[n])
                continue
            spec = next(j for j in ch.joints if j.node == n)
            b = spring_index[n]
            wm = world_g[b]
            if k + 1 < len(nodes):
                tail_w = R @ pose_world[nodes[k + 1]][:3, 3]
            else:
                kids = [c for c in vsk.children(n) if c in spring_index]
                if kids:
                    tail_w = R @ pose_world[kids[0]][:3, 3]
                else:
                    par = vsk.bones[n].parent
                    d = pose_world[n][:3, 3] - pose_world[par][:3, 3] if par >= 0 else np.array([0, -1.0, 0])
                    tail_w = R @ (pose_world[n][:3, 3] + _unit(d) * 0.07)
            tail_local = wm[:3, :3].T @ (tail_w - wm[:3, 3])
            jid[n] = len(joints)
            joints.append({
                "bone": b, "parent": None, "tail": tail_local, "length": float(np.linalg.norm(tail_local)),
                "stiffness": float(spec.stiffness), "gravity": R @ np.asarray(spec.gravity_dir, float) * spec.gravity_power,
                "drag": float(spec.drag), "hit_radius": float(spec.hit_radius), "colliders": list(ch.collider_groups)})
            ids.append(jid[n])
        chains.append(ids)
    colliders, group_ids = [], []
    for grp in vrm.collider_groups:
        ids = []
        for ci in grp:
            c = vrm.colliders[ci]
            b = gidx[c.node]
            m = pose_world[c.node]
            inv = np.linalg.inv(world_g[b])
            off = inv[:3, :3] @ (R @ (m[:3, :3] @ np.asarray(c.offset, float) + m[:3, 3])) + inv[:3, 3]
            tail = None
            if c.tail is not None:
                tail = inv[:3, :3] @ (R @ (m[:3, :3] @ np.asarray(c.tail, float) + m[:3, 3])) + inv[:3, 3]
            ids.append(len(colliders))
            colliders.append({"bone": b, "offset": off, "tail": tail, "radius": float(c.radius)})
        group_ids.append(ids)
    for j in joints:
        j["colliders"] = sorted({c for gi in j["colliders"] if gi < len(group_ids) for c in group_ids[gi]})
    return SpringRig(joints, colliders, chains)
