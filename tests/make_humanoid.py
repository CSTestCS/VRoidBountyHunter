"""A full (but tiny) humanoid VRM for end-to-end tests: T-pose, textured, skinned,
with a spring-bone hair chain and a head collider. Everything here is made up."""
import io
import json
import struct

import numpy as np


def _png(color, size=16, alpha_hole=False):
    from PIL import Image
    a = np.zeros((size, size, 4), np.uint8)
    a[...] = color
    if alpha_hole:
        a[: size // 2, :, 3] = 0
    buf = io.BytesIO()
    Image.fromarray(a).save(buf, "PNG")
    return buf.getvalue()


# name, humanoid bone, parent index, local translation (VRM space: y up, avatar faces +z, its left is +x)
def _bones(height):
    s = height / 1.6
    b = [("Hips", "hips", -1, (0, 0.85, 0)), ("Spine", "spine", 0, (0, 0.1, 0)),
         ("Chest", "chest", 1, (0, 0.12, 0)), ("UpperChest", "upperChest", 2, (0, 0.12, 0)),
         ("Neck", "neck", 3, (0, 0.12, 0)), ("Head", "head", 4, (0, 0.08, 0))]
    for side, x in (("left", 1), ("right", -1)):
        p = len(b)
        b += [(f"{side}Shoulder", f"{side}Shoulder", 3, (0.03 * x, 0.08, 0)),
              (f"{side}UpperArm", f"{side}UpperArm", p, (0.1 * x, 0, 0)),
              (f"{side}LowerArm", f"{side}LowerArm", p + 1, (0.24 * x, 0, 0)),
              (f"{side}Hand", f"{side}Hand", p + 2, (0.22 * x, 0, 0))]
        h = p + 3
        for f, fz in (("Index", 0.02), ("Middle", 0.0), ("Ring", -0.015), ("Little", -0.03)):
            q = len(b)
            b += [(f"{side}{f}Proximal", f"{side}{f}Proximal", h, (0.08 * x, 0, fz)),
                  (f"{side}{f}Intermediate", f"{side}{f}Intermediate", q, (0.03 * x, 0, 0)),
                  (f"{side}{f}Distal", f"{side}{f}Distal", q + 1, (0.02 * x, 0, 0))]
        q = len(b)
        b += [(f"{side}ThumbMetacarpal", f"{side}ThumbMetacarpal", h, (0.02 * x, -0.01, 0.03)),
              (f"{side}ThumbProximal", f"{side}ThumbProximal", q, (0.03 * x, 0, 0.02)),
              (f"{side}ThumbDistal", f"{side}ThumbDistal", q + 1, (0.02 * x, 0, 0.01))]
        p = len(b)
        b += [(f"{side}UpperLeg", f"{side}UpperLeg", 0, (0.09 * x, -0.05, 0)),
              (f"{side}LowerLeg", f"{side}LowerLeg", p, (0, -0.37, 0)),
              (f"{side}Foot", f"{side}Foot", p + 1, (0, -0.36, 0)),
              (f"{side}Toes", f"{side}Toes", p + 2, (0, -0.06, 0.12))]
    head = 5
    b += [("Hair1", None, head, (0, 0.1, -0.08)), ("Hair2", None, len(b), (0, -0.1, -0.02)),
          ("Hair3", None, len(b) + 1, (0, -0.1, 0))]
    return [(n, h, p, tuple(np.array(t) * s)) for n, h, p, t in b]


def make_humanoid(path, height=1.55, version=1):
    bones = _bones(height)
    world = []
    for n, h, p, t in bones:
        world.append(np.array(t) + (world[p] if p >= 0 else 0))
    # A small box around each bone, weighted to it; the hair boxes blend with the head.
    pos, nrm, uv, joints, weights, idx = [], [], [], [], [], []
    corners = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], float)
    faces = [(0, 1, 3), (0, 3, 2), (4, 6, 7), (4, 7, 5), (0, 4, 5), (0, 5, 1),
             (2, 3, 7), (2, 7, 6), (0, 2, 6), (0, 6, 4), (1, 5, 7), (1, 7, 3)]
    tri_lists = ([], [])
    for i, (n, h, p, t) in enumerate(bones):
        r = 0.03 if "Hair" not in n else 0.02
        base = len(pos)
        for c in corners:
            pos.append(world[i] + c * r)
            nrm.append(c / np.linalg.norm(c))
            uv.append([(c[0] + 1) / 2, (c[1] + 1) / 2])
            if "Hair" in n:
                joints.append([i, 5, 0, 0]); weights.append([0.8, 0.2, 0, 0])
            else:
                joints.append([i, 0, 0, 0]); weights.append([1, 0, 0, 0])
        target = tri_lists[1] if "Hair" in n else tri_lists[0]
        for f in faces:
            target.append([base + f[0], base + f[1], base + f[2]])
    pos = np.array(pos, np.float32); nrm = np.array(nrm, np.float32); uv = np.array(uv, np.float32)
    joints = np.array(joints, np.uint16); weights = np.array(weights, np.float32)
    idx0 = np.array(tri_lists[0], np.uint32).reshape(-1)
    idx1 = np.array(tri_lists[1], np.uint32).reshape(-1)
    ibm = np.stack([np.linalg.inv(np.block([[np.eye(3), np.array(w)[:, None]], [np.zeros((1, 3)), 1]])).T.reshape(16)
                    for w in world]).astype(np.float32)
    png0, png1 = _png([200, 150, 120, 255]), _png([40, 30, 90, 255], alpha_hole=True)

    chunks, views, accs = [], [], []

    def add(data, target=None):
        off = sum(len(c) for c in chunks)
        chunks.append(data + b"\0" * (-len(data) % 4))
        v = {"buffer": 0, "byteOffset": off, "byteLength": len(data)}
        if target:
            v["target"] = target
        views.append(v)
        return len(views) - 1

    def acc(arr, ctype, typ, target=None, minmax=False):
        v = add(arr.tobytes(), target)
        a = {"bufferView": v, "componentType": ctype, "count": len(arr), "type": typ}
        if minmax:
            a["min"] = arr.min(0).tolist(); a["max"] = arr.max(0).tolist()
        accs.append(a)
        return len(accs) - 1

    a_pos = acc(pos, 5126, "VEC3", minmax=True)
    a_nrm = acc(nrm, 5126, "VEC3")
    a_uv = acc(uv, 5126, "VEC2")
    a_j = acc(joints, 5123, "VEC4")
    a_w = acc(weights, 5126, "VEC4")
    a_i0 = acc(idx0, 5125, "SCALAR")
    a_i1 = acc(idx1, 5125, "SCALAR")
    a_ibm = acc(ibm, 5126, "MAT4")
    img0, img1 = add(png0), add(png1)
    nodes = []
    for i, (n, h, p, t) in enumerate(bones):
        nd = {"name": n, "translation": list(map(float, t))}
        kids = [j for j, b in enumerate(bones) if b[2] == i]
        if kids:
            nd["children"] = kids
        nodes.append(nd)
    nodes.append({"name": "Body", "mesh": 0, "skin": 0})
    attrs = {"POSITION": a_pos, "NORMAL": a_nrm, "TEXCOORD_0": a_uv, "JOINTS_0": a_j, "WEIGHTS_0": a_w}
    blob = b"".join(chunks)
    human = {h: i for i, (n, h, p, t) in enumerate(bones) if h}
    gltf = {
        "asset": {"version": "2.0"}, "scene": 0, "scenes": [{"nodes": [0, len(bones)]}],
        "nodes": nodes, "buffers": [{"byteLength": len(blob)}], "bufferViews": views, "accessors": accs,
        "images": [{"bufferView": img0, "mimeType": "image/png"}, {"bufferView": img1, "mimeType": "image/png"}],
        "textures": [{"source": 0}, {"source": 1}],
        "materials": [{"name": "Body", "pbrMetallicRoughness": {"baseColorTexture": {"index": 0}}},
                      {"name": "Hair", "alphaMode": "MASK", "alphaCutoff": 0.5,
                       "pbrMetallicRoughness": {"baseColorTexture": {"index": 1},
                                                "baseColorFactor": [1, 0.9, 0.9, 1]}}],
        "meshes": [{"primitives": [{"attributes": attrs, "indices": a_i0, "material": 0},
                                   {"attributes": attrs, "indices": a_i1, "material": 1}]}],
        "skins": [{"joints": list(range(len(bones))), "inverseBindMatrices": a_ibm}],
    }
    hair = [len(bones) - 3, len(bones) - 2, len(bones) - 1]
    if version == 1:
        gltf["extensions"] = {
            "VRMC_vrm": {"specVersion": "1.0", "humanoid": {"humanBones": {h: {"node": n} for h, n in human.items()}}},
            "VRMC_springBone": {"specVersion": "1.0",
                                "colliders": [{"node": 5, "shape": {"sphere": {"offset": [0, 0.05, 0], "radius": 0.09}}}],
                                "colliderGroups": [{"colliders": [0]}],
                                "springs": [{"name": "hair", "colliderGroups": [0], "joints": [
                                    {"node": n, "stiffness": 0.8, "gravityPower": 0.3, "gravityDir": [0, -1, 0],
                                     "dragForce": 0.4, "hitRadius": 0.02} for n in hair]}]}}
    else:
        # VRM 0.x avatars face -z: mirror x and z of every translation.
        for nd in nodes:
            if "translation" in nd:
                x, y, z = nd["translation"]
                nd["translation"] = [-x, y, -z]
        p = pos.copy(); p[:, 0] *= -1; p[:, 2] *= -1
        gltf["accessors"][a_pos]["min"] = p.min(0).tolist(); gltf["accessors"][a_pos]["max"] = p.max(0).tolist()
        blob = bytearray(blob)
        o = views[accs[a_pos]["bufferView"]]["byteOffset"]
        blob[o:o + p.nbytes] = p.tobytes()
        w2 = []
        for w in world:
            w2.append(np.array([-w[0], w[1], -w[2]]))
        ibm2 = np.stack([np.linalg.inv(np.block([[np.eye(3), w[:, None]], [np.zeros((1, 3)), 1]])).T.reshape(16)
                         for w in w2]).astype(np.float32)
        o = views[accs[a_ibm]["bufferView"]]["byteOffset"]
        blob[o:o + ibm2.nbytes] = ibm2.tobytes()
        blob = bytes(blob)
        gltf["extensions"] = {"VRM": {
            "humanoid": {"humanBones": [{"bone": h, "node": n} for h, n in human.items()]},
            "secondaryAnimation": {
                "boneGroups": [{"comment": "hair", "stiffiness": 0.8, "gravityPower": 0.3,
                                "gravityDir": {"x": 0, "y": -1, "z": 0}, "dragForce": 0.4, "hitRadius": 0.02,
                                "bones": [hair[0]], "colliderGroups": [0]}],
                "colliderGroups": [{"node": 5, "colliders": [{"offset": {"x": 0, "y": 0.05, "z": 0}, "radius": 0.09}]}]},
            "materialProperties": []}}
    js = json.dumps(gltf).encode()
    js += b" " * (-len(js) % 4)
    total = 12 + 8 + len(js) + 8 + len(blob)
    with open(path, "wb") as f:
        f.write(struct.pack("<III", 0x46546C67, 2, total))
        f.write(struct.pack("<II", len(js), 0x4E4F534A)); f.write(js)
        f.write(struct.pack("<II", len(blob), 0x004E4942)); f.write(blob)
    return path
