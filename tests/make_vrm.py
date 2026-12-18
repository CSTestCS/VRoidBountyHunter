"""Build a tiny synthetic VRM 1.0 avatar for tests (no real avatar needed)."""
import json
import struct

import numpy as np


def make_vrm(path, height=1.6, version=1):
    # nodes: 0 hips(y=0.8) -> 1 spine -> 2 head ; 2 -> 3 hair0 -> 4 hair1 ; 5 leftUpperArm off spine; 6 mesh
    hips_y = height * 0.5
    nodes = [
        {"name": "J_Hips", "translation": [0, hips_y, 0], "children": [1]},
        {"name": "J_Spine", "translation": [0, height * 0.2, 0], "children": [2, 5]},
        {"name": "J_Head", "translation": [0, height * 0.2, 0], "children": [3]},
        {"name": "J_Hair0", "translation": [0, 0.05, -0.08], "children": [4]},
        {"name": "J_Hair1", "translation": [0, -0.12, 0]},
        {"name": "J_LeftUpperArm", "translation": [0.2, height * 0.15, 0]},
        {"name": "Body", "mesh": 0, "skin": 0},
    ]
    pos = np.array([[0, 0, 0], [0.1, height, 0], [-0.1, height * 0.5, 0.05]], np.float32)
    ibm = np.tile(np.eye(4, dtype=np.float32).T.reshape(16), (3, 1))
    ibm[:, 13] = [-hips_y, -hips_y - height * 0.2, -hips_y - height * 0.4]
    blob = pos.tobytes() + ibm.tobytes()
    gltf = {
        "asset": {"version": "2.0"},
        "scene": 0, "scenes": [{"nodes": [0, 6]}],
        "nodes": nodes,
        "buffers": [{"byteLength": len(blob)}],
        "bufferViews": [{"buffer": 0, "byteOffset": 0, "byteLength": pos.nbytes},
                        {"buffer": 0, "byteOffset": pos.nbytes, "byteLength": ibm.nbytes}],
        "accessors": [
            {"bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3",
             "min": pos.min(0).tolist(), "max": pos.max(0).tolist()},
            {"bufferView": 1, "componentType": 5126, "count": 3, "type": "MAT4"},
        ],
        "meshes": [{"primitives": [{"attributes": {"POSITION": 0}}]}],
        "skins": [{"joints": [0, 1, 2], "inverseBindMatrices": 1}],
    }
    if version == 1:
        gltf["extensions"] = {
            "VRMC_vrm": {"specVersion": "1.0", "humanoid": {"humanBones": {
                "hips": {"node": 0}, "spine": {"node": 1}, "head": {"node": 2},
                "leftUpperArm": {"node": 5}}}},
            "VRMC_springBone": {
                "specVersion": "1.0",
                "colliders": [{"node": 2, "shape": {"sphere": {"offset": [0, 0.05, 0], "radius": 0.1}}}],
                "colliderGroups": [{"colliders": [0]}],
                "springs": [{"name": "hair", "colliderGroups": [0], "joints": [
                    {"node": 3, "stiffness": 1.0, "gravityPower": 0.5, "gravityDir": [0, -1, 0],
                     "dragForce": 0.4, "hitRadius": 0.02},
                    {"node": 4, "stiffness": 1.0, "gravityPower": 0.5, "gravityDir": [0, -1, 0],
                     "dragForce": 0.4, "hitRadius": 0.02}]}],
            },
        }
    else:
        gltf["extensions"] = {"VRM": {
            "humanoid": {"humanBones": [{"bone": "hips", "node": 0}, {"bone": "spine", "node": 1},
                                        {"bone": "head", "node": 2}, {"bone": "leftUpperArm", "node": 5}]},
            "secondaryAnimation": {
                "boneGroups": [{"comment": "hair", "stiffiness": 1.0, "gravityPower": 0.5,
                                "gravityDir": {"x": 0, "y": -1, "z": 0}, "dragForce": 0.4,
                                "hitRadius": 0.02, "bones": [3], "colliderGroups": [0]}],
                "colliderGroups": [{"node": 2, "colliders": [{"offset": {"x": 0, "y": 0.05, "z": 0}, "radius": 0.1}]}],
            }}}
    js = json.dumps(gltf).encode()
    js += b" " * (-len(js) % 4)
    total = 12 + 8 + len(js) + 8 + len(blob)
    with open(path, "wb") as f:
        f.write(struct.pack("<III", 0x46546C67, 2, total))
        f.write(struct.pack("<II", len(js), 0x4E4F534A)); f.write(js)
        f.write(struct.pack("<II", len(blob), 0x004E4942)); f.write(blob)
