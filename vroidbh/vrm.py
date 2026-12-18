"""Reader/writer for VRM avatars (glTF 2.0 binary with VRM 0.x or VRMC_vrm 1.0)."""
import json
import struct
from dataclasses import dataclass, field

import numpy as np

from .skeleton import Bone, Skeleton

GLB_MAGIC = 0x46546C67
CHUNK_JSON = 0x4E4F534A
CHUNK_BIN = 0x004E4942

_COMPONENTS = {5120: np.int8, 5121: np.uint8, 5122: np.int16, 5123: np.uint16,
               5125: np.uint32, 5126: np.float32}
_TYPE_SIZE = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT4": 16}


@dataclass
class SpringJoint:
    node: int
    stiffness: float = 1.0
    gravity_power: float = 0.0
    gravity_dir: tuple = (0.0, -1.0, 0.0)
    drag: float = 0.4
    hit_radius: float = 0.02


@dataclass
class SpringCollider:
    node: int
    offset: tuple
    radius: float
    tail: tuple = None  # capsule end (VRM 1.0), else sphere


@dataclass
class SpringChain:
    name: str
    joints: list  # SpringJoint, root to tip
    collider_groups: list = field(default_factory=list)  # indices into Vrm.collider_groups


class Vrm:
    def __init__(self, gltf, binary):
        self.gltf = gltf
        self.bin = bytearray(binary or b"")
        ext = gltf.get("extensions", {})
        if "VRMC_vrm" in ext:
            self.version = 1
        elif "VRM" in ext:
            self.version = 0
        else:
            raise ValueError("not a VRM file: no VRM or VRMC_vrm extension")
        self.humanoid = self._read_humanoid()
        self.chains, self.colliders, self.collider_groups = self._read_springs()

    # ---- loading -------------------------------------------------------
    @classmethod
    def load(cls, path):
        with open(path, "rb") as f:
            data = f.read()
        magic, version, length = struct.unpack_from("<III", data, 0)
        if magic != GLB_MAGIC or version != 2:
            raise ValueError(f"{path}: not a glTF 2.0 binary")
        off, gltf, binary = 12, None, None
        while off < length:
            clen, ctype = struct.unpack_from("<II", data, off)
            chunk = data[off + 8: off + 8 + clen]
            if ctype == CHUNK_JSON:
                gltf = json.loads(chunk.decode("utf-8"))
            elif ctype == CHUNK_BIN and binary is None:
                binary = chunk
            off += 8 + clen
        if gltf is None:
            raise ValueError(f"{path}: no JSON chunk")
        return cls(gltf, binary)

    def save(self, path):
        js = json.dumps(self.gltf, separators=(",", ":")).encode("utf-8")
        js += b" " * (-len(js) % 4)
        bn = bytes(self.bin) + b"\0" * (-len(self.bin) % 4)
        if self.gltf.get("buffers"):
            self.gltf["buffers"][0]["byteLength"] = len(self.bin)
            js = json.dumps(self.gltf, separators=(",", ":")).encode("utf-8")
            js += b" " * (-len(js) % 4)
        total = 12 + 8 + len(js) + (8 + len(bn) if bn else 0)
        with open(path, "wb") as f:
            f.write(struct.pack("<III", GLB_MAGIC, 2, total))
            f.write(struct.pack("<II", len(js), CHUNK_JSON)); f.write(js)
            if bn:
                f.write(struct.pack("<II", len(bn), CHUNK_BIN)); f.write(bn)

    # ---- accessors -----------------------------------------------------
    def _accessor_view(self, idx):
        acc = self.gltf["accessors"][idx]
        if "bufferView" not in acc:
            raise ValueError(f"accessor {idx} is sparse or empty; not supported")
        view = self.gltf["bufferViews"][acc["bufferView"]]
        if view.get("buffer", 0) != 0:
            raise ValueError("only single-buffer GLB files are supported")
        dtype = np.dtype(_COMPONENTS[acc["componentType"]])
        ncomp = _TYPE_SIZE[acc["type"]]
        start = view.get("byteOffset", 0) + acc.get("byteOffset", 0)
        stride = view.get("byteStride") or dtype.itemsize * ncomp
        return acc, dtype, ncomp, start, stride

    def read_accessor(self, idx):
        acc, dtype, ncomp, start, stride = self._accessor_view(idx)
        out = np.empty((acc["count"], ncomp), dtype=dtype)
        for i in range(acc["count"]):
            out[i] = np.frombuffer(self.bin, dtype, ncomp, start + i * stride)
        return out

    def write_accessor(self, idx, values):
        acc, dtype, ncomp, start, stride = self._accessor_view(idx)
        values = np.asarray(values, dtype=dtype).reshape(acc["count"], ncomp)
        for i in range(acc["count"]):
            o = start + i * stride
            self.bin[o:o + dtype.itemsize * ncomp] = values[i].tobytes()
        if "min" in acc:
            acc["min"] = values.min(axis=0).astype(float).tolist()
            acc["max"] = values.max(axis=0).astype(float).tolist()

    # ---- humanoid ------------------------------------------------------
    def _read_humanoid(self):
        ext = self.gltf["extensions"]
        if self.version == 1:
            bones = ext["VRMC_vrm"]["humanoid"]["humanBones"]
            return {name: b["node"] for name, b in bones.items()}
        return {b["bone"]: b["node"] for b in ext["VRM"]["humanoid"]["humanBones"]
                if b.get("node", -1) >= 0}

    def skeleton(self):
        """All glTF nodes as a skeleton (bone names are node names, made unique)."""
        nodes = self.gltf["nodes"]
        parent = [-1] * len(nodes)
        for i, n in enumerate(nodes):
            for c in n.get("children", []):
                parent[c] = i
        bones, seen = [], set()
        for i, n in enumerate(nodes):
            if "matrix" in n:
                raise ValueError(f"node {i} uses a matrix; VRM nodes must use TRS")
            name = n.get("name") or f"node{i}"
            if name in seen:
                name = f"{name}#{i}"
            seen.add(name)
            bones.append(Bone(name, parent[i],
                              np.array(n.get("translation", [0, 0, 0]), float),
                              np.array(n.get("rotation", [0, 0, 0, 1]), float),
                              np.array(n.get("scale", [1, 1, 1]), float)))
        return Skeleton(bones)

    def humanoid_names(self):
        """VRM humanoid bone name -> skeleton bone name."""
        sk = self.skeleton()
        return {h: sk.bones[n].name for h, n in self.humanoid.items()}

    # ---- spring bones --------------------------------------------------
    def _read_springs(self):
        ext = self.gltf["extensions"]
        chains, colliders, groups = [], [], []
        if self.version == 1:
            sb = self.gltf.get("extensions", {}).get("VRMC_springBone")
            if not sb:
                return chains, colliders, groups
            for c in sb.get("colliders", []):
                shape = c["shape"]
                if "sphere" in shape:
                    s = shape["sphere"]
                    colliders.append(SpringCollider(c["node"], tuple(s.get("offset", [0, 0, 0])), s.get("radius", 0)))
                else:
                    s = shape["capsule"]
                    colliders.append(SpringCollider(c["node"], tuple(s.get("offset", [0, 0, 0])), s.get("radius", 0),
                                                    tuple(s.get("tail", [0, 0, 0]))))
            groups = [list(g.get("colliders", [])) for g in sb.get("colliderGroups", [])]
            for k, s in enumerate(sb.get("springs", [])):
                joints = [SpringJoint(j["node"], j.get("stiffness", 1.0), j.get("gravityPower", 0.0),
                                      tuple(j.get("gravityDir", [0, -1, 0])), j.get("dragForce", 0.5),
                                      j.get("hitRadius", 0.0)) for j in s["joints"]]
                chains.append(SpringChain(s.get("name", f"spring{k}"), joints, list(s.get("colliderGroups", []))))
            return chains, colliders, groups

        sa = ext["VRM"].get("secondaryAnimation", {})
        for g in sa.get("colliderGroups", []):
            ids = []
            for c in g.get("colliders", []):
                o = c.get("offset", {"x": 0, "y": 0, "z": 0})
                # VRM 0.x stores offsets in a Unity-style left-handed space: flip x.
                ids.append(len(colliders))
                colliders.append(SpringCollider(g["node"], (-o["x"], o["y"], o["z"]), c.get("radius", 0)))
            groups.append(ids)
        nodes = self.gltf["nodes"]
        for k, b in enumerate(sa.get("boneGroups", [])):
            gd = b.get("gravityDir", {"x": 0, "y": -1, "z": 0})
            for root in b.get("bones", []):
                # A 0.x group names chain roots; each walks down every descendant.
                stack = [root]
                while stack:
                    n = stack.pop()
                    path = [n]
                    while len(nodes[path[-1]].get("children", [])) == 1:
                        path.append(nodes[path[-1]]["children"][0])
                    joints = [SpringJoint(p, b.get("stiffiness", 1.0), b.get("gravityPower", 0.0),
                                          (-gd["x"], gd["y"], gd["z"]), b.get("dragForce", 0.4),
                                          b.get("hitRadius", 0.02)) for p in path]
                    chains.append(SpringChain(b.get("comment") or f"group{k}", joints,
                                              list(b.get("colliderGroups", []))))
                    stack.extend(nodes[path[-1]].get("children", []))
        return chains, colliders, groups

    # ---- measurements --------------------------------------------------
    def height(self):
        """Standing height: lowest to highest skinned vertex in rest pose, Y axis.

        Uses the bind pose (inverse bind matrices) so hair and ahoge count,
        which matches how tall the avatar looks in VRoid Studio.
        """
        ymin, ymax = np.inf, -np.inf
        world = self.skeleton().world_matrices()
        for mi, mesh in enumerate(self.gltf.get("meshes", [])):
            nodes = [i for i, n in enumerate(self.gltf["nodes"]) if n.get("mesh") == mi]
            for prim in mesh["primitives"]:
                pos = self.read_accessor(prim["attributes"]["POSITION"]).astype(float)
                for ni in nodes:
                    m = world[ni]
                    p = pos @ m[:3, :3].T + m[:3, 3]
                    ymin, ymax = min(ymin, p[:, 1].min()), max(ymax, p[:, 1].max())
        if ymin == np.inf:
            # No meshes: fall back to the humanoid head bone plus a typical head half-height.
            head = world[self.humanoid["head"]][1, 3]
            return float(head * 1.08)
        return float(ymax - ymin)
