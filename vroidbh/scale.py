"""Uniformly rescale a VRM so it stands at a target height.

The scale is baked into the file instead of set on a root node: a root scale
breaks skinning in some engines and would also scale the animation's root
motion. Proportions don't change because every length is multiplied by the
same factor.
"""
import numpy as np


def rescale_vrm(vrm, target_height):
    current = vrm.height()
    if current <= 0:
        raise ValueError("could not measure avatar height")
    k = float(target_height) / current
    g = vrm.gltf

    for n in g["nodes"]:
        if "translation" in n:
            n["translation"] = [v * k for v in n["translation"]]

    done = set()
    for mesh in g.get("meshes", []):
        for prim in mesh["primitives"]:
            accs = [prim["attributes"]["POSITION"]]
            accs += [t["POSITION"] for t in prim.get("targets", []) if "POSITION" in t]
            for a in accs:
                if a not in done:
                    done.add(a)
                    vrm.write_accessor(a, vrm.read_accessor(a) * k)

    for skin in g.get("skins", []):
        a = skin.get("inverseBindMatrices")
        if a is not None and a not in done:
            done.add(a)
            m = vrm.read_accessor(a).astype(float).copy()  # column-major 4x4
            m[:, 12:15] *= k
            vrm.write_accessor(a, m)

    ext = g["extensions"]
    if vrm.version == 1:
        sb = ext.get("VRMC_springBone", {})
        for c in sb.get("colliders", []):
            s = c["shape"].get("sphere") or c["shape"].get("capsule")
            for key in ("offset", "tail"):
                if key in s:
                    s[key] = [v * k for v in s[key]]
            s["radius"] = s.get("radius", 0) * k
        for spring in sb.get("springs", []):
            for j in spring["joints"]:
                j["hitRadius"] = j.get("hitRadius", 0) * k
        # Look-at offsets and first-person offsets are lengths too.
        la = ext["VRMC_vrm"].get("lookAt", {})
        if "offsetFromHeadBone" in la:
            la["offsetFromHeadBone"] = [v * k for v in la["offsetFromHeadBone"]]
    else:
        sa = ext["VRM"].get("secondaryAnimation", {})
        for grp in sa.get("colliderGroups", []):
            for c in grp.get("colliders", []):
                c["offset"] = {a: v * k for a, v in c["offset"].items()}
                c["radius"] = c.get("radius", 0) * k
        for b in sa.get("boneGroups", []):
            b["hitRadius"] = b.get("hitRadius", 0) * k
        fp = ext["VRM"].get("firstPerson", {})
        if "firstPersonBoneOffset" in fp:
            fp["firstPersonBoneOffset"] = {a: v * k for a, v in fp["firstPersonBoneOffset"].items()}

    # Spring dynamics (stiffness, drag, gravity power) are per-length-normalised
    # in the VRM spec, so they stay as they are: hair keeps the same motion.
    vrm.chains, vrm.colliders, vrm.collider_groups = vrm._read_springs()
    return k
