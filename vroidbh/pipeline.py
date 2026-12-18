"""Avatar preparation: scale to the target height, then (when the game side is
available) retarget each player animation and bake spring physics into it."""
import json
from pathlib import Path

from .vrm import Vrm
from .scale import rescale_vrm
from .retarget import retarget
from .springbone import bake


def load_profile(path):
    with open(path) as f:
        return json.load(f)


def prepare_avatar(vrm_path, out_path, height_m):
    vrm = Vrm.load(vrm_path)
    before = vrm.height()
    k = rescale_vrm(vrm, height_m)
    after = vrm.height()
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    vrm.save(out_path)
    return {
        "vrm_version": "1.0" if vrm.version == 1 else "0.x",
        "height_before_m": round(before, 4),
        "height_after_m": round(after, 4),
        "scale": round(k, 6),
        "humanoid_bones": len(vrm.humanoid),
        "spring_chains": len(vrm.chains),
        "spring_joints": sum(len(c.joints) for c in vrm.chains),
        "colliders": len(vrm.colliders),
    }


def build_animations(vrm, game_skeleton, game_anims, profile):
    """Retarget every game animation onto the avatar and bake its physics.

    profile["game_bones"] maps VRM humanoid names (hips, spine, leftUpperArm...)
    to the game's bone names.
    """
    avatar_sk = vrm.skeleton()
    human = vrm.humanoid_names()
    bone_map = {g: human[h] for h, g in profile["game_bones"].items() if h in human}
    src_hips = profile["game_bones"].get("hips")
    out = []
    for anim in game_anims:
        a = retarget(anim, game_skeleton, avatar_sk, bone_map, src_hips, human.get("hips"))
        out.append(bake(a, vrm, avatar_sk))
    return out
