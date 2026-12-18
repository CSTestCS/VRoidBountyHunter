"""Retarget the game character's animations onto the avatar without
changing the avatar's proportions.

Only rotations are transferred, as world-space rotation deltas from each
skeleton's own rest pose. Bone lengths come from the avatar, so arms, legs
and head keep the avatar's shape. The hips translation is the only position
copied, scaled by the ratio of hip heights so feet stay on the ground and
stride length matches the avatar's legs.
"""
import numpy as np

from .mathutil import qmul, qinv, qnorm, mat_to_quat
from .skeleton import Animation, Track


def _world_rest_rotations(sk):
    return [mat_to_quat(m) for m in sk.world_matrices()]


def _hips_height(sk, hips):
    return float(sk.world_matrices()[hips][1, 3])


def retarget(anim, src_sk, dst_sk, bone_map, src_hips=None, dst_hips=None):
    """Return `anim` (on src_sk) re-expressed as local rotations on dst_sk.

    bone_map: source bone name -> destination bone name.
    src_hips / dst_hips: names of the root-motion bones; their translation is
    copied, scaled by the hip-height ratio.
    """
    pairs = []
    for s_name, d_name in bone_map.items():
        si, di = src_sk.find(s_name), dst_sk.find(d_name)
        if si is not None and di is not None:
            pairs.append((si, di))
    if not pairs:
        raise ValueError("bone map matched no bones in both skeletons")
    mapped_dst = {di: si for si, di in pairs}

    src_rest_w = _world_rest_rotations(src_sk)
    dst_rest_w = _world_rest_rotations(dst_sk)
    order = dst_sk._order()

    rots = {b.name: np.empty((anim.frames, 4)) for b in dst_sk.bones}
    for f in range(anim.frames):
        src_local = {}
        for i, b in enumerate(src_sk.bones):
            tr = anim.tracks.get(b.name)
            r = tr.rotations[f] if tr is not None else b.r
            t = tr.translations[f] if tr is not None and tr.translations is not None else b.t
            src_local[i] = (t, r)
        src_wq = [mat_to_quat(m) for m in src_sk.world_matrices(src_local)]

        dst_wq = [None] * len(dst_sk.bones)
        for di in order:
            b = dst_sk.bones[di]
            parent_w = dst_wq[b.parent] if b.parent >= 0 else np.array([0.0, 0.0, 0.0, 1.0])
            if di in mapped_dst:
                si = mapped_dst[di]
                # How far the source bone turned in world space, applied on the
                # destination bone's own rest orientation.
                w = qnorm(qmul(qmul(src_wq[si], qinv(src_rest_w[si])), dst_rest_w[di]))
                local = qnorm(qmul(qinv(parent_w), w))
            else:
                # Unmapped bones (hair, skirt, accessories) keep their rest
                # pose here; spring physics moves them afterwards.
                local = b.r
                w = qnorm(qmul(parent_w, local))
            dst_wq[di] = w
            rots[b.name][f] = local

    tracks = {name: Track(r) for name, r in rots.items()}

    if src_hips and dst_hips:
        si, di = src_sk.index(src_hips), dst_sk.index(dst_hips)
        sh, dh = _hips_height(src_sk, si), _hips_height(dst_sk, di)
        k = dh / sh if sh else 1.0
        tr = anim.tracks.get(src_hips)
        if tr is not None and tr.translations is not None:
            tracks[dst_hips].translations = dst_sk.bones[di].t + (tr.translations - src_sk.bones[si].t) * k
    return Animation(anim.name, anim.fps, anim.frames, tracks)
