"""Bake the avatar's spring-bone physics into one of the game's clips.

The game can't simulate VRM spring bones, so for every clip the avatar's
skeleton is posed frame by frame from the clip's own keys and the VRM
spring algorithm (verlet tail, stiffness toward the rest direction,
gravity, drag, sphere/capsule colliders, fixed length) is run on the hair
and clothing chains. The result becomes ordinary rotation keys for the
extra bones. Joints at the same depth in different chains don't depend on
each other, so they are solved together.
"""
import math

import numpy as np

FPS = 30.0
SUBSTEPS = 2
SETTLE_SECONDS = 1.0


def quat_to_mat(q):
    q = np.asarray(q, np.float64)
    q = q / np.linalg.norm(q, axis=-1, keepdims=True)
    x, y, z, w = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    m = np.empty(q.shape[:-1] + (3, 3))
    m[..., 0, 0] = 1 - 2 * (y * y + z * z); m[..., 0, 1] = 2 * (x * y - z * w); m[..., 0, 2] = 2 * (x * z + y * w)
    m[..., 1, 0] = 2 * (x * y + z * w); m[..., 1, 1] = 1 - 2 * (x * x + z * z); m[..., 1, 2] = 2 * (y * z - x * w)
    m[..., 2, 0] = 2 * (x * z - y * w); m[..., 2, 1] = 2 * (y * z + x * w); m[..., 2, 2] = 1 - 2 * (x * x + y * y)
    return m


def mat_to_quat(m):
    m = np.asarray(m, np.float64)
    shape = m.shape[:-2]
    m = m.reshape(-1, 3, 3)
    q = np.empty((len(m), 4))
    tr = m[:, 0, 0] + m[:, 1, 1] + m[:, 2, 2]
    for i in range(len(m)):
        r = m[i]
        if tr[i] > 0:
            s = math.sqrt(tr[i] + 1.0) * 2
            q[i] = [(r[2, 1] - r[1, 2]) / s, (r[0, 2] - r[2, 0]) / s, (r[1, 0] - r[0, 1]) / s, 0.25 * s]
        elif r[0, 0] > r[1, 1] and r[0, 0] > r[2, 2]:
            s = math.sqrt(max(1e-12, 1.0 + r[0, 0] - r[1, 1] - r[2, 2])) * 2
            q[i] = [0.25 * s, (r[0, 1] + r[1, 0]) / s, (r[0, 2] + r[2, 0]) / s, (r[2, 1] - r[1, 2]) / s]
        elif r[1, 1] > r[2, 2]:
            s = math.sqrt(max(1e-12, 1.0 + r[1, 1] - r[0, 0] - r[2, 2])) * 2
            q[i] = [(r[0, 1] + r[1, 0]) / s, 0.25 * s, (r[1, 2] + r[2, 1]) / s, (r[0, 2] - r[2, 0]) / s]
        else:
            s = math.sqrt(max(1e-12, 1.0 + r[2, 2] - r[0, 0] - r[1, 1])) * 2
            q[i] = [(r[0, 2] + r[2, 0]) / s, (r[1, 2] + r[2, 1]) / s, 0.25 * s, (r[1, 0] - r[0, 1]) / s]
    q /= np.linalg.norm(q, axis=1, keepdims=True)
    return q.reshape(shape + (4,))


def _from_to(a, b):
    """Batched rotation matrices taking unit vectors a onto unit vectors b."""
    v = np.cross(a, b)
    c = np.einsum("ij,ij->i", a, b)
    k = np.zeros((len(a), 3, 3))
    k[:, 0, 1], k[:, 0, 2], k[:, 1, 2] = -v[:, 2], v[:, 1], -v[:, 0]
    k[:, 1, 0], k[:, 2, 0], k[:, 2, 1] = v[:, 2], -v[:, 1], v[:, 0]
    f = np.where(c > -0.9999, 1.0 / np.maximum(1.0 + c, 1e-4), 0.0)
    return np.eye(3)[None] + k + (k @ k) * f[:, None, None]


def _unit(v):
    n = np.linalg.norm(v, axis=-1, keepdims=True)
    return v / np.maximum(n, 1e-9)


class Baker:
    def __init__(self, model, rig, n_base):
        self.bones = model.bones
        self.n_base = n_base
        self.rig = rig
        self.parent = np.array([b.parent for b in model.bones])
        self.bind_t = np.array([b.local[:3, 3] for b in model.bones])
        self.bind_r = np.array([b.local[:3, :3] for b in model.bones])
        self.index = {b.name: i for i, b in enumerate(model.bones)}
        J = rig.joints
        self.jbone = np.array([j["bone"] for j in J], int)
        self.jpar = self.parent[self.jbone]
        self.tail = np.array([j["tail"] for j in J]).reshape(-1, 3)
        self.tail_dir = _unit(self.tail)
        self.length = np.array([j["length"] for j in J])
        self.stiff = np.array([j["stiffness"] for j in J])
        self.grav = np.array([j["gravity"] for j in J]).reshape(-1, 3)
        self.drag = np.array([j["drag"] for j in J])
        self.hit = np.array([j["hit_radius"] for j in J])
        C = rig.colliders
        self.cbone = np.array([c["bone"] for c in C], int)
        self.coff = np.array([c["offset"] for c in C]).reshape(-1, 3)
        self.ctail = np.array([c["tail"] if c["tail"] is not None else c["offset"] for c in C]).reshape(-1, 3)
        self.ccap = np.array([c["tail"] is not None for c in C], bool)
        self.crad = np.array([c["radius"] for c in C])
        self.mask = np.zeros((len(J), len(C)), bool)
        for k, j in enumerate(J):
            self.mask[k, j["colliders"]] = True
        # Solve order: by depth below the animated skeleton.
        slot = {b: k for k, b in enumerate(self.jbone)}
        depth = np.zeros(len(J), int)
        for k, b in enumerate(self.jbone):
            d, p = 0, self.parent[b]
            while p in slot:
                d += 1
                p = self.parent[p]
            depth[k] = d
        self.levels = [np.nonzero(depth == d)[0] for d in range(depth.max() + 1)] if len(J) else []

    # ---- animated base skeleton ---------------------------------------------
    def base_pose(self, clip, times, scale):
        """World rotations (F, B, 3, 3) and positions (F, B, 3) of the base bones."""
        from .sbh_anim import AnimFormatError
        F, B = len(times), self.n_base
        lr = np.repeat(self.bind_r[None, :B], F, 0)
        lt = np.repeat(self.bind_t[None, :B], F, 0)
        for t in clip.tracks:
            i = self.index.get(t.bone)
            if i is None or i >= B or t.keys == 0:
                continue
            try:
                v = clip.sample(t, times)
            except AnimFormatError:
                continue
            if t.is_rotation:
                lr[:, i] = quat_to_mat(v)
            elif t.is_translation:
                lt[:, i] = v * scale.get(t.bone, 1.0)
        wr = np.empty_like(lr)
        wp = np.empty_like(lt)
        for i in range(B):
            p = self.parent[i]
            if p < 0:
                wr[:, i], wp[:, i] = lr[:, i], lt[:, i]
            else:
                wr[:, i] = wr[:, p] @ lr[:, i]
                wp[:, i] = np.einsum("fij,fj->fi", wr[:, p], lt[:, i]) + wp[:, p]
        return wr, wp

    # ---- spring solve -----------------------------------------------------------
    def bake(self, clip, scale, fps=FPS):
        """{bone name: (frames, 4) local rotations} for the spring bones."""
        if not len(self.jbone):
            return {}
        n = int(math.floor(clip.duration * fps + 1e-6)) + 1
        times = np.minimum(np.arange(n) / fps, clip.duration)
        wr, wp = self.base_pose(clip, times, scale)
        S = len(self.bones) - self.n_base
        sr = np.zeros((S, 3, 3)); sp = np.zeros((S, 3))
        J = len(self.jbone)
        cur = np.zeros((J, 3)); prev = np.zeros((J, 3))
        local = np.zeros((n, J, 3, 3))
        dt = 1.0 / fps
        h = dt / SUBSTEPS

        def all_rot_pos(f):
            return (np.concatenate([wr[f], sr]), np.concatenate([wp[f], sp]))

        def step(f, record, init=False):
            nonlocal cur, prev
            for _ in range(1 if init else SUBSTEPS):
                for lv in self.levels:
                    R, P = all_rot_pos(f)
                    par = self.jpar[lv]
                    prot, ppos = R[par], P[par]
                    head = np.einsum("jik,jk->ji", prot, self.bind_t[self.jbone[lv]]) + ppos
                    rest_dir = np.einsum("jik,jk->ji", prot, self.tail_dir[lv])
                    ln = self.length[lv][:, None]
                    if init:
                        nxt = head + rest_dir * ln
                        cur[lv] = nxt; prev[lv] = nxt
                    else:
                        c, p0 = cur[lv], prev[lv]
                        nxt = (c + (c - p0) * (1.0 - self.drag[lv])[:, None]
                               + rest_dir * (self.stiff[lv] * h)[:, None] + self.grav[lv] * h)
                        nxt = head + _unit(nxt - head) * ln
                        if len(self.cbone):
                            nxt = self._collide(lv, nxt, head, ln, R, P)
                        prev[lv] = c
                        cur[lv] = nxt
                    turn = _from_to(_unit(rest_dir), _unit(nxt - head))
                    world = turn @ prot
                    sidx = self.jbone[lv] - self.n_base
                    sr[sidx] = world
                    sp[sidx] = head
                    if record:
                        local[f, lv] = np.transpose(prot, (0, 2, 1)) @ world

        step(0, False, init=True)
        for _ in range(int(SETTLE_SECONDS * fps)):
            step(0, False)
        for f in range(n):
            step(f, True)
        q = mat_to_quat(local.reshape(-1, 3, 3)).reshape(n, J, 4)
        for k in range(1, n):  # keep neighbouring keys in the same hemisphere
            flip = np.einsum("jc,jc->j", q[k], q[k - 1]) < 0
            q[k, flip] *= -1
        return {self.bones[b].name: q[:, k] for k, b in enumerate(self.jbone)}

    def _collide(self, lv, nxt, head, ln, R, P):
        ca = np.einsum("cik,ck->ci", R[self.cbone], self.coff) + P[self.cbone]
        cb = np.einsum("cik,ck->ci", R[self.cbone], self.ctail) + P[self.cbone]
        scale = 1.0
        for c in range(len(self.cbone)):
            on = self.mask[lv, c]
            if not on.any():
                continue
            if self.ccap[c]:
                ab = cb[c] - ca[c]
                d = float(ab @ ab)
                t = np.clip(((nxt - ca[c]) @ ab) / d, 0, 1) if d > 0 else np.zeros(len(nxt))
                centre = ca[c] + t[:, None] * ab
            else:
                centre = np.repeat(ca[c][None], len(nxt), 0)
            diff = nxt - centre
            dist = np.linalg.norm(diff, axis=1)
            lim = self.crad[c] * scale + self.hit[lv]
            hit = on & (dist < lim) & (dist > 0)
            if hit.any():
                pushed = centre[hit] + diff[hit] / dist[hit, None] * lim[hit, None]
                nxt[hit] = head[hit] + _unit(pushed - head[hit]) * ln[hit]
        return nxt
