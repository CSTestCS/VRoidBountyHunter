"""VRM spring-bone simulation, used to bake secondary motion into animations.

Follows the VRMC_springBone 1.0 algorithm (verlet tail, stiffness pulling back
toward the rest direction, gravity, drag, sphere/capsule collision, length
constraint). The engine can't run VRM physics itself, so the avatar's hair
and clothing motion is simulated against each retargeted animation (root
motion included) and written into the clip as ordinary bone keys.
"""
import numpy as np

from .mathutil import qmul, qinv, qnorm, qrot, qfrom_to, mat_to_quat


class _Joint:
    def __init__(self, idx, child_idx, spec):
        self.idx, self.child, self.spec = idx, child_idx, spec
        self.prev_tail = None
        self.cur_tail = None
        self.length = 0.0
        self.rest_dir_local = None  # tail direction in the bone's local frame at rest


def _closest_on_segment(p, a, b):
    ab = b - a
    d = float(np.dot(ab, ab))
    t = 0.0 if d == 0 else np.clip(np.dot(p - a, ab) / d, 0.0, 1.0)
    return a + ab * t


class SpringSimulator:
    def __init__(self, vrm, skeleton, substeps=1):
        self.vrm, self.sk, self.substeps = vrm, skeleton, substeps
        rest_w = skeleton.world_matrices()
        self.chains = []
        for ch in vrm.chains:
            joints = []
            for k, spec in enumerate(ch.joints):
                child = ch.joints[k + 1].node if k + 1 < len(ch.joints) else None
                j = _Joint(spec.node, child, spec)
                head = rest_w[spec.node][:3, 3]
                if child is not None:
                    tail_local = skeleton.bones[child].t * skeleton.bones[child].s
                else:
                    # Tip joint: VRM implementations extend 7 cm along the parent direction.
                    parent = skeleton.bones[spec.node].parent
                    d = head - rest_w[parent][:3, 3] if parent >= 0 else np.array([0, -1.0, 0])
                    n = np.linalg.norm(d)
                    world_tail = head + (d / n if n else np.array([0, -1.0, 0])) * 0.07
                    inv = np.linalg.inv(rest_w[spec.node])
                    tail_local = (inv @ np.append(world_tail, 1.0))[:3]
                j.rest_dir_local = tail_local
                j.length = float(np.linalg.norm(rest_w[spec.node][:3, :3] @ tail_local))
                joints.append(j)
            self.chains.append((ch, joints))
        self.chain_nodes = {j.idx for _, js in self.chains for j in js}

    def reset(self, world):
        for _, joints in self.chains:
            for j in joints:
                m = world[j.idx]
                tail = m[:3, :3] @ j.rest_dir_local + m[:3, 3]
                j.prev_tail = tail.copy(); j.cur_tail = tail.copy()

    def _colliders(self, world, group_ids):
        out = []
        for g in group_ids:
            for ci in self.vrm.collider_groups[g]:
                c = self.vrm.colliders[ci]
                m = world[c.node]
                a = (m @ np.append(c.offset, 1.0))[:3]
                b = (m @ np.append(c.tail, 1.0))[:3] if c.tail is not None else None
                scale = float(np.linalg.norm(m[:3, 0]))
                out.append((a, b, c.radius * scale))
        return out

    def step(self, local, dt):
        """Advance physics one frame.

        local: {bone index: (t, r)} animated local transforms for this frame
        (spring joints are overwritten). Returns {bone index: r} for spring joints.
        """
        result = {}
        h = dt / self.substeps
        for _ in range(self.substeps):
            result = {}
            for ch, joints in self.chains:
                for j in joints:
                    world = self.sk.world_matrices({**local, **{k: (self.sk.bones[k].t, v) for k, v in result.items()}})
                    m = world[j.idx]
                    head = m[:3, 3]
                    b = self.sk.bones[j.idx]
                    parent_w = world[b.parent] if b.parent >= 0 else np.eye(4)
                    parent_q = mat_to_quat(parent_w)
                    rest_world_q = qmul(parent_q, b.r)
                    s = j.spec
                    inertia = (j.cur_tail - j.prev_tail) * (1.0 - s.drag)
                    stiff = qrot(rest_world_q, j.rest_dir_local / (np.linalg.norm(j.rest_dir_local) or 1)) * s.stiffness * h
                    grav = np.asarray(s.gravity_dir, float) * s.gravity_power * h
                    nxt = j.cur_tail + inertia + stiff + grav
                    d = nxt - head
                    nxt = head + d / (np.linalg.norm(d) or 1) * j.length
                    for a, bpt, r in self._colliders(world, ch.collider_groups):
                        c = a if bpt is None else _closest_on_segment(nxt, a, bpt)
                        diff = nxt - c
                        dist = np.linalg.norm(diff)
                        lim = r + s.hit_radius
                        if 0 < dist < lim:
                            nxt = c + diff / dist * lim
                            d = nxt - head
                            nxt = head + d / (np.linalg.norm(d) or 1) * j.length
                    j.prev_tail, j.cur_tail = j.cur_tail, nxt
                    rest_dir_world = qrot(rest_world_q, j.rest_dir_local)
                    turn = qfrom_to(rest_dir_world, nxt - head)
                    world_q = qmul(turn, rest_world_q)
                    result[j.idx] = qnorm(qmul(qinv(parent_q), world_q))
        return result


def bake(anim, vrm, skeleton, warmup_loops=1, substeps=2):
    """Add spring-bone keys to `anim` (already on the avatar skeleton).

    The clip is run `warmup_loops` times first so looping clips start with
    hair already in motion instead of snapping out of the rest pose.
    """
    sim = SpringSimulator(vrm, skeleton, substeps)
    if not sim.chains:
        return anim
    dt = 1.0 / anim.fps

    def local_at(f):
        loc = {}
        for i, b in enumerate(skeleton.bones):
            tr = anim.tracks.get(b.name)
            r = tr.rotations[f] if tr is not None else b.r
            t = tr.translations[f] if tr is not None and tr.translations is not None else b.t
            loc[i] = (t, r)
        return loc

    sim.reset(skeleton.world_matrices(local_at(0)))
    for _ in range(warmup_loops):
        for f in range(anim.frames):
            sim.step(local_at(f), dt)

    from .skeleton import Track
    keys = {i: np.empty((anim.frames, 4)) for i in sim.chain_nodes}
    for f in range(anim.frames):
        res = sim.step(local_at(f), dt)
        for i, q in res.items():
            keys[i][f] = q
    for i, rots in keys.items():
        name = skeleton.bones[i].name
        old = anim.tracks.get(name)
        anim.tracks[name] = Track(rots, old.translations if old is not None else None)
    return anim
