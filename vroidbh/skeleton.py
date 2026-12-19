"""Format-neutral skeleton and animation containers.

The VRM loader fills these from the avatar, and the game readers fill them from
the player's installed game files. Retargeting, scaling and physics baking work
only on these types, so they don't depend on either file format.
"""
from dataclasses import dataclass, field
import numpy as np

from .mathutil import trs_matrix


@dataclass
class Bone:
    name: str
    parent: int  # -1 for a root
    t: np.ndarray  # rest local translation
    r: np.ndarray  # rest local rotation (x, y, z, w)
    s: np.ndarray = field(default_factory=lambda: np.ones(3))


@dataclass
class Skeleton:
    bones: list

    def index(self, name):
        for i, b in enumerate(self.bones):
            if b.name == name:
                return i
        raise KeyError(name)

    def find(self, name):
        try:
            return self.index(name)
        except KeyError:
            return None

    def children(self, i):
        return [j for j, b in enumerate(self.bones) if b.parent == i]

    def world_matrices(self, local=None):
        """World matrices in rest pose, or for per-bone (t, r) overrides in `local`."""
        out = [None] * len(self.bones)
        for i in self._order():
            b = self.bones[i]
            t, r = (b.t, b.r) if local is None or i not in local else local[i]
            m = trs_matrix(t, r, b.s)
            out[i] = m if b.parent < 0 else out[b.parent] @ m
        return out

    def _order(self):
        done, order = set(), []
        while len(order) < len(self.bones):
            progressed = False
            for i, b in enumerate(self.bones):
                if i not in done and (b.parent < 0 or b.parent in done):
                    done.add(i); order.append(i); progressed = True
            if not progressed:
                raise ValueError("skeleton has a parent cycle")
        return order


@dataclass
class Track:
    """Sampled local transforms of one bone; rotations required, translations optional."""
    rotations: np.ndarray  # (frames, 4)
    translations: np.ndarray = None  # (frames, 3) or None


@dataclass
class Animation:
    name: str
    fps: float
    frames: int
    tracks: dict  # bone name -> Track
