import numpy as np
import pytest

from vroidbh.vrm import Vrm
from vroidbh.scale import rescale_vrm
from vroidbh.retarget import retarget
from vroidbh.springbone import bake
from vroidbh.skeleton import Bone, Skeleton, Animation, Track
from vroidbh.mathutil import qrot
from vroidbh.pipeline import prepare_avatar
from vroidbh.game.backend import get_backend, NoBackend
from tests.make_vrm import make_vrm


@pytest.mark.parametrize("version", [0, 1])
def test_load_reads_humanoid_and_springs(tmp_path, version):
    p = tmp_path / "a.vrm"; make_vrm(p, version=version)
    v = Vrm.load(p)
    assert v.humanoid["head"] == 2
    assert len(v.chains) == 1 and [j.node for j in v.chains[0].joints] == [3, 4]
    assert len(v.colliders) == 1
    assert v.height() == pytest.approx(1.6, abs=1e-5)


@pytest.mark.parametrize("version", [0, 1])
def test_rescale_hits_target_and_keeps_proportions(tmp_path, version):
    p = tmp_path / "a.vrm"; make_vrm(p, height=1.5, version=version)
    v = Vrm.load(p)
    sk0 = v.skeleton()
    ratio0 = np.linalg.norm(sk0.bones[1].t) / np.linalg.norm(sk0.bones[5].t)
    k = rescale_vrm(v, 1.83)
    assert k == pytest.approx(1.83 / 1.5)
    out = tmp_path / "b.vrm"; v.save(out)
    v2 = Vrm.load(out)
    assert v2.height() == pytest.approx(1.83, abs=1e-5)
    sk = v2.skeleton()
    assert np.linalg.norm(sk.bones[1].t) / np.linalg.norm(sk.bones[5].t) == pytest.approx(ratio0)
    assert v2.colliders[0].radius == pytest.approx(0.1 * k)
    assert v2.chains[0].joints[0].hit_radius == pytest.approx(0.02 * k)
    ibm = v2.read_accessor(1)
    assert ibm[0, 13] == pytest.approx(-0.75 * k, abs=1e-5)


def _game_skeleton():
    # Different proportions and bone names from the avatar.
    return Skeleton([
        Bone("pelvis", -1, np.array([0, 1.0, 0.0]), np.array([0, 0, 0, 1.0])),
        Bone("chest", 0, np.array([0, 0.4, 0.0]), np.array([0, 0, 0, 1.0])),
        Bone("skull", 1, np.array([0, 0.35, 0.0]), np.array([0, 0, 0, 1.0])),
        Bone("l_arm", 1, np.array([0.25, 0.3, 0.0]), np.array([0, 0, 0, 1.0])),
    ])


def test_retarget_keeps_avatar_bone_lengths_and_copies_rotation(tmp_path):
    p = tmp_path / "a.vrm"; make_vrm(p)
    v = Vrm.load(p)
    av = v.skeleton()
    src = _game_skeleton()
    n = 4
    ang = np.linspace(0, np.pi / 2, n)
    spine_rot = np.stack([[0, 0, np.sin(a / 2), np.cos(a / 2)] for a in ang])
    anim = Animation("walk", 30, n, {
        "chest": Track(spine_rot),
        "pelvis": Track(np.tile([0, 0, 0, 1.0], (n, 1)), np.array([[0, 1.0, z] for z in np.linspace(0, 1, n)])),
    })
    bmap = {"pelvis": "J_Hips", "chest": "J_Spine", "skull": "J_Head", "l_arm": "J_LeftUpperArm"}
    out = retarget(anim, src, av, bmap, "pelvis", "J_Hips")
    # rotation copied
    assert np.allclose(out.tracks["J_Spine"].rotations[-1], spine_rot[-1], atol=1e-6)
    # head stays at avatar's own spine length from the spine bone
    local = {av.index(k): (av.bones[av.index(k)].t, tr.rotations[-1]) for k, tr in out.tracks.items()}
    w = av.world_matrices(local)
    d = np.linalg.norm(w[2][:3, 3] - w[1][:3, 3])
    assert d == pytest.approx(np.linalg.norm(av.bones[2].t))
    # root motion scaled by hip-height ratio (0.8 / 1.0)
    assert out.tracks["J_Hips"].translations[-1][2] == pytest.approx(0.8)


def test_bake_moves_hair_against_motion(tmp_path):
    p = tmp_path / "a.vrm"; make_vrm(p)
    v = Vrm.load(p)
    av = v.skeleton()
    n = 30
    hips_t = np.array([[0, 0.8, f * 0.2] for f in range(n)])  # running forward 6 m/s
    anim = Animation("run", 30, n, {"J_Hips": Track(np.tile([0, 0, 0, 1.0], (n, 1)), hips_t)})
    bake(anim, v, av, warmup_loops=0)
    hair = anim.tracks["J_Hair0"].rotations
    assert hair.shape == (n, 4)
    assert np.all(np.isfinite(hair))
    rest = av.bones[3].r
    # hair swings away from rest once motion starts
    assert not np.allclose(hair[5], rest, atol=1e-3)
    # running toward +z: hair tip trails behind (-z)
    assert qrot(hair[15], av.bones[4].t)[2] < -0.005


def test_bake_still_character_hair_stays_at_rest(tmp_path):
    p = tmp_path / "a.vrm"; make_vrm(p)
    v = Vrm.load(p)
    av = v.skeleton()
    anim = Animation("idle", 30, 20, {"J_Hips": Track(np.tile([0, 0, 0, 1.0], (20, 1)))})
    bake(anim, v, av)
    assert np.allclose(qrot(anim.tracks["J_Hair0"].rotations[-1], av.bones[4].t), av.bones[4].t, atol=1e-4)


def test_prepare_cli_path(tmp_path):
    p = tmp_path / "a.vrm"; make_vrm(p, height=1.45)
    info = prepare_avatar(p, tmp_path / "out" / "a.vrm", 1.83)
    assert info["height_after_m"] == pytest.approx(1.83, abs=1e-4)
    assert info["spring_chains"] == 1


def test_install_refuses_without_backend(tmp_path):
    (tmp_path / "data.buny").write_bytes(b"\0" * 64)
    with pytest.raises(NoBackend):
        get_backend(tmp_path)
