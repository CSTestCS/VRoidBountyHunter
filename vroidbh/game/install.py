"""Put a converted avatar into the game, and take it out again.

Nothing is rewritten in place. New file data is appended to the end of
data.buny / data_1.buny and the replaced files' 40-byte records are pointed
at it (the game reads every file at the offset its record gives). Names and
the lookup table don't change. A manifest next to the archives keeps the
original records and archive sizes, so restoring puts those records back and
cuts the archives to their original length: byte-for-byte the shipped files.

Every step that could fail happens before the first byte is written:
reading Jango's files, checking the model writer reproduces them exactly,
converting the avatar and baking every clip.
"""
import dataclasses
import json
import os
import struct
import time
from pathlib import Path

import numpy as np

from .buny_format import Archive, REC, encode_blocks, ZSTD_BLOCKS
from . import sbh_model, sbh_anim
from .convert import convert, Options
from .bake import Baker
from .dds import write_dds, write_bc7_dds, read_dds_header, bc7_alpha_estimate, DXGI_BC7_UNORM, DXGI_BC7_UNORM_SRGB
from .locate import ARCHIVES

MANIFEST = "vroidbh_install.json"
JANGO = "data/actors/characters/jango/"
MODELS = ("jango_bf.bin", "jango.bin", "jangowithhead_bf.bin", "jangowithhead.bin")
TEXTURES = ("textures/jangomap_rgba.dds",)   # the texture Jango's gameplay models use
ANIMS = JANGO + "animations/"


class InstallError(RuntimeError):
    pass


def _archives(game_dir):
    arcs = []
    for name in ARCHIVES:
        p = Path(game_dir) / name
        if p.is_file():
            arcs.append(Archive(p))
    if not arcs:
        raise InstallError(f"No {ARCHIVES[0]} in {game_dir}")
    return arcs


def _targets(arcs, rel):
    """Every (archive, entry) holding this file; the update archive is listed first."""
    out = []
    for a in sorted(arcs, key=lambda a: a.path.name != "data_1.buny"):
        e = a.find(JANGO + rel)
        if e is not None:
            out.append((a, e))
    return out


def player_height(game_dir):
    """Height of Jango's model in the installed game, metres."""
    arcs = _archives(game_dir)
    try:
        for m in ("jango_bf.bin", "jango.bin"):
            t = _targets(arcs, m)
            if t:
                a, e = t[0]
                return sbh_model.read(a.read(e)[1]).height()
        raise InstallError("Jango's model wasn't found in the game's archives.")
    finally:
        for a in arcs:
            a.close()


def installed(game_dir):
    return (Path(game_dir) / MANIFEST).is_file()


def restore(game_dir, progress=lambda m: None):
    """Undo an install. Returns a message."""
    mpath = Path(game_dir) / MANIFEST
    if not mpath.is_file():
        return "Nothing to restore: no avatar is installed."
    man = json.loads(mpath.read_text(encoding="utf-8"))
    notes = []
    for arc in man["archives"]:
        p = Path(game_dir) / arc["name"]
        if not p.is_file():
            notes.append(f"{arc['name']} is missing; Steam's “Verify integrity of game files” will restore it.")
            continue
        size = p.stat().st_size
        with open(p, "r+b") as f:
            stale = size < arc["size"]
            if not stale:
                for rec in arc["records"]:
                    f.seek(rec["at"])
                    if f.read(REC.size).hex() != rec["new"]:
                        stale = True
                        break
            if stale:
                notes.append(f"{arc['name']} was changed since the install (probably a game update), "
                             "so it was left alone.")
                continue
            progress(f"Restoring {arc['name']}…")
            for rec in arc["records"]:
                f.seek(rec["at"])
                f.write(bytes.fromhex(rec["old"]))
            f.flush()
            f.truncate(arc["size"])
            os.fsync(f.fileno())
    mpath.unlink()
    return " ".join(["Original game files restored."] + notes)


def _model_counts(data):
    """(skinned, bones, [(indices, vertices) per mesh]) from a model header, or None."""
    if len(data) < 0x78 or struct.unpack_from("<I", data)[0] != sbh_model.MAGIC:
        return None
    m1, flags, nmesh = struct.unpack_from("<III", data, 8)
    if m1 != sbh_model.MAGIC or not 0 < nmesh < 1024:
        return None
    nbones = struct.unpack_from("<H", data, 0x24)[0]
    slots_p = struct.unpack_from("<Q", data, 0x28)[0]
    meshes = []
    for k in range(nmesh):
        so = 8 + slots_p + sbh_model.SLOT_REC * k
        if so + 16 > len(data):
            return None
        sub_p = struct.unpack_from("<Q", data, so + 8)[0]
        if 8 + sub_p + 12 > len(data):
            return None
        meshes.append(struct.unpack_from("<HH", data, 8 + sub_p + 8))
    return bool(flags & sbh_model.SKINNED), nbones, meshes


def _clip_tracks(data):
    if len(data) >= 16 and struct.unpack_from("<I", data)[0] == sbh_anim.NEW_MAGIC:
        return struct.unpack_from("<I", data, 0x0C)[0]
    if data.startswith(sbh_anim.OLD_MAGIC) and len(data) >= 0x4C:
        return struct.unpack_from("<I", data, 0x48)[0]
    return None


def game_envelope(arcs, progress=lambda m: None):
    """The largest counts the game's own character models and clips use.

    The engine refused the avatar when it went past one of its limits, and
    the limits aren't written down anywhere; what the game ships with is known
    to work, so the avatar stays inside that."""
    env = {"bones": 0, "meshes": 0, "tris_mesh": 0, "verts_mesh": 0, "tracks": 0,
           "group_bones": 0, "groups_mesh": 0, "runs_mesh": 0,
           "models_scanned": 0, "clips_scanned": 0}
    progress("Reading the limits of the game's own characters…")
    for a in arcs:
        for e in a.entries:
            n = e.name.lower().replace("\\", "/")
            if not n.startswith("data/actors/"):
                continue
            if n.endswith(".bin"):
                try:
                    c = _model_counts(a.read(e)[1])
                except Exception:   # noqa: BLE001 - other kinds of .bin file
                    c = None
                if not c or not c[0]:
                    continue
                env["models_scanned"] += 1
                env["bones"] = max(env["bones"], c[1])
                env["meshes"] = max(env["meshes"], len(c[2]))
                for ni, nv in c[2]:
                    env["tris_mesh"] = max(env["tris_mesh"], ni // 3)
                    env["verts_mesh"] = max(env["verts_mesh"], nv)
                try:
                    mdl = sbh_model.read(a.read(e)[1])
                except Exception:   # noqa: BLE001 - counts above are enough
                    continue
                for mesh in mdl.meshes:
                    if not mesh.groups:
                        continue
                    env["group_bones"] = max(env["group_bones"], max(len(g.bones) for g in mesh.groups))
                    env["groups_mesh"] = max(env["groups_mesh"], len(mesh.groups))
                    env["runs_mesh"] = max(env["runs_mesh"], sum(len(g.runs) for g in mesh.groups))
            elif n.endswith(".abin"):
                try:
                    t = _clip_tracks(a.read(e)[1])
                except Exception:   # noqa: BLE001
                    t = None
                if t is not None and t < 4096:
                    env["clips_scanned"] += 1
                    env["tracks"] = max(env["tracks"], t)
    return env


# Levels for finding what the game accepts, simplest first. "jango" writes
# Jango's own model and texture back unchanged, to test the writing itself.
STAGES = ("jango", "texture", "model", "anims", "full")


def skin_conventions(models):
    """How the game's own models order a skin group's bones: True when every
    multi-bone group lists them heaviest first (and not simply by index)."""
    desc = asc = True
    seen = False
    for m in models:
        for mesh in m.meshes:
            for g in mesh.groups:
                if len(g.bones) < 2:
                    continue
                seen = True
                if list(g.bones) != sorted(g.bones):
                    asc = False
                for r in g.runs:
                    w = list(r.weights[:len(g.bones)])
                    if w != sorted(w, reverse=True):
                        desc = False
    return seen and desc and not asc


def prepare(game_dir, vrm, opts=None, progress=lambda m: None, stage="full"):
    """Do all the work that can fail, without writing anything. Returns a plan.

    stage: "full" (avatar, fitted animations, physics), "anims" (avatar and
    fitted animations, no physics), "model" (avatar only, Jango's animations
    untouched) or "jango" (Jango's own model and texture written back)."""
    if stage not in STAGES:
        raise ValueError(f"unknown stage {stage}")
    opts = dataclasses.replace(opts) if opts else Options()
    arcs = _archives(game_dir)
    try:
        if installed(game_dir):
            raise InstallError("An avatar is already installed. Restore the original game first.")
        progress("Reading Jango's model…")
        model_targets = {m: _targets(arcs, m) for m in MODELS}
        if not model_targets["jango_bf.bin"] and not model_targets["jango.bin"]:
            raise InstallError("Jango's model wasn't found in the game's archives.")
        base_arc, base_e = (model_targets["jango_bf.bin"] or model_targets["jango.bin"])[0]
        _, base_bytes = base_arc.read(base_e)
        jango = sbh_model.read(base_bytes)

        # Only models the writer reproduces byte for byte are replaced. Jango's
        # main model must pass; another that fails is left as it is (noted).
        originals, model_notes = [], []
        for m, lst in model_targets.items():
            keep = []
            for a, e in lst:
                _, data = a.read(e)
                try:
                    problem = sbh_model.check_round_trip(data)
                    if not problem:
                        originals.append(sbh_model.read(data))
                except sbh_model.ModelFormatError as err:
                    problem = str(err)
                if not problem:
                    keep.append((a, e))
                elif a is base_arc and e is base_e:
                    raise InstallError(
                        f"Safety check failed on {m} in {a.path.name}: rewriting the game's own model "
                        f"didn't reproduce it ({problem}). Nothing was changed.")
                else:
                    model_notes.append(f"{m} in {a.path.name} left unchanged: {problem}")
            model_targets[m] = keep

        height = jango.height()
        progress(f"Jango is {height:.2f} m tall. Scaling your avatar to match…")
        from ..scale import rescale_vrm
        before = vrm.height()
        rescale_vrm(vrm, height)

        tex_targets = [t for rel in TEXTURES for t in _targets(arcs, rel)]
        if not tex_targets:
            raise InstallError("Jango's texture (jangomap_rgba) wasn't found in the game's archives.")
        _, tex_original = tex_targets[0][0].read(tex_targets[0][1])
        tw, th, tmips, tfmt = read_dds_header(tex_original)
        if tw != th or tw & (tw - 1):
            raise InstallError(f"Jango's texture is {tw}x{th}; expected a square power of two. Nothing was changed.")
        opts.atlas_size = tw

        tex_targets = [t for rel in TEXTURES for t in _targets(arcs, rel)]
        if stage == "jango":
            writes = []
            for m, lst in model_targets.items():
                for a, e in lst:
                    raw = sbh_model.write(sbh_model.read(a.read(e)[1]))
                    writes.append((a, e, ZSTD_BLOCKS, encode_blocks(raw, ZSTD_BLOCKS), len(raw)))
            for a, e in tex_targets:
                raw = a.read(e)[1]
                writes.append((a, e, 0, raw, len(raw)))
            stats = {"stage": stage, "bytes_added": sum(len(w[3]) for w in writes)}
            return {"writes": writes, "stats": stats, "skipped": [], "archives": {a.path.name: a for a in arcs}}
        if stage != "full":
            opts.physics = False
        if tex_targets:
            try:
                opts.atlas_alpha = bc7_alpha_estimate(tex_targets[0][0].read(tex_targets[0][1])[1])
            except (ValueError, struct.error):
                pass

        env = game_envelope(arcs, progress)
        jango_tracks = 0
        for a in arcs:
            for e in a.entries:
                n = e.name.lower().replace("\\", "/")
                if n.startswith(ANIMS) and n.endswith(".abin"):
                    try:
                        jango_tracks = max(jango_tracks, _clip_tracks(a.read(e)[1]) or 0)
                    except Exception:   # noqa: BLE001
                        pass
        if env["bones"] >= len(jango.bones):
            room = env["bones"] - len(jango.bones)
            if env["tracks"] and jango_tracks:
                room = min(room, max(0, env["tracks"] - jango_tracks))
            opts.max_bones = min(opts.max_bones, len(jango.bones) + room)
        if env["meshes"]:
            opts.max_tris_mesh = min(0xFFFF // 3, max(env["tris_mesh"], 1))
            opts.max_verts_mesh = min(0xFFFF, max(env["verts_mesh"], 3))
        if env["group_bones"]:
            opts.max_group_bones = min(4, env["group_bones"])
            opts.max_groups_mesh = env["groups_mesh"]
            opts.max_runs_mesh = env["runs_mesh"]
        opts.weights_desc = skin_conventions(originals)
        progress(f"The game's characters use at most {env['bones']} bones, mesh pieces of up to "
                 f"{env['verts_mesh']} vertices, and {env['tracks']} animation tracks; your avatar will stay "
                 f"inside that ({opts.max_bones - len(jango.bones)} bones for physics).")

        conv = convert(vrm, jango, opts, progress)
        lead_rule, lead_of = sbh_model.skin_lead_rule(originals)
        for mesh in conv.model.meshes:
            mesh.skin_lead = lead_of(mesh)
        model_bytes = sbh_model.write(conv.model)
        check = sbh_model.read(model_bytes)
        if len(check.bones) != len(conv.model.bones) or len(check.meshes) != len(conv.model.meshes):
            raise InstallError("The new model didn't read back correctly. Nothing was changed.")

        progress("Writing the avatar's texture…")
        # Same size, format and header as the game's own file when it is BC7.
        if tfmt in (DXGI_BC7_UNORM, DXGI_BC7_UNORM_SRGB):
            tex_bytes = write_bc7_dds(conv.texture, template=tex_original, srgb=tfmt == DXGI_BC7_UNORM_SRGB)
        else:
            tex_bytes = write_dds(conv.texture)

        if stage == "texture":
            # Test: Jango's own model with the avatar's texture.
            writes = []
            for m, lst in model_targets.items():
                for a, e in lst:
                    raw = sbh_model.write(sbh_model.read(a.read(e)[1]))
                    writes.append((a, e, ZSTD_BLOCKS, encode_blocks(raw, ZSTD_BLOCKS), len(raw)))
            for a, e in tex_targets:
                writes.append((a, e, 0, tex_bytes, len(tex_bytes)))
            stats = {"stage": stage, "texture_alpha": opts.atlas_alpha,
                     "bytes_added": sum(len(w[3]) for w in writes)}
            return {"writes": writes, "stats": stats, "skipped": [], "archives": {a.path.name: a for a in arcs}}

        anim_entries = []
        for a in arcs:
            for e in a.entries:
                n = e.name.lower().replace("\\", "/")
                if n.startswith(ANIMS) and n.endswith(".abin") and stage != "model":
                    anim_entries.append((a, e))
        baker = Baker(conv.model, conv.rig, len(jango.bones))
        new_anims, skipped = [], []
        t0 = time.time()
        for k, (a, e) in enumerate(anim_entries):
            if k % 10 == 0:
                progress(f"Moving and baking physics into Jango's animations: {k}/{len(anim_entries)}…")
            try:
                _, data = a.read(e)
                clip = sbh_anim.read(data)
                rot = baker.bake(clip, conv.translation_scale) if stage == "full" else {}
                out = sbh_anim.patch(clip, conv.translation_scale, rot)
                again = sbh_anim.read(out)
                if len(again.tracks) != len(clip.tracks) + len(rot) - sum(
                        1 for t in clip.tracks if t.is_rotation and t.bone in rot):
                    raise sbh_anim.AnimFormatError("track count mismatch after patching")
                new_anims.append((a, e, out))
            except (sbh_anim.AnimFormatError, ValueError) as err:
                skipped.append(f"{e.name.rsplit('/', 1)[-1]}: {err}")
        if anim_entries and len(skipped) > len(anim_entries) // 10:
            raise InstallError(f"{len(skipped)} of {len(anim_entries)} animations couldn't be read "
                               f"(first: {skipped[0]}). Nothing was changed.")

        writes = []   # (archive path, entry, format, stored bytes, original size)
        mz = encode_blocks(model_bytes, ZSTD_BLOCKS)
        for m, lst in model_targets.items():
            for a, e in lst:
                writes.append((a, e, ZSTD_BLOCKS, mz, len(model_bytes)))
        for a, e in tex_targets:
            writes.append((a, e, 0, tex_bytes, len(tex_bytes)))
        for a, e, out in new_anims:
            writes.append((a, e, ZSTD_BLOCKS, encode_blocks(out, ZSTD_BLOCKS), len(out)))
        total = sum(len(w[3]) for w in writes)
        stats = dict(conv.stats, stage=stage, game_limits=env, texture_alpha=opts.atlas_alpha,
                     group_order="heaviest first" if opts.weights_desc else "by bone index", skin_lead=lead_rule, models_left_unchanged=model_notes, jango_height_m=round(height, 3), avatar_height_before_m=round(before, 3),
                     animations=len(new_anims), animations_skipped=len(skipped),
                     bake_seconds=round(time.time() - t0, 1), bytes_added=total)
        return {"writes": writes, "stats": stats, "skipped": skipped,
                "archives": {a.path.name: a for a in arcs}}
    except Exception:
        for a in arcs:
            a.close()
        raise


def apply(game_dir, plan, progress=lambda m: None):
    """Write a prepared plan into the archives (append + repoint), with a manifest."""
    game_dir = Path(game_dir)
    by_arc = {}
    for a, e, fmt, blob, usize in plan["writes"]:
        by_arc.setdefault(a.path.name, []).append((a, e, fmt, blob, usize))
    for a in plan["archives"].values():
        a.close()
    need = sum(len(w[3]) for w in plan["writes"])
    free = _free_space(game_dir)
    if free is not None and free < need + 64 * 2 ** 20:
        raise InstallError(f"Not enough free disk space: {need // 2**20} MB needed. Nothing was changed.")

    man = {"tool": "vroidbh", "version": 1, "created": time.strftime("%Y-%m-%d %H:%M:%S"), "archives": []}
    plans = []
    for name, items in by_arc.items():
        p = game_dir / name
        size = p.stat().st_size
        recs, pos, chunks = [], size + (-size % 16), []
        for a, e, fmt, blob, usize in items:
            at = a.table_off + REC.size * e.index
            _, _, noff, nlen, _, _ = REC.unpack(e.raw)
            new = REC.pack(fmt, usize, noff, nlen, pos, len(blob))
            recs.append({"at": at, "old": e.raw.hex(), "new": new.hex(), "file": e.name})
            chunks.append((pos, blob))
            pos += len(blob) + (-len(blob) % 16)
        man["archives"].append({"name": name, "size": size, "records": recs})
        plans.append((p, size, recs, chunks))

    mpath = game_dir / MANIFEST
    mpath.write_text(json.dumps(man, indent=1), encoding="utf-8")
    try:
        for p, size, recs, chunks in plans:
            progress(f"Writing into {p.name}…")
            with open(p, "r+b") as f:
                for pos, blob in chunks:
                    f.seek(pos)
                    f.write(blob)
                end = chunks[-1][0] + len(chunks[-1][1]) if chunks else size
                f.truncate(end + (-end % 16))
                f.flush()
                os.fsync(f.fileno())
                for rec in recs:
                    f.seek(rec["at"])
                    f.write(bytes.fromhex(rec["new"]))
                f.flush()
                os.fsync(f.fileno())
    except Exception:
        restore(game_dir)
        raise
    # Read everything back through the archive reader before declaring success.
    progress("Checking the installed files…")
    problems = []
    for p, size, recs, chunks in plans:
        a = Archive(p)
        try:
            for rec in recs:
                e = a.find(rec["file"])
                _, data = a.read(e)
                if rec["file"].endswith(".bin"):
                    sbh_model.read(data)
                elif rec["file"].endswith(".abin"):
                    sbh_anim.read(data)
        except Exception as err:  # noqa: BLE001
            problems.append(f"{p.name}: {err}")
        finally:
            a.close()
    if problems:
        restore(game_dir)
        raise InstallError("The installed files didn't read back correctly, so the original game was "
                           f"restored: {problems[0]}")
    return plan["stats"]


def _free_space(path):
    try:
        import shutil
        return shutil.disk_usage(path).free
    except OSError:
        return None


def install(game_dir, vrm_path, opts=None, progress=lambda m: None, stage="full"):
    from ..vrm import Vrm
    vrm = Vrm.load(vrm_path)
    plan = prepare(game_dir, vrm, opts, progress, stage)
    return apply(game_dir, plan, progress), plan["skipped"]
