# VRoid Bounty Hunter

Use your own VRoid Studio avatar (`.vrm`) as the player character in the Steam
release of *Star Wars: Bounty Hunter* (2024, app 2419090).

> **Status: working end to end on test data; first run on the real game pending.**
> The game's archive, model and animation formats have been worked out from
> the player's own game report (see
> [docs/REVERSE_ENGINEERING.md](docs/REVERSE_ENGINEERING.md)). Before writing
> anything, the installer re-creates Jango's own model files with its model
> writer and stops if they don't match byte for byte. Installing only appends
> to the archives and repoints records, and **Restore original game** puts
> back the exact original files.

No game files or assets ship with this mod. Everything game-side is read from
your own installed copy.

## What it does

| Requirement | How |
|---|---|
| Replaces Jango with your avatar | Jango's four player models (with and without helmet, normal and `_bf`) are rebuilt from your avatar: same 47 bones and names, your mesh and texture. |
| Avatar keeps its own proportions | The game's clips set each bone's full rotation, so the avatar keeps Jango's bone orientations but its **own joint positions**. It is first posed into Jango's bind pose, limb by limb, and its mesh is skinned into that pose. Hip translation keys are scaled by the hip-height ratio so feet stay on the ground. |
| Uses Jango's animations | All of Jango's clips play on the avatar unchanged; they are matched by bone name. |
| Keeps the avatar's physics | VRM spring bones (hair, skirts, accessories) become extra bones. Their motion, with colliders, is simulated to the VRM spring algorithm against every one of Jango's clips and baked in as keys, since the game can't run VRM physics. |
| Height matches Jango, not the avatar | Jango's height is measured from his model in your game, and the whole avatar (mesh, skeleton, colliders) is scaled uniformly to it. |
| Easy install, and undo | One `.exe` with buttons. **Restore original game** removes the mod exactly. |

Supports VRM 0.x (VRoid Studio 1.x exports) and VRM 1.0.

## Install (Windows)

1. Download **VRoid Bounty Hunter.exe** from this repository's
   [Releases](../../releases) page.
2. Double-click it. There's nothing else to install, and no command prompt
   is needed. You can also drop a `.vrm` file onto the `.exe` to start with
   that avatar already chosen.
3. Press **Choose avatar…**. The game is found through Steam automatically,
   or press **Change…** and pick its folder.
4. Press **Put avatar in game**. **Restore original game** undoes it.

Windows may say it "protected your PC" because the app isn't code-signed.
Press **More info**, then **Run anyway**.

**Put avatar in game** takes a few minutes (most of it is baking physics
into about 250 clips). Options:

- **Hair and clothing physics**: untick to skip the extra bones.
- **Flip texture**: only if the avatar shows up with scrambled colours. Tick
  it, press **Put avatar in game** again, and the texture is stored the other
  way up.

**Save game-ready avatar…** writes your avatar scaled to Jango's height as a
.vrm, without touching the game. If Steam updates the game, put the avatar in
again.

## Command line (optional, for developers)

```
vroidbh prepare avatar.vrm [-o build/avatar.vrm] [--height 1.83]
vroidbh inspect-game [--game <folder>]
vroidbh install avatar.vrm [--game <folder>] [--no-physics] [--flip-texture] [--max-bones 120]
vroidbh uninstall [--game <folder>]
```

## Limits of baked physics

Physics is simulated per animation clip, so hair reacts to everything the
animation does: running, rolling, jetpack root motion. It can't react to
things decided at play time, such as being knocked back by an explosion or
blending between two clips. True live physics would need a runtime hook (DLL)
in the game executable. That's a possible later stage once the formats are
known.

## Development

```
pip install -e . pytest
python -m pytest
```

`tests/make_vrm.py` builds a small synthetic avatar, so the tests need no real avatar or game files.
