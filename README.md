# VRoid Bounty Hunter

Use your own VRoid Studio avatar (`.vrm`) as the player character in the Steam
release of *Star Wars: Bounty Hunter* (2024, app 2419090).

> **Status: avatar side done, game side not yet working.**
> The game's archive (`data.buny`), model, skeleton and animation formats are not
> publicly documented. Until a format reader exists, `install` refuses to run
> and **never changes your game files**. See
> [docs/REVERSE_ENGINEERING.md](docs/REVERSE_ENGINEERING.md) for what's needed.

No game files or assets ship with this mod. Everything game-side is read from
your own installed copy.

## What it does

| Requirement | How | Status |
|---|---|---|
| Avatar keeps its own proportions | Animations are moved across as rotations only. Bone lengths stay the avatar's own, and root motion is scaled by the hip-height ratio so feet don't slide. | Done, tested |
| Uses the player character's animations | Each game clip is retargeted through the VRM humanoid bone map. | Done, tested on synthetic data. Needs the game's animation reader |
| Keeps the avatar's physics | VRM spring bones (hair, skirts, accessories) and their colliders are simulated to the VRM 1.0 spec against every retargeted clip, root motion included. The result is baked in as ordinary bone keys, because the game engine can't run VRM physics. | Done, tested |
| Height matches the player character, not the avatar | The whole avatar is scaled uniformly to the target height, including the mesh, skeleton, skin bind matrices, morph targets, collider sizes and spring hit radii. | Done, tested. Defaults to 1.83 m; once a reader exists, the height is measured from the game |
| Easy install | `install.bat`, then drag your `.vrm` onto `VRoid Bounty Hunter.bat` | Done |
| Writes into the game, with backup and uninstall | `install` / `uninstall` | **Blocked on format research** |

Supports VRM 0.x (VRoid Studio 1.x exports) and VRM 1.0.

## Install (Windows)

1. Install [Python 3.9+](https://www.python.org/downloads/) and tick **Add to PATH**.
2. Double-click `install.bat`.
3. Drag your `.vrm` onto `VRoid Bounty Hunter.bat`.

Step 3 currently writes `build\avatar.vrm`, your avatar scaled to the player's
height with physics data intact, and then reports that the game step is not
available yet.

## Commands

```
vroidbh prepare avatar.vrm [-o build/avatar.vrm] [--height 1.83]
vroidbh inspect-game [--game <folder>]    # writes buny_report.txt for format research
vroidbh install avatar.vrm [--game <folder>]
vroidbh uninstall [--game <folder>]
```

The game folder is found automatically from Steam's library list. If it isn't, pass `--game`.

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
