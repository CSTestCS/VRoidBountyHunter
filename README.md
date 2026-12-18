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
| Easy install | One `.exe` with buttons, nothing else to install | Done |
| Writes into the game, with backup and uninstall | `install` / `uninstall` | **Blocked on format research** |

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

Until the game's formats can be read, **Put avatar in game** explains that
it can't yet and offers **Create game report…**, which saves a report to
`Documents\VRoid Bounty Hunter`. **Save game-ready avatar…** already works:
it writes your avatar scaled to the player's height with its physics kept.

## Command line (optional, for developers)

```
vroidbh prepare avatar.vrm [-o build/avatar.vrm] [--height 1.83]
vroidbh inspect-game [--game <folder>]
vroidbh install avatar.vrm [--game <folder>]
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
