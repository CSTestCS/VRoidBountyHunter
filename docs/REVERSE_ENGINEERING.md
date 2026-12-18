# What's missing for the game side

`vroidbh/game/backend.py` defines what the installer needs from the game:

- `player_skeleton()`: the player character's bones (names, parents, rest transforms)
- `player_animations()`: the player's animation clips, sampled as local rotations, plus root translation
- `player_height()`: the in-game standing height, in the units the skeleton uses
- `write_player(...)`: write a skinned mesh, textures and the new clips back, backing up every file it touches
- `restore(...)`: put the backups back

None of this is publicly documented for the 2024 release. Known so far:

- Game data is in `data.buny` and `data_1.buny`. A community QuickBMS script
  (`bountyhunter_pc.bms` on ResHax) extracts them, so the archive is
  readable, but the script needs an account to download and isn't
  reproduced here.
- Textures inside are DDS variants that common tools mostly can't open, so
  they probably use a GPU/BC format or custom header.
- No loose-file override or mod loader is known. Mods so far patch the archive.

## How to help

1. Run `vroidbh inspect-game` and share `buny_report.txt`. It holds the
   header, entropy map, file extensions and path strings, and no game content.
2. Extract the archive with the QuickBMS script and find the player model
   file plus its skeleton and animation files.
3. Write a backend class, add it to `BACKENDS`, and fill `game_bones` in
   `profiles/jango.json`. That maps VRM humanoid names (`hips`, `spine`,
   `chest`, `neck`, `head`, `leftUpperArm`, ...) to the game's bone names, and
   `game_hips` to the root-motion bone.

Retargeting, height matching and physics baking then run as they are. They
work on the format-neutral `Skeleton` / `Animation` types in `vroidbh/skeleton.py`.
