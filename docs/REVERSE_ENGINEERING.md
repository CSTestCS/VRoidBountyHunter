# Game file formats

## .buny archives (measured from a player's game report)

Header (80 bytes): `BunyArchTheForge`, two reserved u64, then three
(offset, size) u64 pairs: file table, names, lookup block. The lookup block
runs to the end of the file. The table holds 40-byte records:

| Offset | Type | Meaning |
|---|---|---|
| +0 | u64 | compression: 0 = stored, 5 = compressed (Zstandard expected; the exe has `tfAllocForZstd`) |
| +8 | u64 | unpacked size |
| +16 | u32 | name offset from the names block |
| +20 | u32 | name length (names are NUL-terminated full paths) |
| +24 | u64 | data offset (absolute; data starts right after the names) |
| +32 | u64 | stored size |

`data.buny` has 17,817 files and `data_1.buny` has 245. The exe loads exactly
these two names; `data_1.buny` is the update archive. Reader:
`vroidbh/game/buny_format.py`.

Install plan that doesn't need the lookup block's hash: append replacement
data at the end of the archive and point the existing records at it. Names
and the lookup block stay valid, and uninstalling restores the records and
truncates the file.

# What's missing for the game side

`vroidbh/game/backend.py` defines what the installer needs from the game:

- `player_skeleton()`: the player character's bones (names, parents, rest transforms)
- `player_animations()`: the player's animation clips, sampled as local rotations, plus root translation
- `player_height()`: the in-game standing height, in the units the skeleton uses
- `write_player(...)`: write a skinned mesh, textures and the new clips back, backing up every file it touches
- `restore(...)`: put the backups back

None of this is publicly documented for the 2024 release. Known so far:

- The executable is `TangoPC.exe`, with D3D11, D3D12 and Vulkan renderers.
- `.buny` header: the 16-byte magic `BunyArchTheForge`, then u64 fields. The
  field at 0x20 is 80 (the table start), and the next three are region
  boundaries. The first region's length divides by 40 in both archives:
  17,815 records in `data.buny` and 243 in `data_1.buny`. The data is
  compressed (entropy about 7.7 bits/byte).
- `data_1.buny` holds newer shaders plus the player character's files, so it
  looks like an update archive that overrides `data.buny`.
- Player model: `data/actors/characters/jango/jango_bf.bin`, with the
  variants `jangowithhead_bf.bin`, `jangopack_bf.bin` and `jangopackmsl_bf.bin`.
  Animation sets: `data/actors/asets/*.aset` (e.g. `biped_core_male.aset`).
  `.abin` files are probably the animation data.
- Game data is in `data.buny` and `data_1.buny`. A community QuickBMS script
  (`bountyhunter_pc.bms` on ResHax) extracts them, so the archive is
  readable, but the script needs an account to download and isn't
  reproduced here.
- Textures inside are DDS variants that common tools mostly can't open, so
  they probably use a GPU/BC format or custom header.
- No loose-file override or mod loader is known. Mods so far patch the archive.

## The game report (v3)

**Create game report…** in the app (or `vroidbh inspect-game`) works out the
archive layout from the data itself (`vroidbh/game/autobuny.py`): the record
table, data offset/size columns, file names (string offsets, a folder tree,
filename hashes, names stored beside the data, or table order) and
compression (zlib, deflate, gzip, zstd, lz4, lzma, bz2, or Oodle through a
DLL another installed game ships). It checks the result by decoding files
named `.dds`/`.png` and checking their signatures. It then decodes the
player's model, animation-set and animation files in memory and reports
their structure (`vroidbh/game/blobscan.py`): header words, identifier
strings, pointer tables, float buffers with stride and ranges, 4x4/4x3
matrix runs, quaternion keys (float, int16, half), bone-name hashes, index
buffers and parent-index arrays. The report holds structure and statistics
only, not file contents.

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

## Compressed files (formats 3 and 5): The Forge block format

The game's archives are The Forge "Buny" archives (magic `BunyArchTheForge`).
The Forge is open source (Apache 2.0), and its `IFileSystem.h` defines the
layout. Record format 0 is raw, 3 is LZ4 blocks and 5 is Zstandard blocks.
A block-format file's stored data is:

| offset | type | meaning |
|---|---|---|
| 0 | u64 | block size (uncompressed), e.g. 262144 |
| 8 | u64 | size of the last block (uncompressed) |
| 16 | u64 | block count |
| 24 | u64 × count | block pointers |

Pointer bits: bit 0 = compressed; bits 1–40 = offset from the end of the
pointer table; bits 41–63 = stored size − 1. A compressed block is one
Zstandard frame (5) or one raw LZ4 block (3). An uncompressed block is
stored as-is. Measured on `jango_bf.bin`: 2 blocks of 262144 + 27688 =
289832 bytes, matching the record's size field.

`vroidbh/game/buny_format.py` has `decode_blocks` and `encode_blocks`.
