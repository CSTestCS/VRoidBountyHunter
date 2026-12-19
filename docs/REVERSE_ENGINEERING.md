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

# Player model and animation formats

Measured from the structure report of the player's own game (v5 report).
The full field lists are in the docstrings of `vroidbh/game/sbh_model.py`
and `vroidbh/game/sbh_anim.py`; this is the summary.

## Models (`jango.bin`, `jango_bf.bin`, `jangowithhead*.bin`)

- Pointers are u64 offsets counted from byte 8; every block is 16-byte aligned.
- Header: magic `AA AA AA AA`, the size of the description section, then the
  flags (bit 31 = skinned), mesh count, bone table, bone names, bone count,
  material slots and a 112-byte runtime block, and a 4x4 root matrix.
- Bones: 256 bytes each, four column-major 4x4 matrices (local bind, scratch,
  inverse bind, scratch). Names: 44 bytes each (name, two words, parent).
  The player skeleton has 47 bones (`godnode`, `root_joint`, `spine_01..03`,
  `neck`, `SOCK_head`, arms, three-part hands, attachment sockets, `pelvis`,
  legs, heels and balls), metres, Z up.
- Per mesh: a slot (material, submesh), a submesh (16-bit index and vertex
  counts), stream pointers, and a 280-byte material (type, two 128-byte
  texture names). Type 1 is plain diffuse (`JangoFett_Head.tga`), 2 is glass
  and 3 is a reflection map (`Shader_ReflectionMap2` in the `.mat` text files).
- Data per mesh: a u16 triangle list, float3 positions, float2 UVs, float3
  normals and the skin. The skin record is 16 bytes, {u32 0, u32 group
  count, u64 groups} (the first word was 0 in the player's files; the
  installer copies whatever rule the game's own models follow). The skin is
  a list of groups (1 to 4 bones, as
  pointers to bone records), each with runs of consecutive vertices that share
  one float4 weight vector.
- Check: the writer reproduces the player's model files byte for byte
  (except padding and the unused tail of name fields). The installer checks
  this on the user's own files before changing anything.

## Animation clips (`animations/*.abin`)

- Newer layout (magic `0xABADDEED`): duration, track count, pointer to
  64-byte track records, pointer to events (for example `FOOTSTEP_LEFT`).
- Older layout (text header `ABin file Version 18Mar00.001`): the same fields
  with u32 pointers and 56-byte track records.
- Track: flags, bone name, key count, pointers to times and values. Flags
  0x20 is rotation as 4 x i16/16384 (x, y, z, w), 0x40 is translation as
  3 x i16/2^shift, 0x01 and 0x02 are the same as floats. Times are u16 ticks
  of 1/128 s next to 16-bit keys.
- Rotations are full local rotations, close to the bind pose, not offsets
  from it. That is why the avatar keeps Jango's bone orientations and only
  its joint positions change. Root-joint translation is absolute (hip height
  1.03 m while running, 0.54 m crouched), so it is scaled to the avatar's hip
  height.
- Clips are matched to the skeleton by bone name. Clips already contain
  tracks for bones the model doesn't have (`JangoGun`, `RootControl`), so
  unknown names are ignored. Missing tracks keep the bind pose.

## Installing

New data is appended after the archive's lookup table, and the replaced
files' records are pointed at it. The Forge's loader reads a file at its
record's offset with no range check (`FileSystem.c`, `bunyArStreamRead`).
Names and the hash table are untouched. `vroidbh_install.json` keeps the
original records and archive sizes, and restoring writes them back and
truncates. The avatar's texture replaces `jangomap_rgba.dds`, the texture
Jango's gameplay models use (so it is loaded wherever he appears), as a BC7
DDS with the original's own header, size and mip count. The meshes use the
plain diffuse material type (1) on it. (Version 0.2.1 used
`jangofett_head.dds`, which only the helmet-off cutscene model uses, and the
game crashed on entering gameplay.) Meshes are cut to at most 5000 vertices
and 6500 triangles each, inside the sizes of the game's own Jango models.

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

## Staying inside the engine's limits

Versions 0.2.1 and 0.2.2 installed cleanly, but the game crashed on entering
gameplay, both times at the same place in TangoPC.exe (an access violation
reading a field of an object the game had set to null). The texture and mesh
changes between the two versions didn't move the crash, which points at the
player actor not being created from the new files. The engine's limits aren't
written down anywhere, so since 0.2.3 the installer reads every skinned
model and animation clip in the player's own archives. It keeps the avatar
within the largest bone count, tracks per clip and vertices and triangles per
mesh piece found there. The avatar is never simplified.
0.2.3 crashed at the same place too. Since 0.2.4 the app finds out what the
game accepts, one level at a time, asking the player after each one whether
the game reached gameplay: the avatar with Jango's own animations, then
animations fitted to the avatar, then physics. It keeps the most complete
level that works. If the first level crashes, it writes Jango's own model
back unchanged, to tell a problem with the avatar's model from a problem in
how files are written into the archives.
When an avatar is installed, the app also copies Windows' crash records for
TangoPC.exe into its log.

The guided check in 0.2.4 showed that writing into the archives works (Jango's
own model written back ran fine) and that the game refuses the avatar's model
even with Jango's own animations. Since 0.2.5 the model follows the game's own
conventions wherever they can be measured:
- Material: Jango's body material record, copied byte for byte. `jangomap_rgba`
  has a `.mat` file making it a `Shader_ReflectionMap2` material with
  `jangochrome` as the environment map; earlier versions used it with the
  plain diffuse type, which disagrees with that file.
- Texture alpha: set to the typical alpha of the game's own `jangomap_rgba`
  (read from the BC7 blocks' alpha endpoints), so the reflection strength
  matches Jango's armour.
- Skinning: bones per skin group, skin groups per mesh piece and weight runs
  per piece stay within the largest values in the game's skinned character
  models, and a group's bones are ordered the way Jango's own model orders them.
- Non-finite positions, normals, UVs or weights are cleaned up.
If step 1 still crashes, the check tries Jango's own model wearing the avatar's
texture, which tells a texture problem from a mesh or skin problem.
