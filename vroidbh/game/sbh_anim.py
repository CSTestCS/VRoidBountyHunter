"""Reader and patcher for the game's animation clips (``*.abin``).

Two layouts exist in the player's files, both with absolute offsets:

New (magic 0xABADDEED):
  0x00 u32 magic, u32 0, f32 duration, u32 track count, u64 tracks,
       u64 events (0 = none), ...
  track (64 B): u32 flags, char bone[32], f32 duration, u16 keys, u16 1,
                u64 times, u64 values, u16 1, u16 shift
Old ("ABin file Version 18Mar00.001", 64-byte text header):
  0x40 u32 0, f32 duration, u32 track count, u32 tracks, u32 events
  track (56 B): u32 flags, char bone[32], f32 duration, u16 keys, u16 1,
                u32 times, u32 values, u16 1, u16 pad

Track flags: 0x20 rotation as 4 x i16 / 16384 (x, y, z, w); 0x40 translation
as 3 x i16 / 2**shift; 0x01 rotation as 4 x f32; 0x02 translation as 3 x f32.
The 0x80 bit is kept as found. Times are u16 ticks of 1/128 s next to
16-bit keys, and f32 seconds in the old layout.

Clips are changed without moving anything already in them: new key data
and a new track table go at the end of the file and the header is pointed
at the new table. Events and every existing key array stay where they were.
"""
import struct
from dataclasses import dataclass

import numpy as np

NEW_MAGIC = 0xABADDEED
OLD_MAGIC = b"ABin file Version"
TICKS = 128.0

ROT16, TRANS16, ROTF, TRANSF = 0x20, 0x40, 0x01, 0x02
KIND_MASK = 0x7F


class AnimFormatError(ValueError):
    pass


@dataclass
class Track:
    index: int
    flags: int
    bone: str
    duration: float
    keys: int
    times_ptr: int
    values_ptr: int
    shift: int
    record: bytes

    @property
    def kind(self):
        return self.flags & KIND_MASK

    @property
    def is_rotation(self):
        return self.kind in (ROT16, ROTF)

    @property
    def is_translation(self):
        return self.kind in (TRANS16, TRANSF)


@dataclass
class Clip:
    data: bytes
    new: bool
    duration: float
    tracks: list
    count_off: int
    table_off: int

    @property
    def rec_size(self):
        return 64 if self.new else 56

    # ---- key access ---------------------------------------------------
    def _check(self, off, size, what):
        if off < 0 or off + size > len(self.data):
            raise AnimFormatError(f"{what} at {off:#x}+{size} outside the clip ({len(self.data)} bytes)")

    def values(self, t):
        n = t.keys
        if t.kind == ROT16:
            self._check(t.values_ptr, 8 * n, "rotation keys")
            v = np.frombuffer(self.data, "<i2", 4 * n, t.values_ptr).reshape(n, 4) / 16384.0
        elif t.kind == TRANS16:
            self._check(t.values_ptr, 6 * n, "translation keys")
            v = np.frombuffer(self.data, "<i2", 3 * n, t.values_ptr).reshape(n, 3) / float(1 << t.shift)
        elif t.kind == ROTF:
            self._check(t.values_ptr, 16 * n, "rotation keys")
            v = np.frombuffer(self.data, "<f4", 4 * n, t.values_ptr).reshape(n, 4)
        elif t.kind == TRANSF:
            self._check(t.values_ptr, 12 * n, "translation keys")
            v = np.frombuffer(self.data, "<f4", 3 * n, t.values_ptr).reshape(n, 3)
        else:
            raise AnimFormatError(f"track {t.bone}: unknown flags {t.flags:#x}")
        return v.astype(np.float64)

    def times(self, t):
        """Key times in seconds. 16-bit ticks or f32 seconds, whichever fits."""
        n = t.keys
        cands = []
        if t.times_ptr + 2 * n <= len(self.data):
            cands.append(np.frombuffer(self.data, "<u2", n, t.times_ptr) / TICKS)
        if t.times_ptr + 4 * n <= len(self.data):
            cands.append(np.frombuffer(self.data, "<f4", n, t.times_ptr).astype(np.float64))
        if t.kind in (ROTF, TRANSF) or not self.new:
            cands.reverse()  # float keys usually come with float times
        dur = max(self.duration, t.duration, 1e-6)
        for c in cands:
            if (np.all(np.isfinite(c)) and abs(c[0]) < 1e-3 and np.all(np.diff(c) >= 0)
                    and c[-1] <= dur * 1.05 + 2 / TICKS):
                return c.astype(np.float64)
        raise AnimFormatError(f"track {t.bone}: key times unreadable")

    def sample(self, t, at):
        """Values of track t at times `at` (seconds): lerp / normalised lerp."""
        tm, v = self.times(t), self.values(t)
        if len(tm) == 1:
            return np.repeat(v[:1], len(at), 0)
        at = np.clip(at, tm[0], tm[-1])
        i = np.clip(np.searchsorted(tm, at, side="right") - 1, 0, len(tm) - 2)
        span = tm[i + 1] - tm[i]
        f = np.where(span > 0, (at - tm[i]) / np.where(span > 0, span, 1), 0.0)[:, None]
        a, b = v[i], v[i + 1]
        if v.shape[1] == 4:
            b = np.where((np.sum(a * b, 1) < 0)[:, None], -b, b)
            out = a + (b - a) * f
            return out / np.linalg.norm(out, axis=1, keepdims=True)
        return a + (b - a) * f


def read(data):
    data = bytes(data)
    if len(data) >= 48 and struct.unpack_from("<I", data)[0] == NEW_MAGIC:
        dur, count, table = struct.unpack_from("<fIQ", data, 8)
        new, count_off, table_off, rec = True, 0x0C, 0x10, 64
    elif data.startswith(OLD_MAGIC) and len(data) >= 0x58:
        dur, count, table = struct.unpack_from("<fII", data, 0x44)
        new, count_off, table_off, rec = False, 0x48, 0x4C, 56
    else:
        raise AnimFormatError("not an animation clip")
    if not 0 <= count < 4096 or table + rec * count > len(data):
        raise AnimFormatError(f"track table ({count} x {rec} at {table:#x}) outside the clip")
    tracks = []
    for k in range(count):
        o = table + rec * k
        r = data[o:o + rec]
        flags = struct.unpack_from("<I", r)[0]
        bone = r[4:36].split(b"\0")[0].decode("latin-1")
        if new:
            tdur, keys, _, tp, vp, _, shift = struct.unpack_from("<fHHQQHH", r, 36)
        else:
            tdur, keys, _, tp, vp, _, shift = struct.unpack_from("<fHHIIHH", r, 36)
            shift = 0
        tracks.append(Track(k, flags, bone, tdur, keys, tp, vp, shift, r))
    return Clip(data, new, dur, tracks, count_off, table_off)


def _record(clip, flags, bone, keys, times_ptr, values_ptr, shift, template):
    enc = bone.encode("latin-1")
    if len(enc) > 31:
        raise AnimFormatError(f"bone name too long for a track: {bone}")
    name = enc + b"\0" * (32 - len(enc))
    if clip.new:
        rec = struct.pack("<I", flags) + name + struct.pack("<fHHQQHH", clip.duration, keys, 1,
                                                             times_ptr, values_ptr, 1, shift)
    else:
        pad = template[54:56] if template is not None else b"\xcd\xcd"
        rec = struct.pack("<I", flags) + name + struct.pack("<fHHIIH", clip.duration, keys, 1,
                                                             times_ptr, values_ptr, 1) + pad
    assert len(rec) == clip.rec_size
    return rec


def _fit_shift(values, current):
    m = float(np.max(np.abs(values))) if len(values) else 0.0
    shift = current
    while shift > 0 and m * (1 << shift) > 32000:
        shift -= 1
    if m * (1 << shift) > 32000:
        raise AnimFormatError("translation too large for 16-bit keys")
    return shift


def patch(clip, scale_translations=None, new_rotation_tracks=None, fps=30.0):
    """Return new clip bytes.

    scale_translations: {bone: factor} applied to that bone's translation keys.
    new_rotation_tracks: {bone: (frames, 4) array of x, y, z, w} sampled at
    `fps` from time 0; added as tracks (replacing existing rotation tracks of
    the same bone).
    """
    scale_translations = scale_translations or {}
    new_rotation_tracks = new_rotation_tracks or {}
    out = bytearray(clip.data)

    def put(blob):
        out.extend(b"\0" * (-len(out) % 16))
        off = len(out)
        out.extend(blob)
        return off

    records = []
    for t in clip.tracks:
        if t.is_rotation and t.bone in new_rotation_tracks:
            continue
        f = scale_translations.get(t.bone)
        if t.is_translation and f is not None and f != 1.0:
            v = clip.values(t) * f
            if t.kind == TRANS16:
                shift = _fit_shift(v, t.shift)
                blob = np.round(v * (1 << shift)).astype("<i2").tobytes()
            else:
                shift = t.shift
                blob = v.astype("<f4").tobytes()
            vp = put(blob)
            if clip.new:
                rec = bytearray(t.record)
                struct.pack_into("<Q", rec, 52, vp)
                struct.pack_into("<H", rec, 62, shift if t.kind == TRANS16 else struct.unpack_from("<H", rec, 62)[0])
            else:
                rec = bytearray(t.record)
                struct.pack_into("<I", rec, 48, vp)
            records.append(bytes(rec))
        else:
            records.append(t.record)

    template = clip.tracks[0].record if clip.tracks else None
    for bone, q in new_rotation_tracks.items():
        q = np.asarray(q, np.float64)
        q = q / np.linalg.norm(q, axis=1, keepdims=True)
        n = len(q)
        if n > 0xFFFF:
            raise AnimFormatError("clip too long")
        secs = np.minimum(np.arange(n) / fps, clip.duration)
        if clip.new:
            vp = put(np.clip(np.round(q * 16384), -32768, 32767).astype("<i2").tobytes())
            tp = put(np.round(secs * TICKS).astype("<u2").tobytes())
            records.append(_record(clip, ROT16, bone, n, tp, vp, 0, template))
        else:
            vp = put(q.astype("<f4").tobytes())
            tp = put(secs.astype("<f4").tobytes())
            records.append(_record(clip, ROTF, bone, n, tp, vp, 0, template))

    table = put(b"".join(records))
    out.extend(b"\0" * (-len(out) % 16))
    struct.pack_into("<I", out, clip.count_off, len(records))
    if clip.new:
        struct.pack_into("<Q", out, clip.table_off, table)
    else:
        struct.pack_into("<I", out, clip.table_off, table)
    return bytes(out)
