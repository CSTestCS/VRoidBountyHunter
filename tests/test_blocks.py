import os
import struct

import pytest

from vroidbh.game.buny_format import decode_blocks, encode_blocks, LZ4_BLOCKS, ZSTD_BLOCKS


@pytest.mark.parametrize("fmt", [ZSTD_BLOCKS, LZ4_BLOCKS])
@pytest.mark.parametrize("size", [0, 1, 4096, 4097, 20000])
def test_round_trip(fmt, size):
    # half compressible, half random so both stored and compressed blocks appear
    data = (b"jango" * size)[: size // 2] + os.urandom(size - size // 2)
    blob = encode_blocks(data, fmt, block_size=4096)
    assert decode_blocks(blob, fmt, len(data)) == data


def test_mixed_blocks_present():
    data = b"\0" * 4096 + os.urandom(4096)
    blob = encode_blocks(data, ZSTD_BLOCKS, block_size=4096)
    p0, p1 = struct.unpack_from("<2Q", blob, 24)
    assert p0 & 1 == 1 and p1 & 1 == 0


def test_real_header_from_report():
    # first 32 bytes of jango_bf.bin as stored in the user's data_1.buny
    hdr = bytes.fromhex("0000040000000000286c000000000000020000000000000001000000"
                        "00fabd03")
    bs, last, n = struct.unpack_from("<QQQ", hdr)
    ptr = struct.unpack_from("<Q", hdr, 24)[0]
    assert bs * (n - 1) + last == 289832
    assert ptr & 1 and ((ptr >> 1) & ((1 << 40) - 1)) == 0
    assert ((ptr >> 41) & ((1 << 23) - 1)) + 1 == 122622


def test_bad_total_rejected():
    blob = encode_blocks(b"x" * 5000, ZSTD_BLOCKS, block_size=4096)
    with pytest.raises(ValueError):
        decode_blocks(blob, ZSTD_BLOCKS, 4999)
