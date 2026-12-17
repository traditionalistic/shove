"""Exercise the real CLI and the integrity checks for each archive mode."""

import hashlib
import math
from pathlib import Path
import random
import struct
import subprocess
import sys
import tempfile
import zlib


exe = Path(sys.argv[1]).resolve()


def run(root, *args, expected=0):
    result = subprocess.run([exe, *args], cwd=root, capture_output=True, timeout=60)
    assert result.returncode == expected, (args, result.returncode, result.stderr)
    assert not list(root.glob(".shove.*"))
    return result.stderr


def round_trip(root, data, fast=False):
    source = root / "source"
    archive = root / "archive"
    decoded = root / "restored"
    source.write_bytes(data)
    run(root, "pack", *(["--fast"] if fast else []), source, archive)
    result = archive.read_bytes()
    assert result[:4] == (b"SHV2" if fast else b"SHV1")
    width = 12 << 20 if fast else 64 << 20
    blocks = (len(data) + width - 1) // width
    assert len(result) <= len(data) + 44 + 9 * blocks
    pos = 12
    for _ in range(blocks):
        mode, stored, crc = struct.unpack_from("<BII", result, pos)
        pos += 9
        assert zlib.crc32(result[pos:pos + stored], mode) == crc
        pos += stored
    assert pos == len(result) - 32
    assert result[-32:] == hashlib.sha256(data).digest()
    run(root, "unpack", archive, decoded)
    assert decoded.read_bytes() == data
    archive.unlink()
    decoded.unlink()
    return result


def reject(root, data, reason=b"", patch=False):
    (root / "corrupt").write_bytes(data)
    cmd = ("apply", "base") if patch else ("unpack",)
    message = run(root, *cmd, "corrupt", "restored", expected=1)
    assert reason in message, (reason, message)
    assert not (root / "restored").exists()


def frame(mode, size, payload, magic=b"SHV1"):
    check = zlib.crc32(payload, mode)
    return struct.pack("<4sQBII", magic, size, mode, len(payload), check) + payload + bytes(32)


with tempfile.TemporaryDirectory() as directory:
    root = Path(directory)
    rng = random.Random(9)
    noise = rng.randbytes(10000)
    shifts = [(int.from_bytes(noise, "little") >> n).to_bytes(len(noise), "little") for n in range(8)]
    waveform = b"".join(struct.pack("<h", int(1300 * math.cos(i / 100)) + rng.randint(-2, 2))
                        for i in range(12000))
    points = "".join(f"[{1234 + i * 11:05d}.{i * 22423 % 1000000:06d},-{474151 + i:07d}.{i * 53 % 1000000:06d}]\n"
                     for i in range(1300)).encode()
    assert round_trip(root, noise)[12] == 0
    for shifted in shifts:
        assert round_trip(root, noise + shifted)[12] == 1
    assert round_trip(root, waveform + b"!")[12] == 16
    assert round_trip(root, points + b" -00.0 0.99999999999999999 1234567890123456789")[12] == 33
    text = "".join(f"Строка {i}, номер {i % 13}.\n" for i in range(750)).encode()
    archive = round_trip(root, text)
    assert archive[12] == 2
    # Freeze one SHV1 vector so changes to the probability model cannot silently break old files.
    assert hashlib.sha256(archive).hexdigest() == "1096bee6e206f6e0cb1603c33f673eb7ce976adecbf2d3629426976247383273"
    assert round_trip(root, text) == archive
    for data in (b"", b"x", bytes(range(256))):
        round_trip(root, data)
    large = round_trip(root, bytes(2**26) + b"trailing block")
    reject(root, large[:-33] + bytes([large[-33] ^ 1]) + large[-32:], b"damaged block")

    for pos in (0, 4, 12, 13, 17, 21, len(archive) - 1):
        broken = bytearray(archive)
        broken[pos] ^= 1
        reject(root, broken)
    reject(root, archive[:-1], b"short read")
    reject(root, archive[:22], b"truncated archive")
    reject(root, archive + b"more", b"extra data")
    reject(root, frame(255, 8, b"x"), b"unknown block mode")
    reject(root, frame(1, 20, b"\x17\x08"), b"bad copy distance")
    reject(root, frame(1, 32, b"\x80" * 6), b"invalid variable-length integer")
    reject(root, frame(1, 32, b"\x80\x00"), b"invalid variable-length integer")
    reject(root, frame(1, 8, b"\x12"), b"copy exceeds block")
    reject(root, frame(2, 8, b"x"), b"truncated range stream")
    reject(root, frame(2, len(text), archive[21:-32] + b"x"), b"invalid range terminator")
    reject(root, frame(3, 8, b""), b"missing reference block")
    reject(root, frame(0, 2**64 - 1, b"x"), b"truncated archive")

    # SHV2 shares the container and copy instructions, but has independent models.
    for data in (b"", b"x", bytes(range(256)), b"ab" * 7, b"abc" * 4096 + b"ab", noise, noise + shifts[5]):
        round_trip(root, data, fast=True)
    assert round_trip(root, noise, fast=True)[12] == 0
    assert round_trip(root, bytes(65536), fast=True)[12] == 1
    fast = round_trip(root, text + b"!", fast=True)
    assert fast[12] == 4 and len(fast) < len(text) // 4
    assert hashlib.sha256(fast).hexdigest() == "55b7b5ac51ecf077d93b2fcd5fb487cbf9a732526f6e15b4fc0c427a2beac911"
    assert round_trip(root, text + b"!", fast=True) == fast
    numeric = round_trip(root, waveform + b"!", fast=True)
    assert numeric[12] == 5
    # Large differences can still be predictable across stereo samples.
    stereo = b"".join(struct.pack("<hh", int(7000 * math.cos(i / 4)) + rng.randint(-8, 8),
                                  int(6100 * math.sin(i / 4)) + rng.randint(-8, 8)) for i in range(16000))
    assert round_trip(root, stereo, fast=True)[12] == 5
    # A 514-byte period is beyond the short-copy search and looks like a signal.
    table = b"".join(struct.pack("<H", i) for i in range(257)) * 256
    assert round_trip(root, table, fast=True)[12] == 4
    assert round_trip(root, points + b"!", fast=True)[-34:-32] == struct.pack("<H", 1026)
    branch = b"".join(b"\xe8" + struct.pack("<i", 1000000 - 9*i) + b"\x0f\x1f\x44\x33" for i in range(20000))
    assert round_trip(root, branch + b"\xe9\xe8\0\xff\x80", fast=True)[-34:-32] == b"\1\0"
    rng2 = random.Random(12)
    rows = b"".join(struct.pack("<II", i*32, i*64 + rng2.randrange(3)) + b"X"*8 for i in range(4096))
    mixed = rng2.randbytes(98304) + rows + rng2.randbytes(98304) + b"!"
    tiled = round_trip(root, mixed, fast=True)
    assert tiled[-34:-32] == struct.pack("<H", 513)
    multi = round_trip(root, bytes(12 << 20) + b"trailing block!", fast=True)
    assert hashlib.sha256(multi).hexdigest() == "8f5d554c5ff04a810579932ffbbb69acfc27bbc020d1680fa2c189e93f3f04ac"
    # Break a chain inside the second group using a valid row and a fresh CRC.
    second = 21 + struct.unpack_from("<I", multi, 13)[0]
    assert multi[12] == 1 and multi[second] == 4
    broken = bytearray(multi)
    start = second + 9
    row = start + 21 * 3
    broken[row:row+3] = broken[row-3:row]
    struct.pack_into("<I", broken, second + 5, zlib.crc32(broken[start:-32], 4))
    reject(root, broken, b"invalid fast stream")
    reject(root, multi[:-33] + bytes([multi[-33] ^ 1]) + multi[-32:], b"damaged block")
    reject(root, fast[:-1] + bytes([fast[-1] ^ 1]), b"file checksum mismatch")
    reject(root, fast + b"x", b"extra data")
    reject(root, b"SHD2" + fast[4:], b"unsupported format")
    reject(root, b"SHV1" + fast[4:], b"unknown block mode")
    reject(root, b"SHV2" + archive[4:], b"unknown fast block mode")

    # Give corrupt payloads a fresh CRC to exercise the actual decoder.
    def malformed(original, payload):
        size = struct.unpack_from("<Q", original, 4)[0]
        reject(root, frame(original[12], size, payload, b"SHV2"), b"invalid fast stream")

    payload = fast[21:-32]
    malformed(fast, bytes(3) + payload[3:])                 # invalid BWT starting row
    malformed(fast, payload[:4] + payload[5:6] + payload[5:])  # duplicate queue entry
    tables = 5 + payload[3]
    malformed(fast, payload[:tables] + b"\xff" + payload[tables+1:])
    malformed(fast, payload[:-4] + payload[-2:])            # truncated rANS stream
    malformed(fast, payload[:-2] + b"\xff\xff")           # unsupported transform
    malformed(fast, payload[:-2] + b"xx" + payload[-2:])     # unused entropy bytes
    malformed(tiled, tiled[21:-35] + b"\xff" + tiled[-34:-32])
    malformed(numeric, b"\0\0" + numeric[23:-32])
    malformed(numeric, numeric[21:24] + b"\xff\x7f" + numeric[26:-32])
    run(root, "pack", "--fast", "source", expected=2)
    run(root, "pack", "--bad", "source", "archive", expected=2)
    run(root, "unpack", "--fast", "source", "archive", expected=2)

    versions = [(noise, s[:4755] + b"changed" + s[4755:]) for s in shifts]
    versions += [(noise, noise), (b"", text), (text, b""), (text, b"hello"),
                 (bytes(2**24) + noise, bytes(2**24) + shifts[5])]
    for case, (old, new) in enumerate(versions):
        (root / "base").write_bytes(old)
        (root / "new").write_bytes(new)
        run(root, "diff", "base", "new", "patch")
        patch = (root / "patch").read_bytes()
        assert patch[-64:] == hashlib.sha256(old).digest() + hashlib.sha256(new).digest()
        if old == noise:
            assert patch[20] == 3 and len(patch) < 250
        run(root, "apply", "base", "patch", "restored")
        assert (root / "restored").read_bytes() == new
        (root / "restored").unlink()
        if case == 0:
            reject(root, patch, b"wrong command")
            reject(root, patch[:-1], b"short read", patch=True)
            reject(root, patch[:-1] + bytes([patch[-1] ^ 1]), b"file checksum mismatch", patch=True)
            reject(root, patch[:29] + bytes([patch[29] ^ 1]) + patch[30:], b"damaged block", patch=True)
            # A valid CRC cannot authorize an unbounded command table.
            malformed = frame(3, len(new), b"\xff" * 8)
            reject(root, patch[:20] + malformed[12:-32] + patch[-64:],
                   b"excessive delta command length", patch=True)
        (root / "base").write_bytes(b"?" * len(old) if old else b"?")
        reject(root, patch, b"wrong base content" if old else b"wrong base length", patch=True)
        (root / "patch").unlink()

    (root / "keep").write_bytes(b"existing data")
    (root / "archive").write_bytes(archive)
    run(root, "pack", "keep", "keep", expected=1)
    run(root, "unpack", "archive", "keep", expected=1)
    (root / "alias").symlink_to("keep")
    run(root, "unpack", "archive", "alias", expected=1)
    assert (root / "alias").is_symlink()
    assert (root / "keep").read_bytes() == b"existing data"
