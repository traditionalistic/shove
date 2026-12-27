"""Exercise the real CLI and the integrity checks for each archive mode."""

import hashlib
import math
from pathlib import Path
import random
import resource
import signal
import struct
import subprocess
import sys
import tempfile
import zlib


exe = Path(sys.argv[1]).resolve()


def run(root, *args, expected=0, preexec_fn=None):
    result = subprocess.run([exe, *args], cwd=root, capture_output=True, timeout=60, preexec_fn=preexec_fn)
    assert result.returncode == expected, (args, result.returncode, result.stderr)
    assert not list(root.glob(".shove.*"))
    return result.stderr


def limit_output():
    # Have write() report EFBIG instead of terminating the child with SIGXFSZ.
    signal.signal(signal.SIGXFSZ, signal.SIG_IGN)
    resource.setrlimit(resource.RLIMIT_FSIZE, (1 << 20, 1 << 20))


def round_trip(root, data, fast=False, experimental=False):
    source = root / "source"
    archive = root / "archive"
    decoded = root / "restored"
    source.write_bytes(data)
    options = ["--experimental"] if experimental else ["--fast"] if fast else []
    run(root, "pack", *options, source, archive)
    result = archive.read_bytes()
    assert result[:4] == (b"SHX1" if experimental else b"SHV2" if fast else b"SHV1")
    assert int.from_bytes(result[4:12], "little") == len(data)
    width = 12 << 20 if fast or experimental else 64 << 20
    pos = 12
    if experimental and len(data) > width:
        assert result[12] in (0, 1)
        if result[12]:
            width = 256 << 20
        pos += 1
    blocks = (len(data) + width - 1) // width
    assert len(result) <= len(data) + pos + 32 + 9 * blocks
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

    for data in (b"", b"x", noise, noise + shifts[3], bytes(range(256)) * 8192):
        round_trip(root, data, experimental=True)
    table = "".join(f"{i:09d},{i%223:04d}-{i%100:02d},{i%367}.0256,{i*7:05d},_\r\n"
                    for i in range(14567)).encode()
    fields = round_trip(root, table, experimental=True)
    assert fields[12] == 8 and len(fields) < 2000
    assert hashlib.sha256(fields).hexdigest() == "f8166b37a9a84d03ff3030b577f2e90b5fa0f0b85e68c7e16e870fb0e1b0b18f"
    assert fields == round_trip(root, table, experimental=True)
    reject(root, b"SHV2" + fields[4:], b"unknown fast block mode")
    reject(root, frame(8, len(table), fields[21:-35] + b"\xff" * 3, b"SHX1"), b"invalid fast stream")
    reject(root, fields[:-1] + bytes([fields[-1] ^ 1]), b"file checksum mismatch")
    # Independent readings drawn from distinct sets need no delta between rows.
    readings = random.Random(44)
    columns = "".join(",".join(f"{k*23 + readings.randrange(6)*7:04d}" for k in range(10)) + "\n"
                      for _ in range(2600)).encode()
    absolute = round_trip(root, columns, experimental=True)
    assert absolute[12] == 22
    assert hashlib.sha256(absolute).hexdigest() == "a4099bbb27c703475e4e61fcd6f266b5f8eb66fadc409b4b4580bca779975844"
    # Repeated fields with a partial last record and more than 16 distinct IDs.
    rng = random.Random(23)
    terms = [rng.randbytes(16).hex().translate(str.maketrans("0123456789", "qwertyuiop")) for _ in range(20)]
    records = "".join(" ".join(terms[rng.randrange(20)] for _ in range(7)) + "\r\n"
                      for _ in range(5000)).encode() + b"prefix"
    dictionary = round_trip(root, records, experimental=True)
    assert dictionary[12] == 23
    assert hashlib.sha256(dictionary).hexdigest() == "3d9e268b0aa8baf08569ef04a5308c1271c688f2dd5e922ab26743786861f7e7"
    # The third reading is an exact product. Both layouts retain the partial row.
    rng = random.Random(23)
    rows = bytearray()
    for i in range(95000):
        a, b = rng.randrange(100000, 999999), rng.randrange(100, 9999)
        rows.extend(f"{i:08d},{a:06d},{b:04d},{a*b:010d},{i*9000:012d},available\r\n".encode())
        if i not in (23999, 94999):
            continue
        mode = 24 if i == 23999 else 0x40 | 24
        data = bytes(rows) + b"0123,45"
        values = round_trip(root, data, experimental=True)
        assert values[12] == mode
        for invalid in (mode ^ 0x40, mode | 0x80):
            reject(root, frame(invalid, len(data), values[21:-32], b"SHX1"), b"invalid fast stream")
        reject(root, frame(mode, len(data), values[21:-35] + len(data).to_bytes(3, "little"), b"SHX1"),
               b"invalid fast stream")
    # Archived by the last encoder using 0x80, including a long run and 64 BWT starts.
    fixture = Path(__file__).resolve().parent / "data" / "shx1-fine.shx"
    run(root, "unpack", fixture, "restored")
    assert (root / "restored").read_bytes() == b"Z" + b"a" * ((4 << 20) - 1)
    (root / "restored").unlink()
    # New SHX1 streams share a model across independently decodable slices.
    letters = random.Random(29).randbytes(4 << 20).translate(bytes(97 + i % 14 for i in range(256)))
    split = round_trip(root, letters, experimental=True)
    assert split[12] == 0x40 | 4
    assert hashlib.sha256(split).hexdigest() == "51ffe32565fec942172fe745137412cc9f0b0ecad405c29c5e465935f3cd41db"
    payload = split[21:-32]
    for flag in (0x40, 0x41, 0x46, 0x52, 0xc4):
        reject(root, frame(flag, len(letters), payload, b"SHX1"), b"invalid fast stream")
    reject(root, frame(0x80 | 4, len(letters) - 1, payload, b"SHX1"), b"invalid fast stream")
    reject(root, frame(0x40 | 4, (512 << 10) - 1, payload[:128], b"SHX1"), b"invalid fast stream")
    head = 3 * (len(letters) // 65536)
    for bad in (0, 9, 0x31, 0xff):
        reject(root, frame(split[12], len(letters), payload[:head] + bytes([bad]) + payload[head+1:], b"SHX1"),
               b"invalid fast stream")
    # A later start is a valid row in the wrong chain. The block CRC is recomputed.
    wrong = payload[:3] + payload[:3] + payload[6:]
    reject(root, frame(split[12], len(letters), wrong, b"SHX1"), b"invalid fast stream")
    for bad in (payload[:head+1] + b"\x00", payload[:-3] + payload[-2:], payload[:-2] + b"x" + payload[-2:]):
        reject(root, frame(split[12], len(letters), bad, b"SHX1"))
    reject(root, frame(0x80 | 8, len(table), fields[21:-32], b"SHX1"), b"invalid fast stream")
    reject(root, frame(0x80 | 18, len(letters), b"x", b"SHX1"), b"invalid fast stream")
    # A marker outside the sampled slices must force a safe fallback.
    round_trip(root, table + b"\x1f", experimental=True)
    sample = random.Random(274).randbytes(13 << 20)
    twin = round_trip(root, sample + b"edit!" + sample, experimental=True)
    assert twin[12:14] == b"\x01\x06" and len(twin) < len(sample) + 128
    reject(root, twin[:12] + b"\x02" + twin[13:], b"invalid fast stream")
    reject(root, twin[:-1] + bytes([twin[-1] ^ 1]), b"file checksum mismatch")
    # A failed writer must propagate its error and discard the published prefix.
    (root / "twin").write_bytes(twin)
    error = run(root, "unpack", "twin", "restored", expected=1, preexec_fn=limit_output)
    assert b"writing output" in error and not (root / "restored").exists(), error
    (root / "twin").unlink()
    # Fail before the first chunk, then after a valid 16 MiB overlapping copy.
    # Both consumers must stop, and no partial result may become visible.
    for commands in (b"\x02", b"\x00\x03\x80\x80\x80\x08\x03\x00\x00\x00"):
        payload = bytes([3, len(commands)]) + commands + b"\x00\x03abc"
        bad = frame(6, 20 << 20, payload, b"SHX1")
        reject(root, bad[:12] + b"\x01" + bad[12:], b"invalid fast stream")
    narrow = round_trip(root, sample, experimental=True)
    assert narrow[12] == 0
    # No 8 KiB page survives these edits. A narrow window misses the entire second copy.
    scattered = sample + b"".join(sample[i:i+512] + b"next!" for i in range(0, len(sample), 512))
    wide = round_trip(root, scattered, experimental=True)
    assert wide[12:14] == b"\x01\x06" and len(wide) < len(sample) + len(sample) // 64
    # Many edits exercise the rANS command stream and its distance cache.
    edited = sample[:3000000] + b"".join(sample[i:i+20000] + b"next!" for i in range(0, 3000000, 20000))
    repeated = round_trip(root, edited, experimental=True)
    assert repeated[12] == 6 and len(repeated) < 3010000
    reject(root, repeated[:-33] + bytes([repeated[-33] ^ 1]) + repeated[-32:], b"damaged block")
    for broken in (b"\x00", b"\x01\x00", b"\x01\x01\x00\x00\x02AB", repeated[21:-33]):
        reject(root, frame(6, len(edited), broken, b"SHX1"))
    run(root, "pack", "--experimental", "source", expected=2)
    run(root, "unpack", "--experimental", "archive", "restored", expected=2)

    # Synthetic words, 24-bit samples and RGB triples have no file headers.
    words, audio, image = bytearray(), bytearray(b"ab"), bytearray(b"!")
    smooth = bytearray(b"ab")
    for i in range(48000):
        value = int(400000 * math.sin((i // 2) / (17 + i % 2)))
        smooth.extend(value.to_bytes(3, "little", signed=True))
        exponent = 120 + rng2.randrange(4) + rng2.randrange(4)
        words.extend(struct.pack("<H", (exponent << 7) | (rng2.getrandbits(1) << 15) | rng2.randrange(128)))
        audio.append(rng2.randrange(256))
        audio.extend(struct.pack("<h", int(3100 * math.sin((i // 2) / 17)) + rng2.randrange(16)))
        g = 100 + (i % 240) // 4 + rng2.randrange(20)
        image.extend((g + rng2.randrange(3), g, g - rng2.randrange(3)))
    for mode, data in [(18, words), (19, audio), (20, image), (21, smooth)]:
        packed = round_trip(root, data + b"x", experimental=True)
        assert packed[12] == mode, (mode, packed[12])
        if mode == 18:
            assert packed[21] == 7  # The sign bit stays with the mantissa.
        reject(root, frame(mode, len(data) + 1, b"\xff" + packed[22:-32], b"SHX1"), b"invalid fast stream")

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
