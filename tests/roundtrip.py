"""Exercise the real CLI and the integrity checks for each archive mode."""

import filecmp
import hashlib
import io
import math
from pathlib import Path
import random
import resource
import signal
import struct
import subprocess
import sys
import tarfile
import unittest
import zlib

from shove_cli import ShoveTest

MAGIC = {
    None: b"SHV1",
    "--fast": b"SHV2",
    "--experimental": b"SHX1",
    "--auto": b"SHV3",
    "--max": b"SHV3",
    "--ultra": b"SHV4",
}


def limit_output():
    # Have write() report EFBIG instead of terminating the child with SIGXFSZ.
    signal.signal(signal.SIGXFSZ, signal.SIG_IGN)
    resource.setrlimit(resource.RLIMIT_FSIZE, (1 << 20, 1 << 20))


def frame(mode, size, payload, magic=b"SHV1"):
    check = zlib.crc32(payload, mode)
    return struct.pack("<4sQBII", magic, size, mode, len(payload), check) + payload + bytes(32)


def tarball(count=128):
    archive = io.BytesIO()
    rng = random.Random(9223)
    with tarfile.open(fileobj=archive, mode="w", format=tarfile.USTAR_FORMAT) as tar:
        for i in range(count):
            name = f"sub{(i // 8) % 4}/test-{i:03d}." + ("bin" if i % 2 else "txt")
            entry = tarfile.TarInfo(name)
            content = rng.randbytes(127 + i) if i % 2 else f"id={i}\ncount={i % 7}\n".encode() * 12
            entry.size = len(content)
            tar.addfile(entry, io.BytesIO(content))
    return archive.getvalue()


def bitmap(width=197, height=153, bits=24, seed=729, colors=0):
    rng = random.Random(seed)
    channels = bits // 8
    stride = (width * channels + 3) & ~3
    gap = rng.randbytes(1024 if bits == 8 else 23)
    trailer = b"end of bitmap"
    offset = 54 + len(gap)
    size = stride * abs(height)
    data = bytearray(struct.pack("<2sIII", b"BM", offset + size + len(trailer), 0, offset))
    data.extend(struct.pack("<IiiHHIIiiII", 40, width, height, 1, bits, 0, size, 0, 0, 0, 0))
    data.extend(gap)
    palette = [rng.randbytes(channels) for _ in range(colors)]
    for y in range(abs(height)):
        for x in range(width):
            if palette:
                data.extend(rng.choice(palette))
                continue
            luma = (y // 2 + x // 3 + rng.randrange(9)) & 255
            data.append(luma)
            if channels > 1:
                data.extend(((luma + rng.randrange(4)) & 255, (luma - rng.randrange(3)) & 255))
            if channels == 4:
                data.append((x // 7) * 4 & 255)
        data.extend(rng.randbytes(stride - width * channels))
    return bytes(data) + trailer


class ArchiveTests(ShoveTest):
    @classmethod
    def setUpClass(cls):
        rng = random.Random(9)
        noise = rng.randbytes(10000)
        shifts = [
            (int.from_bytes(noise, "little") >> n).to_bytes(len(noise), "little") for n in range(8)
        ]
        waveform = b"".join(
            struct.pack("<h", int(1300 * math.cos(i / 100)) + rng.randint(-2, 2)) for i in range(12000)
        )
        points = "".join(
            f"[{1234 + i * 11:05d}.{i * 22423 % 1000000:06d},-{474151 + i:07d}.{i * 53 % 1000000:06d}]\n"
            for i in range(1300)
        ).encode()
        text = "".join(f"Строка {i}, номер {i % 13}.\n" for i in range(750)).encode()
        stereo = b"".join(
            struct.pack(
                "<hh",
                int(7000 * math.cos(i / 4)) + rng.randint(-8, 8),
                int(6100 * math.sin(i / 4)) + rng.randint(-8, 8),
            )
            for i in range(16000)
        )
        cls.noise, cls.shifts = noise, shifts
        cls.waveform, cls.points = waveform, points
        cls.text, cls.stereo = text, stereo

    def round_trip(self, data, mode=None):
        self.source.write_bytes(data)
        flags = [mode] if mode else []
        self.invoke("pack", *flags, self.source, self.archive)
        result = self.archive.read_bytes()
        self.check_archive(result, mode, data)
        self.invoke("unpack", self.archive, self.restored)
        self.assertEqual(self.restored.read_bytes(), data)
        self.archive.unlink()
        self.restored.unlink()
        return result

    def check_archive(self, result, mode, data):
        self.assertEqual(result[:4], MAGIC[mode])
        self.assertEqual(int.from_bytes(result[4:12], "little"), len(data))
        width = {b"SHV1": 64, b"SHV3": 128, b"SHV4": 128}.get(result[:4], 12) << 20
        pos = 12
        if mode == "--experimental" and len(data) > width:
            self.assertIn(result[12], (0, 1))
            if result[12]:
                width = 256 << 20
            pos += 1
        blocks = (len(data) + width - 1) // width
        self.assertLessEqual(len(result), len(data) + pos + 32 + 9 * blocks)
        for _ in range(blocks):
            kind, stored, crc = struct.unpack_from("<BII", result, pos)
            pos += 9
            self.assertEqual(zlib.crc32(result[pos : pos + stored], kind), crc)
            pos += stored
        self.assertEqual(pos, len(result) - 32)
        self.assertEqual(result[-32:], hashlib.sha256(data).digest())

    def reject(self, data, reason=b"", patch=False):
        (self.root / "corrupt").write_bytes(data)
        command = ("apply", "base") if patch else ("unpack",)
        message = self.invoke(*command, "corrupt", "restored", expected=1)
        self.assertIn(reason, message)
        self.assertFalse(self.restored.exists())

    def check_vector(self, data, digest):
        self.assertEqual(hashlib.sha256(data).hexdigest(), digest)

    def test_dense_modes(self):
        self.assertEqual(self.round_trip(self.noise)[12], 0)
        for shifted in self.shifts:
            self.assertEqual(self.round_trip(self.noise + shifted)[12], 1)
        self.assertEqual(self.round_trip(self.waveform + b"!")[12], 16)
        self.assertEqual(
            self.round_trip(self.points + b" -00.0 0.99999999999999999 1234567890123456789")[12], 33
        )
        archive = self.round_trip(self.text)
        self.assertEqual(archive[12], 2)
        self.check_vector(archive, "1096bee6e206f6e0cb1603c33f673eb7ce976adecbf2d3629426976247383273")
        self.assertEqual(self.round_trip(self.text), archive)
        for data in (b"", b"x", bytes(range(256))):
            self.round_trip(data)
        large = self.round_trip(bytes(2**26) + b"trailing block")
        self.reject(large[:-33] + bytes([large[-33] ^ 1]) + large[-32:], b"damaged block")

    def test_damaged_dense_archive(self):
        archive = self.round_trip(self.text)
        for pos in (0, 4, 12, 13, 17, 21, len(archive) - 1):
            broken = bytearray(archive)
            broken[pos] ^= 1
            self.reject(broken)
        self.reject(archive[:-1], b"short read")
        self.reject(archive[:22], b"truncated archive")
        self.reject(archive + b"more", b"extra data")
        self.reject(frame(255, 8, b"x"), b"unknown block mode")
        self.reject(frame(1, 20, b"\x17\x08"), b"bad copy distance")
        self.reject(frame(1, 32, b"\x80" * 6), b"invalid variable-length integer")
        self.reject(frame(1, 32, b"\x80\x00"), b"invalid variable-length integer")
        self.reject(frame(1, 8, b"\x12"), b"copy exceeds block")
        self.reject(frame(2, 8, b"x"), b"truncated range stream")
        self.reject(frame(2, len(self.text), archive[21:-32] + b"x"), b"invalid range terminator")
        self.reject(frame(3, 8, b""), b"missing reference block")
        self.reject(frame(0, 2**64 - 1, b"x"), b"truncated archive")

    def test_fast_modes(self):
        for data in (
            b"",
            b"x",
            bytes(range(256)),
            b"ab" * 7,
            b"abc" * 4096 + b"ab",
            self.noise,
            self.noise + self.shifts[5],
        ):
            self.round_trip(data, "--fast")
        self.assertEqual(self.round_trip(self.noise, "--fast")[12], 0)
        self.assertEqual(self.round_trip(bytes(65536), "--fast")[12], 1)
        fast = self.round_trip(self.text + b"!", "--fast")
        self.assertTrue(fast[12] == 4 and len(fast) < len(self.text) // 4)
        self.check_vector(fast, "55b7b5ac51ecf077d93b2fcd5fb487cbf9a732526f6e15b4fc0c427a2beac911")
        self.assertEqual(self.round_trip(self.text + b"!", "--fast"), fast)
        numeric = self.round_trip(self.waveform + b"!", "--fast")
        self.assertEqual(numeric[12], 5)
        self.assertEqual(self.round_trip(self.stereo, "--fast")[12], 5)
        # A 514-byte period is beyond the short-copy search and looks like a signal.
        table = b"".join(struct.pack("<H", i) for i in range(257)) * 256
        self.assertEqual(self.round_trip(table, "--fast")[12], 4)
        self.assertEqual(self.round_trip(self.points + b"!", "--fast")[-34:-32], struct.pack("<H", 1026))
        branch = b"".join(
            b"\xe8" + struct.pack("<i", 1000000 - 9 * i) + b"\x0f\x1f\x44\x33" for i in range(20000)
        )
        self.assertEqual(self.round_trip(branch + b"\xe9\xe8\0\xff\x80", "--fast")[-34:-32], b"\1\0")
        rng = random.Random(12)
        rows = b"".join(
            struct.pack("<II", i * 32, i * 64 + rng.randrange(3)) + b"X" * 8 for i in range(4096)
        )
        mixed = rng.randbytes(98304) + rows + rng.randbytes(98304) + b"!"
        tiled = self.round_trip(mixed, "--fast")
        self.assertEqual(tiled[-34:-32], struct.pack("<H", 513))
        self.reject(fast[:-1] + bytes([fast[-1] ^ 1]), b"file checksum mismatch")
        self.reject(fast + b"x", b"extra data")
        self.reject(b"SHD2" + fast[4:], b"unsupported format")
        self.reject(b"SHV1" + fast[4:], b"unknown block mode")
        archive = self.round_trip(self.text)
        self.reject(b"SHV2" + archive[4:], b"unknown fast block mode")

        # Recompute the CRC so the decoder sees the malformed payload.
        def malformed(original, payload):
            size = struct.unpack_from("<Q", original, 4)[0]
            self.reject(frame(original[12], size, payload, b"SHV2"), b"invalid fast stream")

        payload = fast[21:-32]
        malformed(fast, bytes(3) + payload[3:])  # invalid BWT starting row
        malformed(fast, payload[:4] + payload[5:6] + payload[5:])  # duplicate queue entry
        tables = 5 + payload[3]
        malformed(fast, payload[:tables] + b"\xff" + payload[tables + 1 :])
        malformed(fast, payload[:-4] + payload[-2:])  # truncated rANS stream
        malformed(fast, payload[:-2] + b"\xff\xff")  # unsupported transform
        malformed(fast, payload[:-2] + b"xx" + payload[-2:])  # unused entropy bytes
        malformed(tiled, tiled[21:-35] + b"\xff" + tiled[-34:-32])
        malformed(numeric, b"\0\0" + numeric[23:-32])
        malformed(numeric, numeric[21:24] + b"\xff\x7f" + numeric[26:-32])

    def test_fast_multiblock(self):
        multi = self.round_trip(bytes(12 << 20) + b"trailing block!", "--fast")
        self.check_vector(multi, "8f5d554c5ff04a810579932ffbbb69acfc27bbc020d1680fa2c189e93f3f04ac")
        # Break a chain inside the second group using a valid row and a fresh CRC.
        second = 21 + struct.unpack_from("<I", multi, 13)[0]
        self.assertTrue(multi[12] == 1 and multi[second] == 4)
        broken = bytearray(multi)
        start = second + 9
        row = start + 21 * 3
        broken[row : row + 3] = broken[row - 3 : row]
        struct.pack_into("<I", broken, second + 5, zlib.crc32(broken[start:-32], 4))
        self.reject(broken, b"invalid fast stream")
        self.reject(multi[:-33] + bytes([multi[-33] ^ 1]) + multi[-32:], b"damaged block")

    def test_arguments(self):
        self.invoke("pack", "--bad", "source", "archive", expected=2)
        self.invoke("apply", "patch", "output", expected=2)
        self.invoke("bad", expected=2)
        self.invoke(expected=2)
        version = subprocess.check_output([self.exe, "--version"])
        self.assertRegex(version, rb"^shove [0-9]+\.[0-9]+\.[0-9]+\n\Z")
        self.invoke("--version", "extra", expected=2)
        help_text = subprocess.check_output([self.exe, "--help"])
        self.assertEqual(subprocess.check_output([self.exe, "-h"]), help_text)
        self.assertIn(b"--version", help_text)
        for command in ("pack", "unpack", "diff", "apply"):
            self.assertIn(f"shove {command} ".encode(), help_text)
        flags = [mode for mode in MAGIC if mode]
        for flag in flags:
            self.assertIn(flag.encode(), help_text)
            self.invoke("pack", flag, "source", expected=2)
            self.invoke("unpack", flag, "archive", "restored", expected=2)
            self.invoke("diff", flag, "base", "source", "patch", expected=2)
            self.invoke("apply", flag, "base", "patch", "output", expected=2)
            for other in flags:
                self.invoke("pack", flag, other, "source", "archive", expected=2)
        (self.root / "--max").write_bytes(self.text)
        self.invoke("pack", "--auto", "--", "--max", "archive")
        self.invoke("unpack", "archive", "restored")
        self.assertEqual(self.restored.read_bytes(), self.text)

    def test_adaptive_choices(self):
        for data in (
            b"",
            b"x",
            b"a" * 12,
            b"a" * 13,
            self.noise,
            self.noise + self.shifts[5],
            self.waveform,
            self.points,
            self.text,
        ):
            auto = self.round_trip(data, "--auto")
            best = self.round_trip(data, "--max")
            self.assertLessEqual(len(self.round_trip(data, "--ultra")), len(best))
            self.assertLessEqual(len(best), len(auto))
            self.assertLessEqual(len(best), len(self.round_trip(data)))

        # A regular table makes the centre probe and a full comparison choose SHX1.
        table = "".join(
            f"{i:09d},{i%223:04d}-{i%100:02d},{i%367}.0256,{i*7:05d},_\r\n" for i in range(140000)
        ).encode()
        auto = self.round_trip(table, "--auto")
        self.assertEqual(auto[12], 0x80 | 24)
        self.assertEqual(auto, self.round_trip(table, "--max"))
        self.assertEqual(auto[21:], self.round_trip(table, "--experimental")[21:])

    def test_adaptive_models(self):
        words = (
            "абракадабра первый второй текст точка большой статья круг задача условия сжатия "
            "проверяет вход файл слово слова он она другое когда тем речь текст большой город"
        )
        text = " ".join(random.Random(57).choices(words.split(), k=2500)).encode()
        rng = random.Random(56)
        code = bytearray()
        for i in range(8192):
            code.append(0xE8 + i % 2)
            code.extend(struct.pack("<i", rng.randrange(32) * 1024 - len(code) - 4))
            code.extend((0x90 + i % 5, rng.randrange(7), rng.randrange(255)))
        rng = random.Random(137)
        records = bytearray()
        for i in range(4096):
            step = rng.randrange(1, 21)
            records.extend(struct.pack("<IBB", i * step, rng.randrange(256), step))
        for data, mode, digest, neural_digest in (
            (
                text,
                5,
                "ee2551367d86892d2b6d13593ffaeeb02709434a4c865a46df51335bd849d688",
                "57e78b86d7f51d9c4c4336e9325d428d234003f5fba268525d035fc34b15b307",
            ),
            (
                code,
                6,
                "9a028d8495244fa32537d4b7e3fa408ec2f062e476903a9739d7311a2220d186",
                "7473cbb18d173dbe30a385c032036821c8f901ea8f7507a2a4e83dfeb7528ea8",
            ),
            (
                records,
                7,
                "3b5f090bcd401d29bdb4fcbbe620ad456e5270f2308ef347803cb458a47d5aef",
                "78d24d031dbeba6d207b1767331ef3c780daf30d61bc21a74f193820625f3c8b",
            ),
        ):
            archive = self.round_trip(data, "--max")
            self.assertEqual(archive[12], mode)
            self.assertLess(len(archive), len(self.round_trip(data, "--auto")))
            self.check_vector(archive, digest)
            self.assertEqual(archive, self.round_trip(data, "--max"))
            self.reject(frame(mode, len(data), archive[21:-32] + b"x", b"SHV3"), b"invalid range")
            self.reject(b"SHV1" + archive[4:], b"unknown block mode")

            ultra = self.round_trip(data, "--ultra")
            self.assertEqual(ultra[12], mode + 3)
            self.check_vector(ultra, neural_digest)
            self.assertLess(len(ultra), len(archive))
            self.reject(b"SHV3" + ultra[4:], b"unknown block mode")
            self.reject(frame(mode + 3, len(data), ultra[21:-32] + b"x", b"SHV4"), b"invalid range")
            if mode == 5:
                self.reject(frame(11, len(data), ultra[21:-32], b"SHV4"), b"invalid TAR layout")

    def test_ultra_layouts(self):
        # A TAR longer than 256 KiB exercises both changes in the neural learning rate.
        for data, mode, digest in (
            (tarball(320), 11, "7fc0ef6290e7b650b87bb73bb64ea692edca1894927b30ab6e2220b2ca8d35fb"),
            (bitmap(), 12, "7684911d5df69f56dfdfb08ea1159fafd05edcd8efb287a1196fd8e59b9c35c5"),
        ):
            archive = self.round_trip(data, "--ultra")
            self.assertEqual(archive[12], mode)
            self.check_vector(archive, digest)
            self.assertLess(len(archive), len(self.round_trip(data, "--max")))
            self.reject(b"SHV3" + archive[4:], b"unknown block mode")
            self.reject(frame(mode, len(data), archive[21:-32] + b"x", b"SHV4"))

    def test_ultra_invalid_headers(self):
        data = bitmap()
        archive = self.round_trip(data, "--ultra")
        for index in (0, 1, 3, 11, 15, 19, 23, 27, 29, 31):
            payload = bytearray(archive[21:-32])
            payload[index] ^= 0x80
            self.reject(frame(12, len(data), payload, b"SHV4"))
        self.reject(frame(14, 128, bytes(4), b"SHV4"), b"unknown block mode")
        padded = bytearray(tarball())
        padded[1000:1024] = bytes(range(24))
        self.assertEqual(self.round_trip(padded, "--ultra")[12], 11)
        padded[148] ^= 1
        self.assertNotEqual(self.round_trip(padded, "--ultra")[12], 11)
        for data in (
            bitmap(143, -51, 32),
            bitmap(159, -75, 8),
            bitmap(91, 37, 24)[:-3],
            tarball()[:-1536],
        ):
            self.round_trip(data, "--ultra")

    def test_ultra_mixed_bitmaps(self):
        image = bitmap()
        for prefix, suffix in ((self.text, b"tail"), (b"", self.text), (self.noise, b"")):
            data = prefix + image + suffix
            packed = self.round_trip(data, "--ultra")
            self.assertEqual(packed[12], 13)
            self.assertLessEqual(len(packed), len(self.round_trip(data, "--max")))
            self.reject(b"SHV3" + packed[4:], b"unknown block mode")
            for damaged in (b"\x00\x00", b"\xff" * 6, packed[21:-33], packed[21:-32] + b"x"):
                self.reject(frame(13, len(data), damaged, b"SHV4"))

    def test_ultra_palettes(self):
        rgb = bitmap(117, -65, 24, colors=37)
        rgba = bitmap(113, 111, 32, colors=256)
        for data in (rgb, rgba):
            archive = self.round_trip(data, "--ultra")
            self.assertEqual((archive[12], archive[21]), (12, 2))
            self.assertLess(len(archive), len(data) // 2)
            self.reject(frame(12, len(data), archive[21:-33], b"SHV4"))
        # A one-color table allows index 0 only, even in a raw index stream.
        offset = int.from_bytes(rgba[10:14], "little")
        tail = rgba[offset + 113 * 111 * 4 :]
        palette = b"\x02" + rgba[:offset] + tail + b"\0" + rgba[offset : offset + 4]
        invalid = palette + b"\x01" + bytes(113 * 111 - 1)
        self.reject(frame(12, len(rgba), invalid, b"SHV4"), b"invalid fast stream")
        images = rgb + bitmap(121, -43) + rgba
        archive = self.round_trip(images, "--ultra")
        self.assertEqual((archive[12], archive[21]), (12, 3))
        self.check_vector(archive, "3663f400fa43f8e732309cc218ad8752f5db0adf6a6beb229bfda8f653ffb278")
        payload = archive[21:-32]
        for damaged in (payload[:-1], payload + b"x", b"\x03\x00", b"\x03\x01\x03"):
            self.reject(frame(12, len(images), damaged, b"SHV4"))
        mixed = self.round_trip(b"start" + images + b"end", "--ultra")
        self.assertEqual(mixed[12], 13)

    def test_adaptive_bitmap(self):
        # Nonstandard row width. Neither a filename nor an image header is available.
        rows = bytearray()
        for y in range(256):
            row = 0
            for x in range(67 * 8):
                inside = (x - 170) ** 2 + (y - 128) ** 2 < (100 + y // 4) ** 2
                stripe = (x + y // 2) % 127 < 6 or (x // 7) % 7 == 1 and y // 31 % 2 == 1
                row = 2 * row + int(inside or stripe)
            rows.extend(row.to_bytes(67, "big"))
        archive = self.round_trip(rows, "--auto")
        self.assertEqual(archive[12], 4)
        self.assertEqual(archive[21:23], struct.pack("<H", 67))
        self.assertEqual(self.round_trip(rows, "--max"), archive)
        self.check_vector(archive, "3663a41ab114f7287424372d2e4e139a8557ac7dc57c3ed04d353dfcb3645a28")
        self.reject(frame(4, len(rows), archive[21:-32] + b"x", b"SHV3"), b"invalid range")
        for stride in (0, 1, 15, 65, 4096):
            payload = struct.pack("<H", stride) + archive[23:-32]
            self.reject(frame(4, len(rows), payload, b"SHV3"), b"invalid bitmap stride")

    def test_adaptive_boundaries(self):
        # One byte past the 128 MiB limit gives two unequal four-byte-aligned starts.
        n = (128 << 20) + 1
        with self.source.open("wb") as stream:
            stream.truncate(n)
        self.invoke("pack", "--max", "source", "archive")
        archive = self.archive.read_bytes()
        self.assertEqual(archive[:12], struct.pack("<4sQ", b"SHV3", n))
        pos = 12
        for width in ((64 << 20) + 4, (64 << 20) - 3):
            mode, size, crc = struct.unpack_from("<BII", archive, pos)
            self.assertEqual((mode, size), (1, 7))
            data = archive[pos + 9 : pos + 9 + size]
            self.assertEqual(zlib.crc32(data, mode), crc)
            token = sum((b & 127) << (7 * i) for i, b in enumerate(data[2:-1]))
            self.assertEqual(token, 2 * (width - 2) + 1)
            pos += 9 + size
        self.assertEqual(pos, len(archive) - 32)
        self.invoke("unpack", "archive", "restored")
        self.assertTrue(filecmp.cmp(self.source, self.restored, shallow=False))
        self.restored.unlink()
        self.reject(archive[:-33] + bytes([archive[-33] ^ 1]) + archive[-32:], b"damaged block")
        self.invoke("pack", "--ultra", "source", "second")
        self.assertEqual((self.root / "second").read_bytes(), b"SHV4" + archive[4:])
        self.invoke("unpack", "second", "restored")
        self.assertTrue(filecmp.cmp(self.source, self.restored, shallow=False))

    def test_damaged_adaptive_archive(self):
        for mode in (0x80, 0x81, 0x82, 0x83):
            self.reject(frame(mode, 12, b"x", b"SHV3"), b"invalid SHV3 mode")
        self.reject(frame(3, 32, b"", b"SHV3"), b"missing reference block")
        self.reject(frame(4, 256, bytes(5), b"SHV3"), b"short bitmap")
        self.reject(frame(4, 112, b"\x10\0" + bytes(4), b"SHV3"), b"invalid bitmap stride")
        for mode in (5, 6, 7):
            self.reject(frame(mode, 128 << 20, b"x", b"SHV3"), b"truncated range")
        self.reject(frame(0x86, 21, b"\x00", b"SHV3"), b"invalid fast stream")
        self.reject(frame(0xC4, 32, b"x", b"SHV3"), b"invalid fast stream")
        self.reject(frame(0x84, 13 << 20, b"x", b"SHV3"), b"invalid fast stream")
        self.reject(frame(8, 32, b"123", b"SHV3"), b"unknown block mode")
        archive = self.round_trip(self.text, "--auto")
        self.reject(archive[:-1] + bytes([archive[-1] ^ 1]), b"file checksum mismatch")
        self.reject(archive + b"x", b"extra data")
        (self.root / "base").write_bytes(b"")
        self.reject(archive, b"wrong command", patch=True)

    def test_experimental_fields(self):
        for data in (b"", b"x", self.noise, self.noise + self.shifts[3], bytes(range(256)) * 8192):
            self.round_trip(data, "--experimental")
        table = "".join(
            f"{i:09d},{i%223:04d}-{i%100:02d},{i%367}.0256,{i*7:05d},_\r\n" for i in range(14567)
        ).encode()
        fields = self.round_trip(table, "--experimental")
        self.assertTrue(fields[12] == 8 and len(fields) < 2000)
        self.check_vector(fields, "f8166b37a9a84d03ff3030b577f2e90b5fa0f0b85e68c7e16e870fb0e1b0b18f")
        self.assertEqual(fields, self.round_trip(table, "--experimental"))
        self.reject(b"SHV2" + fields[4:], b"unknown fast block mode")
        self.reject(frame(8, len(table), fields[21:-35] + b"\xff" * 3, b"SHX1"), b"invalid fast stream")
        self.reject(fields[:-1] + bytes([fields[-1] ^ 1]), b"file checksum mismatch")
        self.reject(frame(0x80 | 8, len(table), fields[21:-32], b"SHX1"), b"invalid fast stream")
        # A marker outside the sampled slices must force a safe fallback.
        self.round_trip(table + b"\x1f", "--experimental")
        # Independent readings drawn from distinct sets need no delta between rows.
        readings = random.Random(44)
        columns = "".join(
            ",".join(f"{k*23 + readings.randrange(6)*7:04d}" for k in range(10)) + "\n"
            for _ in range(2600)
        ).encode()
        absolute = self.round_trip(columns, "--experimental")
        self.assertEqual(absolute[12], 22)
        self.check_vector(absolute, "a4099bbb27c703475e4e61fcd6f266b5f8eb66fadc409b4b4580bca779975844")

    def test_field_dictionary(self):
        rng = random.Random(23)
        terms = [
            rng.randbytes(16).hex().translate(str.maketrans("0123456789", "qwertyuiop"))
            for _ in range(20)
        ]
        records = (
            "".join(
                " ".join(terms[rng.randrange(20)] for _ in range(7)) + "\r\n" for _ in range(5000)
            ).encode()
            + b"prefix"
        )
        dictionary = self.round_trip(records, "--experimental")
        self.assertEqual(dictionary[12], 23)
        self.check_vector(dictionary, "3d9e268b0aa8baf08569ef04a5308c1271c688f2dd5e922ab26743786861f7e7")

    def test_numeric_columns(self):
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
            values = self.round_trip(data, "--experimental")
            self.assertEqual(values[12], mode)
            for invalid in (mode ^ 0x40, mode | 0x80):
                self.reject(frame(invalid, len(data), values[21:-32], b"SHX1"), b"invalid fast stream")
            self.reject(
                frame(mode, len(data), values[21:-35] + len(data).to_bytes(3, "little"), b"SHX1"),
                b"invalid fast stream",
            )

    def test_legacy_shx1(self):
        # Archived by the last encoder using 0x80, including a long run and 64 BWT starts.
        fixture = Path(__file__).resolve().parent / "data" / "shx1-fine.shx"
        self.invoke("unpack", fixture, "restored")
        self.assertEqual(self.restored.read_bytes(), b"Z" + b"a" * ((4 << 20) - 1))
        self.restored.unlink()

    def test_striped_shx1(self):
        letters = random.Random(29).randbytes(4 << 20).translate(bytes(97 + i % 14 for i in range(256)))
        split = self.round_trip(letters, "--experimental")
        self.assertEqual(split[12], 0x40 | 4)
        self.check_vector(split, "51ffe32565fec942172fe745137412cc9f0b0ecad405c29c5e465935f3cd41db")
        payload = split[21:-32]
        for flag in (0x40, 0x41, 0x46, 0x52, 0xC4):
            self.reject(frame(flag, len(letters), payload, b"SHX1"), b"invalid fast stream")
        self.reject(frame(0x80 | 4, len(letters) - 1, payload, b"SHX1"), b"invalid fast stream")
        self.reject(frame(0x40 | 4, (512 << 10) - 1, payload[:128], b"SHX1"), b"invalid fast stream")
        head = 3 * (len(letters) // 65536)
        for bad in (0, 9, 0x31, 0xFF):
            self.reject(
                frame(
                    split[12], len(letters), payload[:head] + bytes([bad]) + payload[head + 1 :], b"SHX1"
                ),
                b"invalid fast stream",
            )
        # A later start is a valid row in the wrong chain. The block CRC is recomputed.
        wrong = payload[:3] + payload[:3] + payload[6:]
        self.reject(frame(split[12], len(letters), wrong, b"SHX1"), b"invalid fast stream")
        for bad in (
            payload[: head + 1] + b"\x00",
            payload[:-3] + payload[-2:],
            payload[:-2] + b"x" + payload[-2:],
        ):
            self.reject(frame(split[12], len(letters), bad, b"SHX1"))
        self.reject(frame(0x80 | 18, len(letters), b"x", b"SHX1"), b"invalid fast stream")

    def test_wide_frames(self):
        sample = random.Random(274).randbytes(13 << 20)
        twin = self.round_trip(sample + b"edit!" + sample, "--experimental")
        self.assertTrue(twin[12:14] == b"\x01\x06" and len(twin) < len(sample) + 128)
        automatic = self.round_trip(sample + b"edit!" + sample, "--auto")
        self.assertEqual(automatic[12], 0x80 | 6)
        self.assertEqual(automatic[21:], twin[22:])
        self.reject(twin[:12] + b"\x02" + twin[13:], b"invalid fast stream")
        self.reject(twin[:-1] + bytes([twin[-1] ^ 1]), b"file checksum mismatch")
        (self.root / "twin").write_bytes(twin)
        error = self.invoke("unpack", "twin", "restored", expected=1, preexec_fn=limit_output)
        self.assertTrue(b"writing output" in error and not self.restored.exists(), error)
        (self.root / "twin").unlink()
        # Fail before the first chunk and after a valid 16 MiB overlapping copy.
        for commands in (b"\x02", b"\x00\x03\x80\x80\x80\x08\x03\x00\x00\x00"):
            payload = bytes([3, len(commands)]) + commands + b"\x00\x03abc"
            bad = frame(6, 20 << 20, payload, b"SHX1")
            self.reject(bad[:12] + b"\x01" + bad[12:], b"invalid fast stream")
        narrow = self.round_trip(sample, "--experimental")
        self.assertEqual(narrow[12], 0)
        # No 8 KiB page survives these edits. A narrow window misses the entire second copy.
        scattered = sample + b"".join(sample[i : i + 512] + b"next!" for i in range(0, len(sample), 512))
        wide = self.round_trip(scattered, "--experimental")
        self.assertTrue(wide[12:14] == b"\x01\x06" and len(wide) < len(sample) + len(sample) // 64)
        edited = sample[:3000000] + b"".join(
            sample[i : i + 20000] + b"next!" for i in range(0, 3000000, 20000)
        )
        repeated = self.round_trip(edited, "--experimental")
        self.assertTrue(repeated[12] == 6 and len(repeated) < 3010000)
        self.reject(repeated[:-33] + bytes([repeated[-33] ^ 1]) + repeated[-32:], b"damaged block")
        for broken in (b"\x00", b"\x01\x00", b"\x01\x01\x00\x00\x02AB", repeated[21:-33]):
            self.reject(frame(6, len(edited), broken, b"SHX1"))

    def test_media_layouts(self):
        rng = random.Random(12)
        words, audio, image = bytearray(), bytearray(b"ab"), bytearray(b"!")
        smooth = bytearray(b"ab")
        for i in range(48000):
            value = int(400000 * math.sin((i // 2) / (17 + i % 2)))
            smooth.extend(value.to_bytes(3, "little", signed=True))
            exponent = 120 + rng.randrange(4) + rng.randrange(4)
            words.extend(
                struct.pack("<H", (exponent << 7) | (rng.getrandbits(1) << 15) | rng.randrange(128))
            )
            audio.append(rng.randrange(256))
            audio.extend(struct.pack("<h", int(3100 * math.sin((i // 2) / 17)) + rng.randrange(16)))
            g = 100 + (i % 240) // 4 + rng.randrange(20)
            image.extend((g + rng.randrange(3), g, g - rng.randrange(3)))
        for mode, data in [(18, words), (19, audio), (20, image), (21, smooth)]:
            packed = self.round_trip(data + b"x", "--experimental")
            self.assertEqual(packed[12], mode, (mode, packed[12]))
            if mode == 18:
                self.assertEqual(packed[21], 7)  # The sign bit stays with the mantissa.
            self.reject(
                frame(mode, len(data) + 1, b"\xff" + packed[22:-32], b"SHX1"), b"invalid fast stream"
            )

    def test_patches(self):
        versions = [(self.noise, s[:4755] + b"changed" + s[4755:]) for s in self.shifts]
        versions += [
            (self.noise, self.noise),
            (b"", self.text),
            (self.text, b""),
            (self.text, b"hello"),
            (bytes(2**24) + self.noise, bytes(2**24) + self.shifts[5]),
        ]
        for case, (old, new) in enumerate(versions):
            (self.root / "base").write_bytes(old)
            (self.root / "new").write_bytes(new)
            self.invoke("diff", "base", "new", "patch")
            patch = (self.root / "patch").read_bytes()
            self.assertEqual(patch[-64:], hashlib.sha256(old).digest() + hashlib.sha256(new).digest())
            if old == self.noise:
                self.assertTrue(patch[20] == 3 and len(patch) < 250)
            self.invoke("apply", "base", "patch", "restored")
            self.assertEqual(self.restored.read_bytes(), new)
            self.restored.unlink()
            if case == 0:
                self.reject(patch, b"wrong command")
                self.reject(patch[:-1], b"short read", patch=True)
                self.reject(patch[:-1] + bytes([patch[-1] ^ 1]), b"file checksum mismatch", patch=True)
                self.reject(
                    patch[:29] + bytes([patch[29] ^ 1]) + patch[30:], b"damaged block", patch=True
                )
                # A valid CRC cannot authorize an unbounded command table.
                malformed = frame(3, len(new), b"\xff" * 8)
                self.reject(
                    patch[:20] + malformed[12:-32] + patch[-64:],
                    b"excessive delta command length",
                    patch=True,
                )
            (self.root / "base").write_bytes(b"?" * len(old) if old else b"?")
            self.reject(patch, b"wrong base content" if old else b"wrong base length", patch=True)
            (self.root / "patch").unlink()

    def test_existing_destination(self):
        archive = self.round_trip(self.text)
        (self.root / "keep").write_bytes(b"existing data")
        (self.root / "archive").write_bytes(archive)
        self.invoke("pack", "keep", "keep", expected=1)
        self.invoke("unpack", "archive", "keep", expected=1)
        (self.root / "alias").symlink_to("keep")
        self.invoke("unpack", "archive", "alias", expected=1)
        self.assertTrue((self.root / "alias").is_symlink())
        self.assertEqual((self.root / "keep").read_bytes(), b"existing data")


if __name__ == "__main__":
    ArchiveTests.exe = Path(sys.argv.pop(1)).resolve()
    unittest.main()
