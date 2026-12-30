"""Build independent SHS1 fixtures and exercise the directory interface."""

import hashlib
import os
from pathlib import Path
import random
import shutil
import stat
import struct
import subprocess
import sys
import unittest
import zlib

from roundtrip import MAGIC, limit_output
from shove_cli import ShoveTest


def varint(n):
    value = bytearray()
    while n >= 128:
        value.append(n & 127 | 128)
        n >>= 7
    value.append(n)
    return bytes(value)


def entry(parent, name, size=None, executable=False):
    item = varint(parent) + varint(len(name)) + name
    return item if size is None else item + varint(2 * size + executable)


def solid(catalog, payload=b"", magic=b"SHV1"):
    def block(data):
        return struct.pack("<BII", 0, len(data), zlib.crc32(data)) + data

    header = struct.pack("<4s4sQI", b"SHS1", magic, len(payload), len(catalog))
    checksum = hashlib.sha256(b"SHS1" + catalog + payload).digest()
    return header + block(catalog) + (block(payload) if payload else b"") + checksum


def tree(root):
    def info(path):
        if path.is_dir():
            return None
        return hashlib.sha256(path.read_bytes()).digest(), bool(path.stat().st_mode & stat.S_IXUSR)

    return {path.relative_to(root): info(path) for path in root.rglob("*")}


class SolidTests(ShoveTest):
    def setUp(self):
        super().setUp()
        self.source.mkdir()

    def reject(self, data, message=b""):
        self.archive.write_bytes(data)
        error = self.invoke("unpack", "archive", "restored", expected=1)
        self.assertIn(message, error)
        self.assertFalse(self.restored.exists())

    def round_trip(self, mode=None):
        self.invoke("pack", *([mode] if mode else []), "source/", "archive")
        encoded = self.archive.read_bytes()
        self.assertEqual(encoded[:8], b"SHS1" + MAGIC[mode])
        self.invoke("unpack", "archive", "restored/")
        self.assertEqual(tree(self.source), tree(self.restored))
        shutil.rmtree(self.restored)
        self.archive.unlink()
        return encoded

    def test_tree(self):
        (self.source / "empty" / "nested").mkdir(parents=True)
        (self.source / "empty" / "file").touch()
        (self.source / "тест").mkdir()
        (self.source / "тест" / "ファイル\nx").write_bytes(b"hello world\n" * 902)
        (self.source / "тест" / ".hidden").write_bytes(bytes(range(256)))
        (self.source / "a.sh").write_bytes(b"#!/bin/sh\nexit 0\n")
        (self.source / "a.sh").chmod(0o755)
        (self.source / "z.zz").touch()
        for mode in MAGIC:
            with self.subTest(mode=mode):
                encoded = self.round_trip(mode)
                self.assertEqual(int.from_bytes(encoded[8:16], "little"), 902 * 12 + 256 + 17)
                self.assertEqual(self.round_trip(mode), encoded)

    def test_empty_and_reference(self):
        self.assertEqual(self.round_trip(), solid(b"\0\0"))
        (self.source / "folder").mkdir()
        (self.source / "folder" / "x").write_bytes(b"abc")
        self.assertEqual(
            self.round_trip(), solid(b"\1\1" + entry(0, b"folder") + entry(1, b"x", 3), b"abc")
        )
        (self.source / "folder" / "x").unlink()
        (self.source / "a").touch()
        (self.source / "b").touch()
        self.round_trip("--fast")

    def test_shared_history(self):
        data = random.Random(37).randbytes(1 << 16)
        for i in range(8):
            (self.source / f"{i}.bin").write_bytes(data)
        for mode in MAGIC:
            packed = self.round_trip(mode)
            self.assertLess(len(packed), len(data) + 1024)
        self.invoke("pack", "--fast", "source", "source/own.shv")
        self.invoke("unpack", "source/own.shv", "restored")
        self.assertFalse((self.restored / "own.shv").exists())
        (self.source / "own.shv").unlink()
        self.assertEqual(tree(self.source), tree(self.restored))

    def test_cross_block_and_write_failure(self):
        data = random.Random(14).randbytes(1 << 20)
        (self.source / "a").write_bytes(data * 4)
        (self.source / "b").write_bytes(data * 8 + b"more")
        (self.source / "c").write_bytes(data * 2)
        self.round_trip("--fast")
        encoded = self.round_trip("--experimental")
        self.assertEqual(encoded[16], 1)
        self.archive.write_bytes(encoded)
        error = self.invoke("unpack", "archive", "restored", expected=1, preexec_fn=limit_output)
        self.assertIn(b"writing output", error)
        self.assertFalse(self.restored.exists())

    def test_source_and_destination(self):
        (self.source / "link").symlink_to("..")
        self.invoke("pack", "source", "archive", expected=1)
        self.assertFalse(self.archive.exists())
        (self.source / "link").unlink()
        os.mkfifo(self.source / "pipe")
        self.invoke("pack", "source", "archive", expected=1)
        (self.source / "pipe").unlink()
        (self.root / "alias").symlink_to("source")
        self.invoke("pack", "alias/", "archive", expected=1)
        self.invoke("pack", "source", "archive")
        self.invoke("unpack", "archive", "alias", expected=1)
        self.invoke("unpack", "archive", "source", expected=1)
        self.invoke("diff", "source", "archive", "patch", expected=1)
        self.invoke("diff", "archive", "source", "patch", expected=1)
        self.invoke("apply", "archive", "archive", "restored", expected=1)
        self.assertEqual(list(self.source.iterdir()), [])
        self.assertFalse(self.restored.exists())

    def test_invalid_names_and_parents(self):
        for name in (
            b"",
            b".",
            b"..",
            b"/",
            b"/path",
            b"../escape",
            b"a/b",
            b"a\\b",
            b"a\0b",
            b"x" * 1024,
        ):
            with self.subTest(name=name):
                self.reject(solid(b"\0\1" + entry(0, name, 0)))
                self.reject(solid(b"\1\0" + entry(0, name)))
        self.assertFalse((self.root / "escape").exists())
        self.reject(solid(b"\1\0" + entry(1, b"self")))
        self.reject(solid(b"\0\1" + entry(1, b"unknown", 0)))
        self.reject(solid(b"\2\0" + entry(0, b"x") * 2))
        self.reject(solid(b"\0\2" + entry(0, b"x", 0) * 2))
        self.reject(solid(b"\1\1" + entry(0, b"x") + entry(0, b"x", 1), b"x"))
        nested = b"".join(entry(i, b"d") for i in range(129))
        self.reject(solid(varint(129) + b"\0" + nested))

    def test_independent_hard_links(self):
        first = self.source / "one"
        first.write_bytes(b"identical input")
        os.link(first, self.source / "two")
        self.invoke("pack", "--fast", "source", "archive")
        self.invoke("unpack", "archive", "restored")
        self.assertEqual(tree(self.source), tree(self.restored))
        one, two = self.restored / "one", self.restored / "two"
        self.assertFalse(one.samefile(two))
        self.assertEqual(stat.S_IMODE(one.stat().st_mode), 0o600)

    def test_publish_once(self):
        catalog = b"\0\1" + entry(0, b"member", 3)
        paths = [self.root / name for name in ("left", "right")]
        for path in paths:
            path.write_bytes(solid(catalog, path.name[:3].encode()))

        def extract(path):
            return subprocess.Popen(
                [self.exe, "unpack", path, self.restored], cwd=self.root, stderr=subprocess.DEVNULL
            )

        with extract(paths[0]) as left, extract(paths[1]) as right:
            results = [job.wait(timeout=30) for job in (left, right)]
        self.assertEqual(sorted(results), [0, 1])
        winner = paths[results.index(0)].name[:3].encode()
        self.assertEqual((self.restored / "member").read_bytes(), winner)
        self.assertFalse(list(self.root.glob(".shove.*")))

    def test_restrictive_umask(self):
        catalog = b"\1\1" + entry(0, b"dir") + entry(1, b"x", 3, executable=True)
        encoded = solid(catalog, b"abc")
        self.archive.write_bytes(encoded[:-1] + bytes([encoded[-1] ^ 1]))
        self.invoke("unpack", "archive", "restored", expected=1, preexec_fn=lambda: os.umask(0o777))
        self.assertFalse(self.restored.exists())
        self.archive.write_bytes(encoded)
        self.invoke("unpack", "archive", "restored", preexec_fn=lambda: os.umask(0o777))
        member = self.restored / "dir" / "x"
        self.assertEqual(member.read_bytes(), b"abc")
        for path in (self.restored, member.parent, member):
            self.assertEqual(stat.S_IMODE(path.stat().st_mode), 0o700)

    def test_corruption(self):
        index = b"\0\1" + entry(0, b"real", 3)
        encoded = solid(index, b"abc")
        for magic in (b"SHS1", b"SHE1", b"SHD1", b"SHV0"):
            self.reject(solid(index, b"abc", magic), b"wrong command")
        for n in (0, 1, (64 << 20) + 1, 0xFFFFFFFF):
            self.reject(encoded[:16] + struct.pack("<I", n) + encoded[20:])
        for bad in (b"\x80\0\0", b"\0\xff", varint((1 << 20) + 1) + b"\0", index + b"x"):
            self.reject(solid(bad, b"abc"))
        for size in (0, 2, 4, (1 << 63) - 1):
            self.reject(solid(b"\0\1" + entry(0, b"file", size), b"abc"))
        self.reject(encoded[:-1])
        self.reject(encoded + b"x", b"extra data")
        for pos in (25, 30, -33, -1):
            broken = bytearray(encoded)
            broken[pos] ^= 1
            self.reject(broken)
        renamed = solid(index.replace(b"real", b"fake"), b"abc")
        self.reject(renamed[:-32] + encoded[-32:], b"checksum")


if __name__ == "__main__":
    SolidTests.exe = Path(sys.argv.pop(1)).resolve()
    unittest.main()
