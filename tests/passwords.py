"""Exercise the SHE1 envelope, terminal prompts and password-free builds."""

from base64 import b64decode
import errno
import fcntl
import hashlib
import os
from pathlib import Path
import pty
import random
import select
import signal
import subprocess
import sys
import termios
import unittest

from shove_cli import ShoveTest

PASSWORD_STDIN = "--password-stdin"
PASSWORD = "  Секрет для теста 🔑  ".encode()
HEADER_SIZE, RECORD_SIZE, OVERHEAD = 44, 256 << 10, 17

# Independent PyNaCl fixtures containing an empty SHV1 file. The second has
# valid authentication but ends with TAG_MESSAGE instead of TAG_FINAL.
REFERENCE = b64decode(
    "U0hFMW4AUhov86BDvdCBay4PPjXkktyaLVIs4hRZ32ESE2/xQTHu5fmAnlB9ASjmE7NL0ai2yRNji0"
    "NY9DQAeOfT/bIdGGlrjW8Bj/txzOYHovZbdy2FItS/lpJmPwSVKwYPeYNxyT+B"
)
UNFINISHED = b64decode(
    "U0hFMZySEPov3nPF9HsLZObyXbO3ZEO5X4phkotsAJK/z56SjrKnIPmK0zzE5KYgizC0DxQPyGZiD"
    "24D8Cs2jgT9GwKx8QQQZUPjbTKum5L/8Lkfa/BIokxCbmM/RKvAeBXjrEAFFdJG"
)


class PasswordTest(ShoveTest):
    enabled = True

    def setUp(self):
        super().setUp()
        self.source.write_bytes(b"example data\n" * 97)

    def check_command(self, *args, line=PASSWORD + b"\n", code=0, error=b""):
        message = self.invoke(*args, expected=code, line=line)
        self.assertIn(error, message)
        self.assertNotIn(PASSWORD, message)
        if code:
            self.assertFalse((self.root / args[-1]).exists())


class PasswordOptions(PasswordTest):
    def test_options(self):
        help_text = subprocess.check_output([self.exe, "--help"], cwd=self.root)
        self.assertEqual(b"--password " in help_text, self.enabled)
        self.assertNotEqual(b"unavailable" in help_text, self.enabled)
        (self.root / "reference").write_bytes(REFERENCE)
        self.check_command("pack", "--fast", "source", "plain")
        (self.root / "-p").write_bytes(self.source.read_bytes())
        self.check_command("pack", "--fast", "--", "-p", "dash")
        self.assertEqual((self.root / "dash").read_bytes(), (self.root / "plain").read_bytes())
        self.check_command(
            "unpack",
            PASSWORD_STDIN,
            "plain",
            "missing",
            code=1,
            error=b"expected a password-protected archive",
        )
        self.check_command("pack", "-p", PASSWORD_STDIN, "source", "missing", code=2)
        self.check_command("pack", "--password", "--password", "source", "missing", code=2)
        self.check_command("pack", "--password=bad", "source", "missing", code=2)
        self.check_command("pack", "--fast", "--experimental", "source", "missing", code=2)
        if not self.enabled:
            self.check_command("pack", PASSWORD_STDIN, "source", "missing", code=1, error=b"unavailable")
            self.check_command("unpack", "reference", "missing", code=1, error=b"unavailable")


class ProtectedArchives(PasswordTest):
    def setUp(self):
        if not self.enabled:
            self.skipTest("password support disabled")
        super().setUp()

    def reject(self, data, line=PASSWORD, error=b"damaged encrypted archive"):
        (self.root / "broken").write_bytes(data)
        self.check_command("unpack", PASSWORD_STDIN, "broken", "missing", line=line, code=1, error=error)

    def terminal(self, args, prompts, code=0):
        def attach():
            os.setsid()
            fcntl.ioctl(0, termios.TIOCSCTTY, 0)

        master, slave = pty.openpty()
        transcript = bytearray()
        try:
            child = subprocess.Popen(
                [self.exe, *args],
                cwd=self.root,
                stdin=slave,
                stdout=slave,
                stderr=slave,
                preexec_fn=attach,
            )
        finally:
            os.close(slave)
        try:
            # Drain the terminal before wait() on macOS. Linux reports EIO at EOF.
            i = start = 0
            while True:
                self.assertTrue(select.select([master], [], [], 15)[0], (args, transcript))
                try:
                    chunk = os.read(master, 1024)
                except OSError as exc:
                    if exc.errno != errno.EIO:
                        raise
                    break
                if not chunk:
                    break
                transcript.extend(chunk)
                if i < len(prompts) and prompts[i][0] in transcript[start:]:
                    self.assertFalse(termios.tcgetattr(master)[3] & termios.ECHO)
                    answer = prompts[i][1]
                    if answer is None:
                        child.send_signal(signal.SIGINT)
                    else:
                        os.write(master, answer + b"\n")
                    i += 1
                    start = len(transcript)
            self.assertEqual(child.wait(timeout=10), code, (args, child.returncode, transcript))
            self.assertTrue(i == len(prompts) and PASSWORD not in transcript)
            self.assertTrue(termios.tcgetattr(master)[3] & termios.ECHO)
        finally:
            os.close(master)
            if child.poll() is None:
                child.kill()
                child.wait(timeout=5)
        self.assertFalse(list(self.root.glob(".shove.*")))
        if code:
            self.assertFalse((self.root / args[-1]).exists())

    def test_reference_streams(self):
        (self.root / "reference").write_bytes(REFERENCE)
        self.check_command(
            "unpack", PASSWORD_STDIN, "reference", "restored", line=b"interoperability test"
        )
        self.assertEqual(self.restored.read_bytes(), b"")
        self.restored.unlink()
        self.reject(UNFINISHED, line=b"interoperability test")

    def test_solid_directory(self):
        private = self.root / "private"
        private.mkdir()
        name = "Confidential document.bin"
        data = random.Random(44).randbytes(2 * RECORD_SIZE)
        (private / name).write_bytes(data)
        (private / "empty").mkdir()
        self.check_command("pack", PASSWORD_STDIN, "--fast", "private", "archive")
        sealed = self.archive.read_bytes()
        self.assertTrue(sealed.startswith(b"SHE1"))
        self.assertNotIn(name.encode(), sealed)
        self.assertNotIn(data[:256], sealed)
        self.reject(sealed, line=b"wrong", error=b"wrong password")
        self.reject(sealed[:-1] + bytes([sealed[-1] ^ 1]))
        self.check_command("unpack", PASSWORD_STDIN, "archive", "restored")
        self.assertEqual((self.restored / name).read_bytes(), data)
        self.assertTrue((self.restored / "empty").is_dir())

    def test_invalid_input(self):
        (self.root / "reference").write_bytes(REFERENCE)
        self.check_command("pack", "--password", "source", "missing", code=1, error=b"--password-stdin")
        self.check_command("unpack", "reference", "missing", code=1, error=b"--password-stdin")
        for invalid in (b"", b"\n", b"\r\n", b"a\0b", b"a\rb", b"x" * 513):
            self.check_command(
                "pack", PASSWORD_STDIN, "source", "missing", code=1, line=invalid, error=b"password"
            )

    def test_hidden_prompts(self):
        new, confirm = b"New password: ", b"Confirm password: "
        self.terminal(["pack", PASSWORD_STDIN, "source", "missing"], [], 1)
        for invalid in (b"", b"a\0b", b"x" * 513):
            self.terminal(["pack", "-p", "source", "missing"], [(new, invalid)], 1)
        self.terminal(["pack", "-p", "source", "missing"], [(new, PASSWORD), (confirm, b"different")], 1)
        self.terminal(["pack", "-p", "source", "missing"], [(new, None)], -signal.SIGINT)
        self.terminal(
            ["pack", "--password", "--fast", "source", "archive"], [(new, PASSWORD), (confirm, PASSWORD)]
        )
        self.terminal(["unpack", "archive", "restored"], [(b"Password: ", PASSWORD)])
        self.assertFalse(self.archive.stat().st_mode & 0o077 or self.restored.stat().st_mode & 0o077)
        self.assertEqual(self.source.read_bytes(), self.restored.read_bytes())
        self.restored.unlink()
        first = self.archive.read_bytes()
        self.archive.unlink()
        self.check_command(
            "pack", "--fast", PASSWORD_STDIN, "source", "archive", line=PASSWORD + b"\r\nignored"
        )
        second = self.archive.read_bytes()
        self.assertTrue(first[:4] == second[:4] == b"SHE1")
        self.assertTrue(
            first[4:20] != second[4:20] and first[20:44] != second[20:44] and first[44:] != second[44:]
        )
        self.assertTrue(
            PASSWORD not in second and hashlib.sha256(self.source.read_bytes()).digest() not in second
        )
        self.check_command("unpack", PASSWORD_STDIN, "archive", "restored", line=PASSWORD)
        self.assertEqual(self.source.read_bytes(), self.restored.read_bytes())
        self.check_command(
            "unpack",
            PASSWORD_STDIN,
            "archive",
            "missing",
            line=b"wrong",
            code=1,
            error=b"wrong password",
        )
        existing = subprocess.run(
            [self.exe, "unpack", "archive", "restored"],
            cwd=self.root,
            capture_output=True,
            input=b"",
            timeout=10,
        )
        self.assertTrue(existing.returncode == 1 and b"output already exists" in existing.stderr)
        self.assertEqual(self.restored.read_bytes(), self.source.read_bytes())
        self.archive.unlink()
        self.restored.unlink()

    def test_damaged_archive(self):
        self.check_command("pack", PASSWORD_STDIN, "--fast", "source", "archive")
        sealed = self.archive.read_bytes()
        self.reject(sealed, PASSWORD.strip())
        for pos in (4, 19, 20, 43, HEADER_SIZE, -1):
            changed = bytearray(sealed)
            changed[pos] ^= 1
            self.reject(changed)
        for bad in (
            sealed[:4],
            sealed[:43],
            sealed[: HEADER_SIZE + OVERHEAD],
            sealed[:-1],
            sealed + b"x",
        ):
            self.reject(bad)
        self.reject(b"SHE2" + sealed[4:], error=b"expected a password-protected archive")

    def test_record_boundaries(self):
        # A single raw block adds 53 bytes before encryption.
        rng = random.Random(35)
        for length in (RECORD_SIZE - 1, RECORD_SIZE, RECORD_SIZE + 1, 3 * RECORD_SIZE):
            self.source.write_bytes(rng.randbytes(length - 53))
            self.check_command("pack", PASSWORD_STDIN, "--fast", "source", "archive")
            sealed = self.archive.read_bytes()
            self.assertEqual(
                len(sealed),
                HEADER_SIZE + length + OVERHEAD * ((length + RECORD_SIZE - 1) // RECORD_SIZE),
            )
            self.assertNotIn(self.source.read_bytes()[:64], sealed)
            self.check_command("unpack", PASSWORD_STDIN, "archive", "restored")
            self.assertEqual(self.restored.read_bytes(), self.source.read_bytes())
            self.archive.unlink()
            self.restored.unlink()
        cut = HEADER_SIZE + RECORD_SIZE + OVERHEAD
        self.reject(sealed[:cut])
        self.reject(sealed[:cut] + sealed[HEADER_SIZE:])
        end = cut + RECORD_SIZE + OVERHEAD
        self.reject(sealed[:HEADER_SIZE] + sealed[cut:end] + sealed[HEADER_SIZE:cut] + sealed[end:])
        self.reject(sealed[:-1] + bytes([sealed[-1] ^ 1]))

        # Fail on the final hash after the raw block has reached the temporary file.
        self.source.write_bytes(rng.randbytes(RECORD_SIZE - 21))
        self.check_command("pack", PASSWORD_STDIN, "--fast", "source", "archive")
        sealed = self.archive.read_bytes()
        self.assertEqual(len(sealed), cut + 32 + OVERHEAD)
        self.reject(sealed[:-1] + bytes([sealed[-1] ^ 1]))
        self.archive.unlink()

    def test_maximum_password(self):
        rng = random.Random(37)
        for flags, data in [
            ([], b""),
            ([], b"abcd" * 1500),
            (["--auto"], rng.randbytes(4096)),
            (["--ultra"], b"an encrypted file with repeated data\n" * 1000),
            (["--max"], "".join(f"Строка {i}, номер {i % 17}.\n" for i in range(800)).encode()),
            (["--experimental"], rng.randbytes(13 << 20) * 2),
        ]:
            self.source.write_bytes(data)
            self.check_command(
                "pack", *flags, PASSWORD_STDIN, "source", "archive", line=b"x" * 512 + b"\r\n"
            )
            self.check_command("unpack", PASSWORD_STDIN, "archive", "restored", line=b"x" * 512)
            self.assertEqual(self.restored.read_bytes(), data)
            self.archive.unlink()
            self.restored.unlink()

    def test_protected_patch(self):
        (self.root / "base").write_bytes(b"base" * 4096)
        self.source.write_bytes(b"base" * 4096 + b"change")
        self.check_command("diff", PASSWORD_STDIN, "base", "source", "patch")
        self.check_command("unpack", PASSWORD_STDIN, "patch", "missing", code=1, error=b"wrong command")
        self.check_command(
            "apply",
            PASSWORD_STDIN,
            "base",
            "patch",
            "missing",
            line=b"wrong",
            code=1,
            error=b"wrong password",
        )
        self.check_command("apply", PASSWORD_STDIN, "base", "patch", "restored")
        self.assertEqual(self.restored.read_bytes(), self.source.read_bytes())
        (self.root / "base").write_bytes(b"fake" * 4096)
        self.check_command(
            "apply", PASSWORD_STDIN, "base", "patch", "missing", code=1, error=b"wrong base content"
        )


if __name__ == "__main__":
    PasswordTest.exe = Path(sys.argv.pop(1)).resolve()
    PasswordTest.enabled = sys.argv.pop(1) == "1"
    unittest.main()
