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
import tempfile
import termios


exe = Path(sys.argv[1]).resolve()
enabled = sys.argv[2] == "1"
stdin = "--password-stdin"
password = "  Секрет для теста 🔑  ".encode()
header, record, overhead = 44, 256 << 10, 17

# Independent PyNaCl fixtures containing an empty SHV1 file. The second has
# valid authentication but ends with TAG_MESSAGE instead of TAG_FINAL.
reference = b64decode(
    "U0hFMW4AUhov86BDvdCBay4PPjXkktyaLVIs4hRZ32ESE2/xQTHu5fmAnlB9ASjmE7NL0ai2yRNji0"
    "NY9DQAeOfT/bIdGGlrjW8Bj/txzOYHovZbdy2FItS/lpJmPwSVKwYPeYNxyT+B")
unfinished = b64decode(
    "U0hFMZySEPov3nPF9HsLZObyXbO3ZEO5X4phkotsAJK/z56SjrKnIPmK0zzE5KYgizC0DxQPyGZiD"
    "24D8Cs2jgT9GwKx8QQQZUPjbTKum5L/8Lkfa/BIokxCbmM/RKvAeBXjrEAFFdJG")


def run(*args, line=password + b"\n", code=0, error=b""):
    result = subprocess.run([exe, *args], cwd=root, input=line, capture_output=True,
                            timeout=30, start_new_session=True)
    assert result.returncode == code and error in result.stderr, (args, result.returncode, result.stderr)
    assert not result.stdout and password not in result.stderr
    assert not list(root.glob(".shove.*"))
    if code:
        assert not (root / args[-1]).exists()


def reject(data, line=password, error=b"damaged encrypted archive"):
    (root / "broken").write_bytes(data)
    run("unpack", stdin, "broken", "missing", line=line, code=1, error=error)


def terminal(args, prompts, code=0):
    # Make /dev/tty refer to a private terminal, even under a test runner.
    def attach():
        os.setsid()
        fcntl.ioctl(0, termios.TIOCSCTTY, 0)

    master, slave = pty.openpty()
    transcript = bytearray()
    try:
        child = subprocess.Popen([exe, *args], cwd=root, stdin=slave, stdout=slave,
                                 stderr=slave, preexec_fn=attach)
    finally:
        os.close(slave)
    try:
        # Drain output before wait(). A macOS terminal can hold up process
        # exit while it has unread output. Linux reports EIO at terminal EOF.
        i = start = 0
        while True:
            assert select.select([master], [], [], 15)[0], (args, transcript)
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
                assert not termios.tcgetattr(master)[3] & termios.ECHO
                answer = prompts[i][1]
                if answer is None:
                    child.send_signal(signal.SIGINT)
                else:
                    os.write(master, answer + b"\n")
                i += 1
                start = len(transcript)
        assert child.wait(timeout=10) == code, (args, child.returncode, transcript)
        assert i == len(prompts) and password not in transcript
        assert termios.tcgetattr(master)[3] & termios.ECHO
    finally:
        os.close(master)
        if child.poll() is None:
            child.kill()
            child.wait(timeout=5)
    assert not list(root.glob(".shove.*"))
    if code:
        assert not (root / args[-1]).exists()


with tempfile.TemporaryDirectory() as directory:
    root = Path(directory)
    help_text = subprocess.check_output([exe, "--help"], cwd=root)
    assert (b"--password " in help_text) == enabled
    assert (b"unavailable" in help_text) != enabled
    src, arc, out = (root / name for name in ("source", "archive", "restored"))
    src.write_bytes(b"example data\n" * 97)
    (root / "reference").write_bytes(reference)
    run("pack", "--fast", "source", "plain")
    (root / "-p").write_bytes(src.read_bytes())
    run("pack", "--fast", "--", "-p", "dash")
    assert (root / "dash").read_bytes() == (root / "plain").read_bytes()
    run("unpack", stdin, "plain", "missing", code=1, error=b"expected a password-protected archive")
    run("pack", "-p", stdin, "source", "missing", code=2)
    run("pack", "--password", "--password", "source", "missing", code=2)
    run("pack", "--password=bad", "source", "missing", code=2)
    run("pack", "--fast", "--experimental", "source", "missing", code=2)
    if not enabled:
        run("pack", stdin, "source", "missing", code=1, error=b"unavailable")
        run("unpack", "reference", "missing", code=1, error=b"unavailable")
        sys.exit(0)

    run("unpack", stdin, "reference", "restored", line=b"interoperability test")
    assert out.read_bytes() == b""
    out.unlink()
    reject(unfinished, line=b"interoperability test")
    run("pack", "--password", "source", "missing", code=1, error=b"--password-stdin")
    run("unpack", "reference", "missing", code=1, error=b"--password-stdin")
    for invalid in (b"", b"\n", b"\r\n", b"a\0b", b"a\rb", b"x" * 513):
        run("pack", stdin, "source", "missing", code=1, line=invalid, error=b"password")

    # Interactive creation requires a second entry. Unpacking detects SHE1.
    new, confirm = b"New password: ", b"Confirm password: "
    terminal(["pack", stdin, "source", "missing"], [], 1)
    for invalid in (b"", b"a\0b", b"x" * 513):
        terminal(["pack", "-p", "source", "missing"], [(new, invalid)], 1)
    terminal(["pack", "-p", "source", "missing"], [(new, password), (confirm, b"different")], 1)
    terminal(["pack", "-p", "source", "missing"], [(new, None)], -signal.SIGINT)
    terminal(["pack", "--password", "--fast", "source", "archive"], [(new, password), (confirm, password)])
    terminal(["unpack", "archive", "restored"], [(b"Password: ", password)])
    assert not (arc.stat().st_mode & 0o077 or out.stat().st_mode & 0o077)
    assert src.read_bytes() == out.read_bytes()
    out.unlink()
    first = arc.read_bytes()
    arc.unlink()
    run("pack", "--fast", stdin, "source", "archive", line=password + b"\r\nignored")
    second = arc.read_bytes()
    assert first[:4] == second[:4] == b"SHE1"
    assert first[4:20] != second[4:20] and first[20:44] != second[20:44] and first[44:] != second[44:]
    assert password not in second and hashlib.sha256(src.read_bytes()).digest() not in second
    run("unpack", stdin, "archive", "restored", line=password)
    assert src.read_bytes() == out.read_bytes()
    run("unpack", stdin, "archive", "missing", line=b"wrong", code=1, error=b"wrong password")
    # Fail before prompting, and leave the existing destination untouched.
    existing = subprocess.run([exe, "unpack", "archive", "restored"], cwd=root,
                              capture_output=True, input=b"", timeout=10)
    assert existing.returncode == 1 and b"output already exists" in existing.stderr
    assert out.read_bytes() == src.read_bytes()
    arc.unlink()
    out.unlink()
    reject(second, password.strip())
    for pos in (4, 19, 20, 43, header, -1):
        changed = bytearray(second)
        changed[pos] ^= 1
        reject(changed)
    for bad in (second[:4], second[:43], second[:header + overhead], second[:-1], second + b"x"):
        reject(bad)
    reject(b"SHE2" + second[4:], error=b"expected a password-protected archive")

    # Force raw blocks to place the last byte before, on and after the boundary.
    rng = random.Random(35)
    for length in (record - 1, record, record + 1, 3 * record):
        src.write_bytes(rng.randbytes(length - 53))
        run("pack", stdin, "--fast", "source", "archive")
        sealed = arc.read_bytes()
        assert len(sealed) == header + length + overhead * ((length + record - 1) // record)
        assert src.read_bytes()[:64] not in sealed
        run("unpack", stdin, "archive", "restored")
        assert out.read_bytes() == src.read_bytes()
        arc.unlink()
        out.unlink()
    cut = header + record + overhead
    reject(sealed[:cut])
    reject(sealed[:cut] + sealed[header:])
    end = cut + record + overhead
    reject(sealed[:header] + sealed[cut:end] + sealed[header:cut] + sealed[end:])
    reject(sealed[:-1] + bytes([sealed[-1] ^ 1]))

    # The raw block has already reached the private temporary file when
    # authentication of the separately encrypted SHA-256 fails.
    src.write_bytes(rng.randbytes(record - 21))
    run("pack", stdin, "--fast", "source", "archive")
    sealed = arc.read_bytes()
    assert len(sealed) == cut + 32 + overhead
    reject(sealed[:-1] + bytes([sealed[-1] ^ 1]))
    arc.unlink()

    for flags, data in [([], b""), ([], b"abcd" * 1500), (["--experimental"], rng.randbytes(13 << 20) * 2)]:
        src.write_bytes(data)
        run("pack", *flags, stdin, "source", "archive", line=b"x" * 512 + b"\r\n")
        run("unpack", stdin, "archive", "restored", line=b"x" * 512)
        assert out.read_bytes() == data
        arc.unlink()
        out.unlink()

    (root / "base").write_bytes(b"base" * 4096)
    src.write_bytes(b"base" * 4096 + b"change")
    run("diff", stdin, "base", "source", "patch")
    run("unpack", stdin, "patch", "missing", code=1, error=b"wrong command")
    run("apply", stdin, "base", "patch", "missing", line=b"wrong", code=1, error=b"wrong password")
    run("apply", stdin, "base", "patch", "restored")
    assert out.read_bytes() == src.read_bytes()
    (root / "base").write_bytes(b"fake" * 4096)
    run("apply", stdin, "base", "patch", "missing", code=1, error=b"wrong base content")
