"""Verify the benchmark adapter against the two KGB Archiver 2 beta 2 source releases."""

import argparse
import hashlib
from pathlib import Path
import subprocess
import tempfile
from zipfile import ZipFile

ZIP_SHA = "a2adc43f05d7fe03ef9f0cdee072cc5704ef939f055e8240bf9fd97db854ca7a"
KGB_SHA = "52cc425ef97ece29a3634774ab228b02f9d9477e3457278700461f51c63c1b45"


def checked(path, expected):
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError(f"Unexpected release archive: {path}")
    return data


def verify(exe, source, reference, work):
    checked(source, ZIP_SHA)
    original = checked(reference, KGB_SHA)
    count = int.from_bytes(original[11:15], "little")
    offset = 15 + count * 572
    names = []
    for pos in range(15, offset, 572):
        field = original[pos + 44 : pos + 564]
        end = next(i for i in range(0, 520, 2) if field[i : i + 2] == b"\0\0")
        names.append(field[:end].decode("utf-16le").replace("\\", "/"))

    manifest = work / "files.txt"
    restored = work / "decoded"
    encoded = work / "encoded.kgb"
    manifest.write_text("".join(name + "\n" for name in names), encoding="ascii")
    with ZipFile(source) as archive:
        if sorted(names) != sorted(archive.namelist()):
            raise ValueError("Different source trees in ZIP and KGB")
        subprocess.run([exe, "dt", reference, manifest, restored], check=True)
        for name in names:
            if (restored / name).read_bytes() != archive.read(name):
                raise ValueError(f"Incorrect restored file: {name}")

    level = str(original[10])
    subprocess.run([exe, "co", level, manifest, encoded], cwd=restored, check=True)
    # Timestamps, attributes and the unused part of each filename buffer can differ.
    if encoded.read_bytes()[offset:] != original[offset:]:
        raise ValueError("PAQ7 payload differs from the original release")
    print(f"Verified {count} files and {len(original) - offset} PAQ7 bytes at level {level}.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("exe", type=Path)
    parser.add_argument("zip", type=Path)
    parser.add_argument("kgb", type=Path)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as work:
        verify(args.exe.resolve(), args.zip, args.kgb.resolve(), Path(work))


if __name__ == "__main__":
    main()
