"""Prepare the named ULTRA.md datasets and check their published SHA-256 digests."""

import argparse
import csv
import gzip
import hashlib
import io
import os
from pathlib import Path
import subprocess
import tarfile
from zipfile import ZipFile

REPO = Path(__file__).resolve().parents[1]
SHOVE = "e750b6477d428a9e9e6b57466ba6d831433920ec"
SILESIA = "3f3fa2cdbbb3795c903b74e774acb309e1360337"
GIT = {
    "2.49.0": "618190cf590b7e9f6c11f91f23b1d267cd98c3ab33b850416d8758f8b5a85628",
    "2.50.0": "dff3c000e400ace3a63b8a6f8b3b76b88ecfdffd4504a04aba4248372cdec045",
    "2.51.0": "60a7c2251cc2e588d5cd87bae567260617c6de0c22dca9cdbfc4c7d2b8990b62",
}


def git(*args):
    return subprocess.check_output(["git", "-C", REPO, *args])


def download(url):
    print(url, flush=True)
    return subprocess.check_output(["curl", "-qfsSL", "--retry", "2", "--max-time", "600", url])


def store(root, name, data):
    if Path(name).is_absolute() or ".." in Path(name).parts:
        raise ValueError(name)
    path = root / name
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as stream:
        stream.write(data)
    path.chmod(0o644)
    os.utime(path, (946684800, 946684800))


def sources(root):
    for version, digest in GIT.items():
        blob = download(f"https://www.kernel.org/pub/software/scm/git/git-{version}.tar.xz")
        if hashlib.sha256(blob).hexdigest() != digest:
            raise ValueError(f"Unexpected Git {version} release")
        with tarfile.open(fileobj=io.BytesIO(blob), mode="r:xz") as tar:
            for entry in tar:
                if entry.isfile():
                    store(root, entry.name, tar.extractfile(entry).read())
    names = git("ls-tree", "-r", "--name-only", SHOVE, "src", "tests", "man")
    for name in names.decode().splitlines():
        store(root, name, git("show", SHOVE + ":" + name))


def book(number):
    return download(f"https://www.gutenberg.org/cache/epub/{number}/pg{number}.txt")


def corpus():
    base = "https://www.data-compression.info/files/corpora/"
    for group, archive in (
        ("calgary", "largecalgarycorpus.zip"),
        ("canterbury", "canterburycorpus.zip"),
    ):
        with ZipFile(io.BytesIO(download(base + archive))) as z:
            for name in z.namelist():
                yield group + "/" + Path(name).name.lower(), z.read(name)
    url = f"https://codeload.github.com/MiloszKrajewski/SilesiaCorpus/zip/{SILESIA}"
    with ZipFile(io.BytesIO(download(url))) as outer:
        for name in outer.namelist():
            if name.endswith(".zip"):
                with ZipFile(io.BytesIO(outer.read(name))) as z:
                    yield "silesia/" + Path(name).stem, z.read(Path(name).stem)
    with ZipFile(io.BytesIO(download("https://mattmahoney.net/dc/enwik8.zip"))) as z:
        yield "enwik8", z.read("enwik8")
    yield "pg14741.txt", book(14741)


def holdout():
    for number in (17489, 2000, 2229):
        yield f"holdout/pg{number}.txt", book(number)
    url = "https://www.sqlite.org/2025/sqlite-amalgamation-3490200.zip"
    with ZipFile(io.BytesIO(download(url))) as z:
        yield "holdout/sqlite3.c", z.read("sqlite-amalgamation-3490200/sqlite3.c")
    url = "https://pizzachili.dcc.uchile.cl/texts/nlang/english.100MB.gz"
    yield "holdout/english.100MB", gzip.decompress(download(url))


def fresh():
    for number in (1342, 16527, 30774):
        yield f"fresh/pg{number}.txt", book(number)
    url = "https://www.sqlite.org/2025/sqlite-tools-linux-x64-3500400.zip"
    with ZipFile(io.BytesIO(download(url))) as z:
        yield "fresh/sqlite3", z.read("sqlite3")
    tar = download("https://zlib.net/fossils/zlib-1.3.1.tar.gz")
    yield "fresh/zlib-1.3.1.tar", gzip.decompress(tar)


def extra():
    tar = git("archive", "--format=tar", SHOVE, "src", "tests")
    yield "extra/shove.tar", tar
    yield "extra/shove.tar.gz", gzip.compress(tar, compresslevel=9, mtime=0)
    yield "extra/noise.bin", hashlib.shake_256(b"shove-kgb-eval/1").digest(1 << 19)
    yield "extra/repeat.bin", hashlib.shake_256(b"shove-kgb-eval/2").digest(4096) * 256


def bitmaps():
    for stem in ("BoatsColor", "airplane", "baboon", "boats", "goldhill", "pepper"):
        yield f"bitmap/{stem}.bmp", download(f"https://www.hlevkin.com/hlevkin/TestImages/{stem}.bmp")


def main():
    groups = {"main": corpus, "extra": extra, "holdout": holdout, "bitmap": bitmaps, "fresh": fresh}
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="a new directory for the requested datasets")
    parser.add_argument("groups", nargs="+", choices=[*groups, "trees"])
    args = parser.parse_args()
    with Path(__file__).with_name("ultra.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    args.output.mkdir(parents=True)
    for group in dict.fromkeys(args.groups):
        if group == "trees":
            sources(args.output)
            continue
        expected = {r["file"]: r["sha256_input"] for r in rows if r["profile"] == group}
        for name, data in groups[group]():
            if hashlib.sha256(data).hexdigest() != expected.pop(name):
                raise ValueError(f"Input differs from ultra.csv: {name}")
            store(args.output, name, data)
        if expected:
            raise ValueError(f"Missing files: {sorted(expected)}")


if __name__ == "__main__":
    main()
