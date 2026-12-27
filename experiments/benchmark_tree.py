"""Compare ZIP, RAR and tar + Shove on the same list of regular files."""

import argparse
import csv
import hashlib
from pathlib import Path
import subprocess
import sys
import tempfile
import time


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(1 << 20):
            digest.update(chunk)
    return digest.hexdigest()


def manifest(root, dirs):
    files = {}
    for folder in dirs:
        for path in (root / folder).rglob("*"):
            if path.is_file() and not path.is_symlink():
                name = str(path.relative_to(root))
                if "\n" in name or "\r" in name:
                    sys.exit(f"Line break in list entry: {name!r}")
                files[name] = (path.stat().st_size, sha256(path))
    return files


def measure(command, stdin=None):
    start = time.perf_counter()
    subprocess.run(command, stdin=stdin, check=True)
    return time.perf_counter() - start


def create_tar(tar, names):
    owner = ["--uid", "0", "--gid", "0", "--uname", "root", "--gname", "root"]
    metadata = ["--no-mac-metadata", "--no-xattrs", "--no-acls", "--no-fflags"]
    return measure(["bsdtar", "-cf", tar, "--format=ustar", *owner, *metadata, "-T", names])


def compare(exe, method, temp, files):
    restored = temp / "restored"
    restored.mkdir()
    names = temp / "files.txt"
    names.write_text("".join(name + "\n" for name in sorted(files)), encoding="utf-8")
    tar_pack = tar_unpack = 0.0
    if method in ("zip6", "zip9"):
        archive = temp / "tree.zip"
        with names.open("rb") as stream:
            pack = measure(["zip", "-q", "-X", "-" + method[-1], archive, "-@"], stream)
        unpack = measure(["unzip", "-qq", archive, "-d", restored])
    elif method in ("rar3", "rar3s", "rar5s256"):
        archive = temp / "tree.rar"
        flags = {"rar3": ["-m3"], "rar3s": ["-m3", "-s"], "rar5s256": ["-m5", "-s", "-md256m"]}
        pack = measure(["rar", "a", "-cfg-", "-idq", "-ts-", *flags[method], archive, "@" + str(names)])
        unpack = measure(["rar", "x", "-cfg-", "-idq", archive, str(restored) + "/"])
    else:
        archive = temp / "tree.shv"
        tar = temp / "tree.tar"
        flags = [] if method == "shove" else ["--" + method]
        tar_pack = create_tar(tar, names)
        pack = tar_pack + measure([exe, "pack", *flags, tar, archive])
        unpack = measure([exe, "unpack", archive, temp / "decoded.tar"])
        tar_unpack = measure(["bsdtar", "-xf", temp / "decoded.tar", "-C", restored])
        unpack += tar_unpack
    if manifest(restored, ["."]) != files:
        sys.exit(f"{method} did not restore the file names and contents")
    return (
        archive.stat().st_size,
        f"{pack:.5f}",
        f"{unpack:.5f}",
        f"{tar_pack:.5f}",
        f"{tar_unpack:.5f}",
        sha256(archive),
    )


def main():
    methods = ["zip6", "rar3", "experimental", "rar3s", "fast", "rar5s256", "zip9"]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeat", type=int, default=1)
    parser.add_argument("--baseline", help="another shove binary to compare in experimental mode")
    parser.add_argument(
        "--only", help="comma-separated subset of " + ",".join(methods + ["shove", "baseline"])
    )
    parser.add_argument("exe", help="path to shove")
    parser.add_argument(
        "dirs", nargs="+", type=Path, help="directories relative to the current directory"
    )
    args = parser.parse_args()
    if args.baseline:
        methods.insert(methods.index("experimental"), "baseline")
    selected = args.only.split(",") if args.only else methods.copy()
    if args.repeat < 1 or any(m not in methods + ["shove"] for m in selected):
        parser.error("invalid repetition count or method")
    for folder in args.dirs:
        if (
            not folder.parts
            or folder.is_absolute()
            or ".." in folder.parts
            or not folder.is_dir()
            or folder.resolve() != Path.cwd() / folder
            or str(folder).startswith("-")
        ):
            parser.error(f"expected a relative directory without symlinks: {folder}")
    files = manifest(Path.cwd(), args.dirs)
    if not files:
        parser.error("no regular files found")
    tree = hashlib.sha256()
    for name in sorted(files):
        tree.update(f"{files[name][1]}  {name}\n".encode())
    size = sum(length for length, _ in files.values())
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(
        (
            "directories",
            "files",
            "input_bytes",
            "sha256_tree",
            "method",
            "trial",
            "archive_bytes",
            "pack_s",
            "unpack_s",
            "tar_pack_s",
            "tar_unpack_s",
            "sha256_archive",
        )
    )
    for trial in range(1, args.repeat + 1):
        for method in selected:
            with tempfile.TemporaryDirectory() as temp:
                exe, mode = (
                    (args.baseline, "experimental") if method == "baseline" else (args.exe, method)
                )
                row = compare(exe, mode, Path(temp), files)
                writer.writerow(
                    (
                        " ".join(map(str, args.dirs)),
                        len(files),
                        size,
                        tree.hexdigest(),
                        method,
                        trial,
                        *row,
                    )
                )
                sys.stdout.flush()
        selected.reverse()


if __name__ == "__main__":
    main()
