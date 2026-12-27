"""Measure and verify independent archives, including CLI startup and file I/O."""

import argparse
from contextlib import nullcontext
import csv
import filecmp
import hashlib
import os
from pathlib import Path
import shutil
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


def measure(command, output):
    start = time.perf_counter()
    # Some tools take a filename, others write the archive to stdout.
    with (nullcontext(subprocess.DEVNULL) if output in command else output.open("xb")) as stream:
        with subprocess.Popen(command, stdout=stream) as child:
            _, status, usage = os.wait4(child.pid, 0)
            child.returncode = os.waitstatus_to_exitcode(status)
            if child.returncode:
                raise subprocess.CalledProcessError(child.returncode, command)
    seconds = time.perf_counter() - start
    mib = usage.ru_maxrss / (2**20 if sys.platform == "darwin" else 1024)
    return f"{seconds:.5f}", f"{mib:.1f}"


def commands(args, source, archive, restored):
    exe, baseline = args.exe, args.baseline
    unpack = [exe, "unpack", archive, restored]
    yield "shove", [exe, "pack", source, archive], unpack
    yield "fast", [exe, "pack", "--fast", source, archive], unpack
    if args.only:
        yield "experimental", [exe, "pack", "--experimental", source, archive], unpack
        # A separate archive for each input. Store the basename, never its full path.
        for level in (1, 6, 9):
            pack = ["zip", "-q", "-j", "-X", f"-{level}", archive, source]
            yield f"zip{level}", pack, ["unzip", "-p", archive]
            if level == 6:
                # Time a second decoder on exactly the same ZIP bytes.
                yield "zip6bsd", pack, ["bsdtar", "-xOf", archive]
        for level, suffix, flags in (
            (1, "", []), (3, "", []), (5, "", []),
            (3, "t4", ["-mt4"]), (5, "t4", ["-mt4"]), (5, "d256", ["-md256m"]),
        ):
            yield (f"rar{level}{suffix}",
                   ["rar", "a", "-cfg-", "-idq", "-ep", "-ts-", f"-m{level}", *flags, archive, source],
                   ["rar", "p", "-cfg-", *flags, archive])
        for level in (3, 19):
            yield (f"long{level}", ["zstd", "-q", "-T4", f"-{level}", "--long=28", "-c", source],
                   ["zstd", "-d", "--long=28", "-c", archive])
        yield ("bsc256", ["bsc", "e", source, archive, "-b268435456", "-H21", "-e2", "-T4"],
               ["bsc", "d", archive, restored, "-T4"])
        # Only canonical P6 headers survive the PPM round trip. compare() checks the full file.
        yield ("webp", ["cwebp", "-quiet", "-lossless", "-z", "9", source, "-o", archive],
               ["dwebp", "-quiet", "-ppm", archive, "-o", restored])
    if baseline:
        flags = [] if args.baseline_mode == "shove" else ["--" + args.baseline_mode]
        yield "baseline", [baseline, "pack", *flags, source, archive], [baseline, "unpack", archive, restored]
    for label, program, flags in (
        ("zstd3", "zstd", ["-q", "-T1", "-3"]),
        ("zstd19", "zstd", ["-q", "-T1", "-19"]),
        ("zstd3t4", "zstd", ["-q", "-T4", "-3"]),
        ("zstd19t4", "zstd", ["-q", "-T4", "-19"]),
        ("xz", "xz", ["-T1", "-9"]),
        ("brotli", "brotli", ["-q", "11"]),
    ):
        yield label, [program, *flags, "-c", source], [program, "-d", "-c", archive]
    yield ("bsc", ["bsc", "e", source, archive, "-b12582912", "-T4"],
           ["bsc", "d", archive, restored, "-T4"])
    yield ("ppmd", ["7zz", "a", "-t7z", "-sae", "-m0=PPMd", "-mx=9", "-mmt=1",
                    "-mtm=off", "-mta=off", "-mtc=off", archive, source],
           ["7zz", "x", "-so", archive])
    yield ("zpaq", ["zpaq", "add", archive, source, "-to", source.name,
                    "-method", "5", "-threads", "1", "-noattributes"],
           ["zpaq", "extract", archive, source.name, "-to", restored, "-threads", "1"])
    raw = ["flac", "--silent", "--force-raw-format", "--endian=little", "--sign=signed"]
    yield ("flac", [*raw, "-8", "--no-padding", "--no-seektable", f"--channels={args.flac_channels}",
                    f"--bps={args.flac_bits}", f"--sample-rate={args.flac_rate}", "-o", archive, source],
           [*raw, "-d", "-o", restored, archive])


def compare(args, name, directory):
    source = Path(name).resolve(strict=True)
    digest = sha256(source)
    # ZPAQ appends its extension when missing. The other encoders accept any name.
    archive, restored = directory / "data.zpaq", directory / "restored"
    methods = {label: (pack, unpack) for label, pack, unpack in commands(args, source, archive, restored)}
    selected = args.only.split(",") if args.only else [
        key for key, (pack, _) in methods.items() if key != "flac" and (key in ("shove", "fast") or shutil.which(pack[0]))
    ]
    for label in selected:
        if label not in methods:
            sys.exit(f"Unknown method {label}. Choose from {', '.join(methods)}.")
    for trial in range(1, args.repeat + 1):
        for label in selected:
            pack, unpack = methods[label]
            encoding, pack_mib = measure(pack, archive)
            decoding, unpack_mib = measure(unpack, restored)
            filecmp.clear_cache()
            if not filecmp.cmp(source, restored, shallow=False):
                sys.exit(f"{label} did not restore {source}")
            writer.writerow((name, label, source.stat().st_size, archive.stat().st_size, encoding, decoding,
                             pack_mib, unpack_mib, trial, digest, sha256(archive)))
            sys.stdout.flush()
            archive.unlink()
            restored.unlink()
        selected.reverse()


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--baseline", help="another shove binary to compare")
parser.add_argument("--baseline-mode", choices=("shove", "fast", "experimental"), default="fast",
                    help="packing mode for the baseline binary (default fast)")
parser.add_argument("--flac-rate", type=int, default=360, help="sample rate for FLAC on raw PCM (default 360 Hz)")
parser.add_argument("--flac-channels", type=int, default=2, help="interleaved PCM channels for FLAC (default 2)")
parser.add_argument("--flac-bits", type=int, choices=(16, 24), default=16, help="signed little-endian PCM bits per sample")
parser.add_argument("--only", help="comma-separated methods, e.g. fast,experimental,zip6,zip6bsd,zip9,rar3,rar3t4,rar5d256")
parser.add_argument("--repeat", type=int, default=1, help="trials per file, reversing method order each time")
parser.add_argument("exe", help="path to shove")
parser.add_argument("files", nargs="+")
options = parser.parse_args()
if options.repeat < 1:
    parser.error("--repeat must be positive")
writer = csv.writer(sys.stdout, lineterminator="\n")
writer.writerow(("file", "method", "input_bytes", "archive_bytes", "pack_s", "unpack_s",
                 "pack_mib", "unpack_mib", "trial", "sha256_input", "sha256_archive"))
for filename in options.files:
    with tempfile.TemporaryDirectory() as directory:
        compare(options, filename, Path(directory))
