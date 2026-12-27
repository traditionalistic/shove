"""Summarize benchmark.py logs using the median of whole-corpus trials."""

import argparse
from collections import defaultdict
import csv
from decimal import Decimal
from fnmatch import fnmatch
from pathlib import Path
from statistics import median
import sys


def summarize(rows):
    inputs = {}
    methods = defaultdict(lambda: defaultdict(dict))
    for row in rows:
        name = row["file"]
        identity = (int(row["input_bytes"]), row["sha256_input"])
        if inputs.setdefault(name, identity) != identity:
            raise ValueError(f"Input changed between trials for {name}")
        trial = methods[row["method"]][int(row["trial"])]
        if name in trial:
            raise ValueError(f"Duplicate measurement for {name}, {row['method']}, trial {row['trial']}")
        trial[name] = row

    for method, trials in methods.items():
        for number, trial in trials.items():
            if trial.keys() != inputs.keys():
                missing = ", ".join(sorted(inputs.keys() - trial.keys()))
                raise ValueError(f"Missing files for {method}, trial {number} ({missing})")

        def whole_trial(key):
            return median(sum(Decimal(r[key]) for r in trial.values()) for trial in trials.values())

        def peak(key):
            return max(Decimal(r[key]) for trial in trials.values() for r in trial.values())

        yield (
            method,
            len(trials),
            len(inputs),
            sum(n for n, _ in inputs.values()),
            whole_trial("archive_bytes"),
            whole_trial("pack_s"),
            whole_trial("unpack_s"),
            peak("pack_mib"),
            peak("unpack_mib"),
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", type=Path)
    parser.add_argument("--profile", help="select a profile from a combined log")
    parser.add_argument("--max-bytes", type=int, help="include inputs up to this many bytes")
    parser.add_argument(
        "--include", action="append", default=[], help="select a file glob, e.g. 'silesia/*'"
    )
    parser.add_argument(
        "--exclude", action="append", default=[], help="skip a file glob, e.g. 'repeat/*'"
    )
    args = parser.parse_args()
    groups = defaultdict(list)
    with args.log.open(encoding="utf-8", newline="") as log:
        for row in csv.DictReader(log):
            profile = row.get("profile", "")
            if args.profile is not None and args.profile != profile:
                continue
            if args.max_bytes is not None and int(row["input_bytes"]) > args.max_bytes:
                continue
            if args.include and not any(fnmatch(row["file"], pattern) for pattern in args.include):
                continue
            if any(fnmatch(row["file"], pattern) for pattern in args.exclude):
                continue
            groups[profile].append(row)
    if not groups:
        parser.error("no matching measurements")

    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(
        (
            "profile",
            "method",
            "trials",
            "files",
            "input_bytes",
            "archive_bytes",
            "pack_s",
            "unpack_s",
            "pack_mib",
            "unpack_mib",
        )
    )
    for profile, rows in groups.items():
        for result in summarize(rows):
            writer.writerow((profile, *result))


if __name__ == "__main__":
    main()
