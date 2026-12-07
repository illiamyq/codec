from __future__ import annotations

import argparse
import csv
import hashlib
import statistics
import time
from pathlib import Path
from typing import BinaryIO
from urllib.request import urlopen

CHUNK_SIZE = 1024 * 1024


def _read_stream(stream: BinaryIO) -> tuple[int, str]:
    size = 0
    digest = hashlib.sha256()
    while chunk := stream.read(CHUNK_SIZE):
        size += len(chunk)
        digest.update(chunk)
    return size, digest.hexdigest()


def measure_source(source_type: str, source: str) -> tuple[float, int, str]:
    started = time.perf_counter()
    if source_type == "http":
        with urlopen(source, timeout=60) as response:
            size, digest = _read_stream(response)
    elif source_type == "shared_fs":
        with Path(source).open("rb") as stream:
            size, digest = _read_stream(stream)
    else:
        raise ValueError(f"unsupported source type: {source_type}")
    return time.perf_counter() - started, size, digest


def _quartiles(values: list[float]) -> tuple[float, float]:
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0], ordered[0]
    q1, _, q3 = statistics.quantiles(ordered, n=4, method="inclusive")
    return q1, q3


def run_profile(
    shared_path: Path,
    http_url: str,
    repeats: int,
    output: Path,
) -> list[dict[str, float | int | str]]:
    if repeats < 1:
        raise ValueError("repeats must be at least 1")
    if not shared_path.is_file():
        raise FileNotFoundError(f"shared input file not found: {shared_path}")
    sources = (
        ("shared_fs", str(shared_path)),
        ("http", http_url),
    )

    reference_size: int | None = None
    reference_digest: str | None = None
    timings: dict[str, list[float]] = {name: [] for name, _ in sources}
    for source_type, source in sources:
        _, size, digest = measure_source(source_type, source)
        if reference_size is None:
            reference_size, reference_digest = size, digest
        elif size != reference_size or digest != reference_digest:
            raise ValueError("shared and HTTP sources do not contain identical data")

        for _ in range(repeats):
            elapsed, measured_size, measured_digest = measure_source(source_type, source)
            if measured_size != reference_size or measured_digest != reference_digest:
                raise ValueError(f"{source_type} source changed during measurement")
            timings[source_type].append(elapsed)

    assert reference_size is not None
    rows: list[dict[str, float | int | str]] = []
    for source_type, values in timings.items():
        q1, q3 = _quartiles(values)
        median = statistics.median(values)
        rows.append(
            {
                "source_type": source_type,
                "bytes": reference_size,
                "repeats": repeats,
                "median_seconds": median,
                "iqr_seconds": q3 - q1,
                "median_mib_per_second": (
                    reference_size / (1024 * 1024) / median if median > 0 else 0.0
                ),
                "measurement": "warm_cache",
            }
        )

    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compare reading a shared file with downloading the same file over HTTP."
    )
    parser.add_argument("--shared-path", required=True, type=Path)
    parser.add_argument("--http-url", required=True)
    parser.add_argument("--repeats", type=int, default=7)
    parser.add_argument("--output", type=Path, default=Path("results/transfer_profile.csv"))
    args = parser.parse_args()

    for row in run_profile(args.shared_path, args.http_url, args.repeats, args.output):
        print(
            f"{row['source_type']}: median {row['median_seconds']:.6f} s, "
            f"IQR {row['iqr_seconds']:.6f} s, "
            f"{row['median_mib_per_second']:.2f} MiB/s, {row['bytes']} bytes"
        )
    print(f"CSV: {args.output}")
    print("Measurements are warm-cache reads; validate on the intended machines and network.")


if __name__ == "__main__":
    main()
