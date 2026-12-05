from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import shutil
import statistics
import subprocess
import time
import uuid
from pathlib import Path

ENCODERS = ("mycodec-cpu", "mycodec-omp", "mycodec-cuda", "x264", "nvenc")
DEFAULT_ENCODERS = ("mycodec-cpu", "mycodec-omp", "mycodec-cuda", "x264")
REPO_ROOT = Path(__file__).resolve().parents[2]
RUN_FIELDS = (
    "encoder",
    "run",
    "status",
    "wall_seconds",
    "output_bytes",
    "output_file",
    "quality_config",
    "command",
    "stage_timings",
    "error",
    "input_sha256",
    "input_bytes",
    "width",
    "height",
    "git_commit",
    "git_dirty",
    "mycodec_sha256",
    "ffmpeg_version",
)
SUMMARY_FIELDS = (
    "encoder",
    "status",
    "runs_requested",
    "runs_succeeded",
    "wall_median_seconds",
    "wall_iqr_seconds",
    "output_bytes_median",
    "quality_config",
)


def _read_y4m_dimensions(input_path: Path) -> tuple[int, int]:
    if input_path.suffix.lower() != ".y4m":
        raise ValueError("benchmark input must be a .y4m file")
    with input_path.open("rb") as source:
        header_bytes = source.readline()
    try:
        tokens = header_bytes.decode("ascii").strip().split()
    except UnicodeDecodeError as error:
        raise ValueError("Y4M header must contain ASCII text") from error
    if not tokens or tokens[0] != "YUV4MPEG2":
        raise ValueError("input does not have a YUV4MPEG2 header")

    fields = {token[0]: token[1:] for token in tokens[1:] if len(token) > 1}
    try:
        width = int(fields["W"])
        height = int(fields["H"])
    except (KeyError, ValueError) as error:
        raise ValueError("Y4M header must contain valid W and H values") from error
    if width <= 0 or height <= 0:
        raise ValueError("Y4M width and height must be positive")
    if fields.get("C", "420jpeg") not in {
        "420",
        "420jpeg",
        "420mpeg2",
        "420paldv",
    }:
        raise ValueError("mycodec benchmark requires Y4M 4:2:0 input")
    return width, height


def _file_sha256(path: Path) -> tuple[int, str]:
    digest = hashlib.sha256()
    size = 0
    with path.open("rb") as source:
        while chunk := source.read(1024 * 1024):
            size += len(chunk)
            digest.update(chunk)
    return size, digest.hexdigest()


def _git_version() -> tuple[str, bool]:
    commit = subprocess.run(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "--short", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
        encoding="utf-8",
    ).stdout.strip()
    status = subprocess.run(
        ["git", "-C", str(REPO_ROOT), "status", "--porcelain"],
        check=True,
        capture_output=True,
        text=True,
        encoding="utf-8",
    ).stdout
    return commit, bool(status.strip())


def _ffmpeg_info(ffmpeg: str, encoders: list[str]) -> tuple[str, str]:
    executable = shutil.which(ffmpeg)
    if executable is None:
        raise FileNotFoundError(f"FFmpeg executable not found: {ffmpeg}")

    version = subprocess.run(
        [executable, "-version"],
        check=True,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    ).stdout.splitlines()[0]
    required = set()
    if "x264" in encoders:
        required.add("libx264")
    if "nvenc" in encoders:
        required.add("h264_nvenc")
    if required:
        listing = subprocess.run(
            [executable, "-hide_banner", "-encoders"],
            check=True,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        available = {
            parts[1]
            for line in (listing.stdout + listing.stderr).splitlines()
            if len(parts := line.split()) >= 2
        }
        missing = sorted(required - available)
        if missing:
            raise RuntimeError(f"FFmpeg is missing requested encoder(s): {', '.join(missing)}")
    return executable, version


def _quality_config(
    encoder: str,
    quality: int,
    x264_crf: int,
    nvenc_cq: int,
) -> str:
    if encoder.startswith("mycodec-"):
        return f"quality={quality}"
    if encoder == "x264":
        return f"preset=medium,crf={x264_crf}"
    return f"preset=p4,rc=vbr,cq={nvenc_cq},b:v=0"


def _build_command(
    encoder: str,
    mycodec: Path,
    ffmpeg: str,
    input_path: Path,
    output_path: Path,
    stats_path: Path,
    width: int,
    height: int,
    quality: int,
    x264_crf: int,
    nvenc_cq: int,
    threads: int,
) -> list[str]:
    if encoder.startswith("mycodec-"):
        device = encoder.removeprefix("mycodec-")
        command = [
            str(mycodec),
            "encode",
            "--mode",
            "intra",
            "--device",
            device,
            "--quality",
            str(quality),
            "--size",
            f"{width}x{height}",
            "--json",
            str(stats_path),
        ]
        if device != "cpu":
            command.extend(["--threads", str(threads)])
        command.extend([str(input_path), str(output_path)])
        return command

    command = [
        ffmpeg,
        "-y",
        "-nostdin",
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        str(input_path),
        "-map",
        "0:v:0",
        "-an",
    ]
    if encoder == "x264":
        command.extend(
            [
                "-c:v",
                "libx264",
                "-preset",
                "medium",
                "-crf",
                str(x264_crf),
                "-threads",
                str(threads),
                "-pix_fmt",
                "yuv420p",
            ]
        )
    else:
        command.extend(
            [
                "-c:v",
                "h264_nvenc",
                "-preset",
                "p4",
                "-rc",
                "vbr",
                "-cq",
                str(nvenc_cq),
                "-b:v",
                "0",
                "-pix_fmt",
                "yuv420p",
            ]
        )
    command.append(str(output_path))
    return command


def _iqr(values: list[float]) -> float:
    if len(values) < 2:
        return 0.0
    quartiles = statistics.quantiles(values, n=4, method="inclusive")
    return quartiles[2] - quartiles[0]


def _write_csv(path: Path, fields: tuple[str, ...], rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def run_profile(
    input_path: Path,
    mycodec: Path,
    encoders: list[str],
    repeats: int,
    quality: int,
    x264_crf: int,
    nvenc_cq: int,
    threads: int,
    timeout_seconds: float,
    ffmpeg: str,
    output_csv: Path,
    artifact_dir: Path,
) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    if not input_path.is_file():
        raise FileNotFoundError(f"Y4M input not found: {input_path}")
    input_path = input_path.resolve()
    width, height = _read_y4m_dimensions(input_path)
    if len(set(encoders)) != len(encoders):
        raise ValueError("encoder names must not be repeated")
    if any(encoder not in ENCODERS for encoder in encoders):
        raise ValueError("unsupported encoder requested")
    if repeats < 1:
        raise ValueError("repeats must be at least 1")
    if not 1 <= quality <= 100:
        raise ValueError("mycodec quality must be in the range 1..100")
    if not 0 <= x264_crf <= 51 or not 0 <= nvenc_cq <= 51:
        raise ValueError("FFmpeg CRF/CQ values must be in the range 0..51")
    if threads < 1:
        raise ValueError("threads must be at least 1")
    if timeout_seconds <= 0:
        raise ValueError("timeout must be positive")

    selected_mycodec = any(encoder.startswith("mycodec-") for encoder in encoders)
    if selected_mycodec:
        mycodec = mycodec.resolve(strict=True)
        if not mycodec.is_file():
            raise FileNotFoundError(f"mycodec executable not found: {mycodec}")
        mycodec_hash = _file_sha256(mycodec)[1]
    else:
        mycodec_hash = ""

    selected_ffmpeg = any(encoder in ("x264", "nvenc") for encoder in encoders)
    ffmpeg_executable, ffmpeg_version = (
        _ffmpeg_info(ffmpeg, encoders) if selected_ffmpeg else ("", "")
    )
    input_bytes, input_hash = _file_sha256(input_path)
    git_commit, git_dirty = _git_version()
    run_id = f"{time.strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:8]}"
    artifact_dir = artifact_dir.resolve() / run_id
    output_csv = output_csv.resolve()
    run_rows: list[dict[str, object]] = []

    for encoder in encoders:
        for run_number in range(1, repeats + 1):
            extension = ".mjpeg" if encoder.startswith("mycodec-") else ".mp4"
            output_path = artifact_dir / encoder / f"run-{run_number}{extension}"
            stats_path = artifact_dir / encoder / f"run-{run_number}.json"
            output_path.parent.mkdir(parents=True, exist_ok=True)
            command = _build_command(
                encoder,
                mycodec,
                ffmpeg_executable,
                input_path,
                output_path,
                stats_path,
                width,
                height,
                quality,
                x264_crf,
                nvenc_cq,
                threads,
            )
            started = time.perf_counter()
            status = "ok"
            error_message = ""
            stage_timings: object = ""
            try:
                result = subprocess.run(
                    command,
                    cwd=REPO_ROOT,
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    timeout=timeout_seconds,
                    check=False,
                )
                if result.returncode != 0:
                    status = "failed"
                    error_message = (result.stderr or result.stdout)[-4000:]
                elif not output_path.is_file():
                    status = "failed"
                    error_message = "encoder exited successfully without creating output"
                elif encoder.startswith("mycodec-"):
                    try:
                        stage_timings = json.loads(stats_path.read_text(encoding="utf-8"))
                    except (OSError, json.JSONDecodeError) as error:
                        status = "failed"
                        error_message = f"invalid or missing stage timing JSON: {error}"
            except subprocess.TimeoutExpired:
                status = "failed"
                error_message = f"encoder exceeded timeout of {timeout_seconds:g} seconds"
            except OSError as error:
                status = "failed"
                error_message = str(error)
            wall_seconds = time.perf_counter() - started
            run_rows.append(
                {
                    "encoder": encoder,
                    "run": run_number,
                    "status": status,
                    "wall_seconds": wall_seconds,
                    "output_bytes": output_path.stat().st_size if output_path.is_file() else "",
                    "output_file": str(output_path) if output_path.is_file() else "",
                    "quality_config": _quality_config(encoder, quality, x264_crf, nvenc_cq),
                    "command": json.dumps(command, ensure_ascii=False),
                    "stage_timings": json.dumps(stage_timings, ensure_ascii=False)
                    if stage_timings
                    else "",
                    "error": error_message,
                    "input_sha256": input_hash,
                    "input_bytes": input_bytes,
                    "width": width,
                    "height": height,
                    "git_commit": git_commit,
                    "git_dirty": git_dirty,
                    "mycodec_sha256": mycodec_hash,
                    "ffmpeg_version": ffmpeg_version,
                }
            )

    summary_rows: list[dict[str, object]] = []
    for encoder in encoders:
        encoder_rows = [row for row in run_rows if row["encoder"] == encoder]
        successful = [row for row in encoder_rows if row["status"] == "ok"]
        durations = [float(row["wall_seconds"]) for row in successful]
        sizes = [int(row["output_bytes"]) for row in successful]
        summary_rows.append(
            {
                "encoder": encoder,
                "status": "ok" if len(successful) == repeats else "failed",
                "runs_requested": repeats,
                "runs_succeeded": len(successful),
                "wall_median_seconds": statistics.median(durations) if durations else "",
                "wall_iqr_seconds": _iqr(durations) if durations else "",
                "output_bytes_median": statistics.median(sizes) if sizes else "",
                "quality_config": _quality_config(encoder, quality, x264_crf, nvenc_cq),
            }
        )

    summary_csv = output_csv.with_name(f"{output_csv.stem}_summary{output_csv.suffix}")
    _write_csv(output_csv, RUN_FIELDS, run_rows)
    _write_csv(summary_csv, SUMMARY_FIELDS, summary_rows)
    return run_rows, summary_rows


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Measure intra-encode wall time and output size for mycodec and FFmpeg."
    )
    parser.add_argument("--input", type=Path, required=True, help="YUV4MPEG2 4:2:0 input")
    parser.add_argument("--mycodec", type=Path, default=Path("../build-ninja/mycodec.exe"))
    parser.add_argument("--ffmpeg", default="ffmpeg")
    parser.add_argument(
        "--encoders",
        nargs="+",
        choices=ENCODERS,
        default=list(DEFAULT_ENCODERS),
    )
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--quality", type=int, default=90, help="mycodec quality 1..100")
    parser.add_argument("--x264-crf", type=int, default=23)
    parser.add_argument("--nvenc-cq", type=int, default=23)
    parser.add_argument("--threads", type=int, default=os.cpu_count() or 1)
    parser.add_argument("--timeout", type=float, default=3600.0)
    parser.add_argument("--output", type=Path, default=Path("results/encoder_profile.csv"))
    parser.add_argument("--artifact-dir", type=Path, default=Path("data/encoder_runs"))
    args = parser.parse_args()

    run_rows, summary_rows = run_profile(
        input_path=args.input,
        mycodec=args.mycodec,
        encoders=args.encoders,
        repeats=args.repeats,
        quality=args.quality,
        x264_crf=args.x264_crf,
        nvenc_cq=args.nvenc_cq,
        threads=args.threads,
        timeout_seconds=args.timeout,
        ffmpeg=args.ffmpeg,
        output_csv=args.output,
        artifact_dir=args.artifact_dir,
    )
    for row in summary_rows:
        print(
            f"{row['encoder']}: {row['status']}, "
            f"{row['runs_succeeded']}/{row['runs_requested']} runs, "
            f"median {row['wall_median_seconds']} s, "
            f"median output {row['output_bytes_median']} B"
        )
    output = args.output.resolve()
    print(f"Run data: {output}")
    print(f"Summary: {output.with_name(f'{output.stem}_summary{output.suffix}')}")
    if any(row["status"] != "ok" for row in run_rows):
        print("One or more encoder runs failed; see the CSV error column.")
        return 1
    print("Quality settings differ across encoders; this profile does not compare visual quality.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
