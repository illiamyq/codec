from __future__ import annotations

import argparse
import asyncio
import json
import math
import shutil
import struct
import time
import uuid
from dataclasses import dataclass
from pathlib import Path

import httpx

MV_HEADER = struct.Struct("<4sHH6I")
MV_VECTOR_BYTES = 8
ME_BLOCK = 16


@dataclass(frozen=True)
class Y4MInfo:
    header: bytes
    width: int
    height: int
    fps_num: int
    fps_den: int
    chroma: str
    frame_bytes: int


@dataclass(frozen=True)
class GopInput:
    index: int
    start_frame: int
    frame_count: int
    reference_path: Path
    current_path: Path


@dataclass(frozen=True)
class SequenceGop:
    index: int
    start_frame: int
    frame_count: int
    input_path: Path


def _read_y4m_info(path: Path) -> Y4MInfo:
    if path.suffix.lower() != ".y4m":
        raise ValueError(f"input must be a .y4m file: {path}")
    with path.open("rb") as source:
        header = source.readline()
    if not header.endswith(b"\n"):
        raise ValueError(f"incomplete Y4M header: {path}")
    try:
        tokens = header.decode("ascii").strip().split()
    except UnicodeDecodeError as error:
        raise ValueError(f"Y4M header must contain ASCII text: {path}") from error
    if not tokens or tokens[0] != "YUV4MPEG2":
        raise ValueError(f"invalid Y4M header: {path}")

    fields = {token[0]: token[1:] for token in tokens[1:] if len(token) > 1}
    try:
        width = int(fields["W"])
        height = int(fields["H"])
    except (KeyError, ValueError) as error:
        raise ValueError(f"Y4M header must have valid W and H values: {path}") from error
    if width <= 0 or height <= 0:
        raise ValueError(f"Y4M dimensions must be positive: {path}")

    fps_num, fps_den = 30, 1
    if "F" in fields and ":" in fields["F"]:
        try:
            fps_num, fps_den = (int(value) for value in fields["F"].split(":", 1))
        except ValueError as error:
            raise ValueError(f"invalid Y4M frame rate: {path}") from error
        if fps_num <= 0 or fps_den <= 0:
            raise ValueError(f"Y4M frame rate must be positive: {path}")

    chroma = fields.get("C", "420jpeg")
    luma_bytes = width * height
    if chroma in {"420", "420jpeg", "420mpeg2", "420paldv"}:
        chroma_width = (width + 1) // 2
        chroma_height = (height + 1) // 2
        frame_bytes = luma_bytes + 2 * chroma_width * chroma_height
    elif chroma == "444":
        frame_bytes = 3 * luma_bytes
    else:
        raise ValueError(f"unsupported Y4M chroma format C{chroma}: {path}")

    return Y4MInfo(header, width, height, fps_num, fps_den, chroma, frame_bytes)


def _read_y4m_frame(source, frame_bytes: int, path: Path) -> tuple[bytes, bytes] | None:
    marker = source.readline()
    if not marker:
        return None
    if not marker.endswith(b"\n"):
        raise ValueError(f"incomplete Y4M frame header: {path}")
    marker_text = marker.rstrip(b"\r\n")
    if not (
        marker_text == b"FRAME"
        or (
            len(marker_text) > 5
            and marker_text.startswith(b"FRAME")
            and marker_text[5:6].isspace()
        )
    ):
        raise ValueError(f"invalid Y4M frame marker: {path}")
    frame = source.read(frame_bytes)
    if len(frame) != frame_bytes:
        raise ValueError(f"truncated Y4M frame: {path}")
    return marker, frame


def split_y4m_pair(
    reference_path: Path,
    current_path: Path,
    shared_dir: Path,
    gop_frames: int,
) -> tuple[Path, list[GopInput]]:
    if gop_frames < 1:
        raise ValueError("GOP frame count must be at least 1")
    if not reference_path.is_file():
        raise FileNotFoundError(f"reference Y4M input not found: {reference_path}")
    if not current_path.is_file():
        raise FileNotFoundError(f"current Y4M input not found: {current_path}")

    reference_info = _read_y4m_info(reference_path)
    current_info = _read_y4m_info(current_path)
    if (
        reference_info.width,
        reference_info.height,
        reference_info.fps_num,
        reference_info.fps_den,
        reference_info.chroma,
    ) != (
        current_info.width,
        current_info.height,
        current_info.fps_num,
        current_info.fps_den,
        current_info.chroma,
    ):
        raise ValueError("reference and current Y4M inputs must have matching video formats")

    run_dir = shared_dir.resolve() / f"me-gop-{uuid.uuid4().hex}"
    run_dir.mkdir(parents=True, exist_ok=False)
    gops: list[GopInput] = []
    reference_output = None
    current_output = None
    frame_count = 0
    total_frames = 0

    def close_gop() -> None:
        nonlocal reference_output, current_output, frame_count
        if reference_output is None or current_output is None:
            return
        reference_output.close()
        current_output.close()
        gops.append(
            GopInput(
                index=len(gops),
                start_frame=total_frames - frame_count,
                frame_count=frame_count,
                reference_path=run_dir / f"gop-{len(gops):05d}-reference.y4m",
                current_path=run_dir / f"gop-{len(gops):05d}-current.y4m",
            )
        )
        reference_output = None
        current_output = None
        frame_count = 0

    try:
        with reference_path.open("rb") as reference, current_path.open("rb") as current:
            reference.readline()
            current.readline()
            while True:
                reference_frame = _read_y4m_frame(
                    reference,
                    reference_info.frame_bytes,
                    reference_path,
                )
                current_frame = _read_y4m_frame(
                    current,
                    current_info.frame_bytes,
                    current_path,
                )
                if (reference_frame is None) != (current_frame is None):
                    raise ValueError("reference and current Y4M inputs have different frame counts")
                if reference_frame is None or current_frame is None:
                    break

                if reference_output is None or current_output is None:
                    reference_output = (
                        run_dir / f"gop-{len(gops):05d}-reference.y4m"
                    ).open("wb")
                    current_output = (
                        run_dir / f"gop-{len(gops):05d}-current.y4m"
                    ).open("wb")
                    reference_output.write(reference_info.header)
                    current_output.write(current_info.header)

                reference_output.write(reference_frame[0])
                reference_output.write(reference_frame[1])
                current_output.write(current_frame[0])
                current_output.write(current_frame[1])
                frame_count += 1
                total_frames += 1
                if frame_count == gop_frames:
                    close_gop()
    finally:
        if reference_output is not None:
            reference_output.close()
        if current_output is not None:
            current_output.close()

    if total_frames == 0:
        raise ValueError("Y4M inputs contain no frames")
    if frame_count:
        close_gop()
    return run_dir, gops


def split_y4m_sequence(
    input_path: Path,
    shared_dir: Path,
    gop_frames: int,
) -> tuple[Path, list[SequenceGop]]:
    if gop_frames < 1:
        raise ValueError("GOP frame count must be at least 1")
    if not input_path.is_file():
        raise FileNotFoundError(f"Y4M input not found: {input_path}")

    info = _read_y4m_info(input_path)
    if info.chroma not in {"420", "420jpeg", "420mpeg2", "420paldv"}:
        raise ValueError("P-frame GOP splitting supports Y4M 4:2:0 only")

    run_dir = shared_dir.resolve() / f"pframe-gop-{uuid.uuid4().hex}"
    run_dir.mkdir(parents=True, exist_ok=False)
    gops: list[SequenceGop] = []
    output = None
    frame_count = 0
    total_frames = 0

    def close_gop() -> None:
        nonlocal output, frame_count
        if output is None:
            return
        output.close()
        gops.append(
            SequenceGop(
                index=len(gops),
                start_frame=total_frames - frame_count,
                frame_count=frame_count,
                input_path=run_dir / f"gop-{len(gops):05d}.y4m",
            )
        )
        output = None
        frame_count = 0

    try:
        with input_path.open("rb") as source:
            source.readline()
            while True:
                frame = _read_y4m_frame(source, info.frame_bytes, input_path)
                if frame is None:
                    break
                if output is None:
                    output = (run_dir / f"gop-{len(gops):05d}.y4m").open("wb")
                    output.write(info.header)
                output.write(frame[0])
                output.write(frame[1])
                frame_count += 1
                total_frames += 1
                if frame_count == gop_frames:
                    close_gop()
    finally:
        if output is not None:
            output.close()

    if total_frames == 0:
        raise ValueError("Y4M input contains no frames")
    if frame_count:
        close_gop()
    return run_dir, gops


def estimate_me_work_units(width: int, height: int, frames: int, radius: int) -> float:
    if min(width, height, frames, radius) <= 0:
        raise ValueError("dimensions, frame count, and radius must be positive")
    padded_width = (width + ME_BLOCK - 1) // ME_BLOCK * ME_BLOCK
    padded_height = (height + ME_BLOCK - 1) // ME_BLOCK * ME_BLOCK
    horizontal_candidates = sum(
        min(position, radius) + min(padded_width - ME_BLOCK - position, radius) + 1
        for position in range(0, padded_width, ME_BLOCK)
    )
    vertical_candidates = sum(
        min(position, radius) + min(padded_height - ME_BLOCK - position, radius) + 1
        for position in range(0, padded_height, ME_BLOCK)
    )
    return float(frames * horizontal_candidates * vertical_candidates * ME_BLOCK**2)


def estimate_pframe_work_units(width: int, height: int, frames: int, radius: int) -> float:
    if min(width, height, frames, radius) <= 0:
        raise ValueError("dimensions, frame count, and radius must be positive")
    intra_and_reconstruction = frames * width * height
    motion_search = (
        estimate_me_work_units(width, height, frames - 1, radius)
        if frames > 1
        else 0.0
    )
    return float(intra_and_reconstruction + motion_search)


def merge_motion_vectors(input_paths: list[Path], output_path: Path) -> int:
    if not input_paths:
        raise ValueError("at least one motion-vector output is required")
    output_resolved = output_path.resolve()
    if any(path.resolve() == output_resolved for path in input_paths):
        raise ValueError("merged output must not overwrite a GOP result")

    expected_header: tuple[bytes, int, int, int, int, int, int, int] | None = None
    total_frames = 0
    vector_count_per_frame = 0
    for path in input_paths:
        if not path.is_file():
            raise FileNotFoundError(f"GOP motion-vector output not found: {path}")
        with path.open("rb") as source:
            raw_header = source.read(MV_HEADER.size)
        if len(raw_header) != MV_HEADER.size:
            raise ValueError(f"invalid motion-vector header: {path}")
        fields = MV_HEADER.unpack(raw_header)
        magic, version, block, width, height, columns, rows, radius, frames = fields
        if magic != b"MEMV" or version != 1 or block != ME_BLOCK:
            raise ValueError(f"unsupported motion-vector output format: {path}")
        if (
            width <= 0
            or height <= 0
            or columns != (width + ME_BLOCK - 1) // ME_BLOCK
            or rows != (height + ME_BLOCK - 1) // ME_BLOCK
            or not 1 <= radius <= 128
            or frames <= 0
        ):
            raise ValueError(f"invalid motion-vector metadata: {path}")
        header = (magic, version, block, width, height, columns, rows, radius)
        if expected_header is None:
            expected_header = header
            vector_count_per_frame = columns * rows
        elif header != expected_header:
            raise ValueError("GOP motion-vector headers do not match")
        expected_size = MV_HEADER.size + frames * vector_count_per_frame * MV_VECTOR_BYTES
        if path.stat().st_size != expected_size:
            raise ValueError(f"motion-vector file has an invalid size: {path}")
        total_frames += frames

    if total_frames == 0 or total_frames > 0xFFFFFFFF:
        raise ValueError("total motion-vector frame count is outside the supported range")
    if expected_header is None:
        raise ValueError("no valid motion-vector headers found")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    magic, version, block, width, height, columns, rows, radius = expected_header
    with output_resolved.open("wb") as output:
        output.write(
            MV_HEADER.pack(
                magic,
                version,
                block,
                width,
                height,
                columns,
                rows,
                radius,
                total_frames,
            )
        )
        for path in input_paths:
            with path.open("rb") as source:
                source.seek(MV_HEADER.size)
                shutil.copyfileobj(source, output, length=1024 * 1024)
    return total_frames


async def _submit_and_wait(
    api_url: str,
    gops: list[GopInput],
    width: int,
    height: int,
    radius: int,
    device: str,
    threads: int | None,
    timeout_seconds: float,
    poll_interval: float,
) -> list[dict[str, object]]:
    base_url = api_url.rstrip("/")
    async with httpx.AsyncClient(timeout=30.0) as client:
        submitted: list[tuple[GopInput, str, float]] = []
        for gop in gops:
            work_units = estimate_me_work_units(width, height, gop.frame_count, radius)
            body: dict[str, object] = {
                "kind": "me",
                "work_units": work_units,
                "reference_path": str(gop.reference_path),
                "current_path": str(gop.current_path),
                "radius": radius,
                "device": device,
            }
            if threads is not None:
                body["threads"] = threads
            response = await client.post(f"{base_url}/jobs", json=body)
            response.raise_for_status()
            job_id = response.json()["job_id"]
            submitted.append((gop, job_id, work_units))

        pending = {job_id for _, job_id, _ in submitted}
        completed: dict[str, dict[str, object]] = {}
        deadline = time.monotonic() + timeout_seconds
        while pending:
            job_ids = sorted(pending)
            responses = await asyncio.gather(
                *(client.get(f"{base_url}/jobs/{job_id}") for job_id in job_ids)
            )
            for job_id, response in zip(job_ids, responses, strict=True):
                response.raise_for_status()
                record = response.json()
                if record["status"] == "failed":
                    raise RuntimeError(
                        f"motion-estimation job {job_id} failed: {record.get('error', 'unknown error')}"
                    )
                if record["status"] == "completed":
                    completed[job_id] = record
                    pending.discard(job_id)
            if not pending:
                break
            if time.monotonic() >= deadline:
                raise TimeoutError(
                    f"timed out waiting for motion-estimation jobs: {', '.join(sorted(pending))}"
                )
            await asyncio.sleep(poll_interval)

    results: list[dict[str, object]] = []
    for gop, job_id, work_units in submitted:
        record = completed[job_id]
        result = json.loads(record["result"])
        results.append(
            {
                "index": gop.index,
                "start_frame": gop.start_frame,
                "frame_count": gop.frame_count,
                "job_id": job_id,
                "work_units": work_units,
                "output_path": result["output_path"],
                "duration_seconds": float(record["duration_seconds"]),
                "stage_timings": result["stage_timings"],
            }
        )
    return results


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Split paired Y4M sequences into GOP jobs and merge their motion vectors."
    )
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--current", type=Path, required=True)
    parser.add_argument("--gop-frames", type=int, required=True)
    parser.add_argument(
        "--shared-dir",
        type=Path,
        required=True,
        help="directory visible at the same path to the submitter and every worker",
    )
    parser.add_argument("--api-url", default="http://127.0.0.1:8000")
    parser.add_argument("--radius", type=int, default=16)
    parser.add_argument("--device", choices=("cpu", "omp", "cuda"), default="cpu")
    parser.add_argument("--threads", type=int)
    parser.add_argument("--timeout", type=float, default=3600.0)
    parser.add_argument("--poll-interval", type=float, default=1.0)
    args = parser.parse_args()

    if args.device != "omp" and args.threads is not None:
        parser.error("--threads can only be used with --device omp")
    if args.threads is not None and args.threads < 1:
        parser.error("--threads must be at least 1")
    if not 1 <= args.radius <= 128:
        parser.error("--radius must be in the range 1..128")
    if not math.isfinite(args.timeout) or args.timeout <= 0:
        parser.error("--timeout must be positive")
    if not math.isfinite(args.poll_interval) or args.poll_interval <= 0:
        parser.error("--poll-interval must be positive")

    run_dir, gops = split_y4m_pair(
        args.reference,
        args.current,
        args.shared_dir,
        args.gop_frames,
    )
    info = _read_y4m_info(gops[0].current_path)
    results = asyncio.run(
        _submit_and_wait(
            args.api_url,
            gops,
            info.width,
            info.height,
            args.radius,
            args.device,
            args.threads,
            args.timeout,
            args.poll_interval,
        )
    )
    output_path = run_dir / "motion_vectors.mv.bin"
    total_frames = merge_motion_vectors(
        [Path(str(result["output_path"])) for result in results],
        output_path,
    )
    manifest_path = run_dir / "manifest.json"
    manifest_path.write_text(
        json.dumps(
            {
                "reference": str(args.reference.resolve()),
                "current": str(args.current.resolve()),
                "width": info.width,
                "height": info.height,
                "radius": args.radius,
                "device": args.device,
                "threads": args.threads,
                "gop_frames": args.gop_frames,
                "total_frames": total_frames,
                "output_path": str(output_path),
                "jobs": results,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"Completed {len(gops)} GOP jobs ({total_frames} frames).")
    print(f"Motion vectors: {output_path}")
    print(f"Job manifest: {manifest_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
