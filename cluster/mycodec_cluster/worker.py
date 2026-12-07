from __future__ import annotations

import argparse
import asyncio
import json
import logging
import math
import os
import socket
import time
import tempfile
import uuid
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit
from urllib.request import urlopen

from redis.asyncio import Redis
from redis.exceptions import RedisError

from mycodec_cluster.app import (
    JOB_PREFIX,
    WORKER_PREFIX,
    WORKER_QUEUE_PREFIX,
    _decode_hash,
    _decode_text,
    JobRequest,
)

HEARTBEAT_SECONDS = 2.0
logger = logging.getLogger(__name__)


def _codec_args(
    request: JobRequest,
    executable: str,
    input_path: Path,
    output_path: Path,
    timing_path: Path,
) -> list[str]:
    if request.kind != "codec":
        raise ValueError("codec execution requires a codec job with input_path")

    args = [
        executable,
        "encode",
        "--mode",
        "intra",
        "--device",
        request.device,
        "--quality",
        str(request.quality),
        "--size",
        f"{request.width}x{request.height}",
        "--fps",
        str(request.fps),
        "--json",
        str(timing_path),
    ]
    if request.restart >= 0:
        args.extend(["--restart", str(request.restart)])
    if request.threads is not None:
        args.extend(["--threads", str(request.threads)])
    args.extend([str(input_path), str(output_path)])
    return args


def _me_args(
    request: JobRequest,
    executable: str,
    reference_path: Path,
    current_path: Path,
    output_path: Path,
    timing_path: Path,
) -> list[str]:
    if request.kind != "me":
        raise ValueError("motion-estimation execution requires an me job")

    args = [
        executable,
        "me",
        "--algo",
        "fs",
        "--radius",
        str(request.radius),
        "--device",
        request.device,
        "--json",
        str(timing_path),
    ]
    if request.threads is not None:
        args.extend(["--threads", str(request.threads)])
    args.extend([
        str(reference_path),
        str(current_path),
        str(output_path),
    ])
    return args


def _pframe_args(
    request: JobRequest,
    executable: str,
    input_path: Path,
    output_dir: Path,
) -> list[str]:
    if request.kind != "pframe" or not request.input_path:
        raise ValueError("P-frame execution requires a pframe job with input_path")

    return [
        executable,
        "pframe",
        "--quality",
        str(request.quality),
        "--radius",
        str(request.radius),
        str(input_path),
        str(output_dir),
    ]


def _download_input(uri: str, destination: Path) -> Path:
    destination.parent.mkdir(parents=True, exist_ok=True)
    with urlopen(uri, timeout=60) as response, destination.open("wb") as output:
        while chunk := response.read(1024 * 1024):
            output.write(chunk)
    return destination


async def _prepare_input(
    uri: str,
    temporary_dir: Path,
    name: str = "input",
) -> tuple[Path, float | None]:
    if uri.startswith(("http://", "https://")):
        started = time.perf_counter()
        local_path = await asyncio.to_thread(
            _download_input,
            uri,
            temporary_dir / f"{name}{Path(urlsplit(uri).path).suffix}",
        )
        return local_path, time.perf_counter() - started

    local_path = Path(uri)
    if not local_path.is_file():
        raise FileNotFoundError(f"input file is not accessible to this worker: {uri}")
    return local_path, None


async def _heartbeat(
    redis: Redis,
    worker_id: str,
    speed: float,
    capabilities: list[str],
) -> None:
    key = f"{WORKER_PREFIX}{worker_id}"
    while True:
        try:
            await redis.sadd("mycodec:workers", worker_id)
            await redis.hsetnx(key, "assigned_work", 0)
            await redis.hset(
                key,
                mapping={
                    "last_seen": time.time(),
                    "speed": speed,
                    "capabilities": json.dumps(capabilities),
                },
            )
        except RedisError as error:
            logger.warning("Worker %s could not update Redis heartbeat: %s", worker_id, error)
        await asyncio.sleep(HEARTBEAT_SECONDS)


async def _run_codec(
    args: list[str],
    timeout_seconds: float,
) -> tuple[int, str, str]:
    process = await asyncio.create_subprocess_exec(
        *args,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    try:
        stdout, stderr = await asyncio.wait_for(
            process.communicate(),
            timeout=timeout_seconds,
        )
    except asyncio.TimeoutError:
        process.kill()
        await process.wait()
        raise TimeoutError(f"codec process exceeded {timeout_seconds:g} seconds")
    return (
        process.returncode or 0,
        stdout.decode(errors="replace"),
        stderr.decode(errors="replace"),
    )


async def _execute_job(
    redis: Redis,
    worker_id: str,
    job_id: str,
    speed: float,
    output_dir: Path,
    codec_path: str | None,
    timeout_seconds: float,
) -> None:
    job_key = f"{JOB_PREFIX}{job_id}"
    record = _decode_hash(await redis.hgetall(job_key))
    if record.get("status") != "assigned" or record.get("worker_id") != worker_id:
        return

    request = JobRequest.model_validate_json(record["request"])
    started_at = time.time()
    started = time.perf_counter()
    await redis.hset(
        job_key,
        mapping={"status": "running", "started_at": started_at, "updated_at": started_at},
    )
    result: dict[str, Any] = {}
    error_message: str | None = None
    try:
        if request.kind == "simulation":
            await asyncio.sleep(request.work_units / speed)
            result["execution"] = "simulated"
        else:
            if codec_path is None:
                raise RuntimeError("MYCODEC_PATH must be set for codec, me, and pframe jobs")
            output_dir.mkdir(parents=True, exist_ok=True)
            timing_path = output_dir / f"{job_id}.json"
            with tempfile.TemporaryDirectory(prefix=f"mycodec-{job_id}-") as temporary:
                temporary_dir = Path(temporary)
                transfer_seconds: float | None = None
                reference_transfer: float | None = None
                current_transfer: float | None = None
                if request.kind == "codec":
                    output_path = output_dir / f"{job_id}.mjpeg"
                    input_path, transfer_seconds = await _prepare_input(
                        request.input_path or "",
                        temporary_dir,
                    )
                    args = _codec_args(
                        request,
                        codec_path,
                        input_path,
                        output_path,
                        timing_path,
                    )
                elif request.kind == "me":
                    output_path = output_dir / f"{job_id}.mv.bin"
                    reference_path, reference_transfer = await _prepare_input(
                        request.reference_path or "",
                        temporary_dir,
                        "reference",
                    )
                    current_path, current_transfer = await _prepare_input(
                        request.current_path or "",
                        temporary_dir,
                        "current",
                    )
                    args = _me_args(
                        request,
                        codec_path,
                        reference_path,
                        current_path,
                        output_path,
                        timing_path,
                    )
                else:
                    output_path = output_dir / f"{job_id}.pframe"
                    input_path, transfer_seconds = await _prepare_input(
                        request.input_path or "",
                        temporary_dir,
                    )
                    args = _pframe_args(
                        request,
                        codec_path,
                        input_path,
                        output_path,
                    )
                return_code, stdout, stderr = await _run_codec(args, timeout_seconds)
                if return_code != 0:
                    raise RuntimeError((stderr or stdout)[-4000:] or f"codec exited {return_code}")
                result["execution"] = {
                    "codec": "codec",
                    "me": "motion_estimation",
                    "pframe": "pframe",
                }[request.kind]
                if request.kind == "pframe":
                    reconstruction_path = output_path / "reconstruction.y4m"
                    quality_path = output_path / "quality.csv"
                    motion_vectors_path = output_path / "motion_vectors.mv.bin"
                    if not all(path.is_file() for path in (
                        reconstruction_path,
                        quality_path,
                        motion_vectors_path,
                    )):
                        raise RuntimeError("P-frame command did not produce all GOP outputs")
                    result["output_path"] = str(reconstruction_path.resolve())
                    result["quality_path"] = str(quality_path.resolve())
                    result["output_bytes"] = sum(
                        file.stat().st_size for file in output_path.rglob("*") if file.is_file()
                    )
                else:
                    result["output_path"] = str(output_path.resolve())
                    result["output_bytes"] = output_path.stat().st_size
                    result["stage_timings"] = json.loads(timing_path.read_text(encoding="utf-8"))
                if request.kind == "codec":
                    if transfer_seconds is not None:
                        result["input_transfer_seconds"] = transfer_seconds
                elif request.kind == "me":
                    if reference_transfer is not None:
                        result["reference_transfer_seconds"] = reference_transfer
                    if current_transfer is not None:
                        result["current_transfer_seconds"] = current_transfer
    except Exception as error:
        error_message = str(error)

    duration = time.perf_counter() - started
    completed_at = time.time()
    updates: dict[str, object] = {
        "status": "failed" if error_message else "completed",
        "duration_seconds": duration,
        "updated_at": completed_at,
        "result": json.dumps(result, separators=(",", ":")),
    }
    if error_message:
        updates["error"] = error_message

    async with redis.pipeline(transaction=True) as pipeline:
        pipeline.hset(job_key, mapping=updates)
        pipeline.hincrbyfloat(f"{WORKER_PREFIX}{worker_id}", "assigned_work", -request.work_units)
        await pipeline.execute()


async def run_worker(
    redis_url: str,
    worker_id: str,
    speed: float,
    capabilities: list[str],
    output_dir: Path,
    codec_path: str | None,
    timeout_seconds: float,
) -> None:
    if not math.isfinite(speed) or speed <= 0:
        raise ValueError("speed must be finite and positive")
    if not math.isfinite(timeout_seconds) or timeout_seconds <= 0:
        raise ValueError("timeout_seconds must be finite and positive")
    redis = Redis.from_url(redis_url, decode_responses=True)
    await redis.ping()
    heartbeat = asyncio.create_task(
        _heartbeat(redis, worker_id, speed, capabilities)
    )
    stream = f"{WORKER_QUEUE_PREFIX}{worker_id}"
    cursor = "0-0"
    try:
        while True:
            try:
                messages = await redis.xread({stream: cursor}, count=1, block=1000)
            except RedisError as error:
                logger.warning("Worker %s lost Redis connection while reading jobs: %s", worker_id, error)
                await asyncio.sleep(HEARTBEAT_SECONDS)
                continue
            if not messages:
                continue
            for _, entries in messages:
                for entry_id, fields in entries:
                    cursor = _decode_text(entry_id)
                    job_id = _decode_text(fields.get("job_id", ""))
                    if job_id:
                        try:
                            await _execute_job(
                                redis,
                                worker_id,
                                job_id,
                                speed,
                                output_dir,
                                codec_path,
                                timeout_seconds,
                            )
                        except RedisError as error:
                            logger.warning(
                                "Worker %s could not save result for job %s: %s",
                                worker_id,
                                job_id,
                                error,
                            )
    finally:
        heartbeat.cancel()
        try:
            await heartbeat
        except asyncio.CancelledError:
            pass
        try:
            await redis.srem("mycodec:workers", worker_id)
        except RedisError as error:
            logger.warning("Worker %s could not unregister during shutdown: %s", worker_id, error)
        await redis.aclose()


def main() -> None:
    parser = argparse.ArgumentParser(description="Run a mycodec Redis-stream worker.")
    parser.add_argument("--id", default=f"{socket.gethostname()}-{uuid.uuid4().hex[:8]}")
    parser.add_argument("--speed", type=float, default=1.0, help="calibrated work units per second")
    parser.add_argument(
        "--capabilities",
        default="simulation,intra,me,pframe",
        help=(
            "comma-separated capabilities: simulation,intra,me (CPU),pframe, "
            "me-omp,me-cuda"
        ),
    )
    parser.add_argument("--output-dir", type=Path, default=Path("worker-output"))
    parser.add_argument("--codec-path", default=os.getenv("MYCODEC_PATH"))
    parser.add_argument("--timeout", type=float, default=3600.0)
    args = parser.parse_args()
    capabilities = [value.strip() for value in args.capabilities.split(",") if value.strip()]
    asyncio.run(
        run_worker(
            redis_url=os.getenv("REDIS_URL", "redis://localhost:6379/0"),
            worker_id=args.id,
            speed=args.speed,
            capabilities=capabilities,
            output_dir=args.output_dir,
            codec_path=args.codec_path,
            timeout_seconds=args.timeout,
        )
    )


if __name__ == "__main__":
    main()
