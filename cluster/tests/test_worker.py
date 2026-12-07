import asyncio
import io
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Literal

import fakeredis.aioredis
import httpx
import pytest
from pydantic import ValidationError
from redis.exceptions import ConnectionError as RedisConnectionError

from mycodec_cluster.app import (
    JOB_PREFIX,
    PENDING_STREAM,
    WORKER_PREFIX,
    WORKERS_SET,
    JobRequest,
    _dispatch_loop,
    app,
    create_app,
)
from mycodec_cluster.profile_transfer import run_profile
from mycodec_cluster.worker import (
    _codec_args,
    _execute_job,
    _me_args,
    _pframe_args,
    _prepare_input,
)


def test_codec_job_requires_path_and_dimensions() -> None:
    with pytest.raises(ValidationError):
        JobRequest(kind="codec", work_units=10)


def test_codec_arguments_preserve_paths_with_spaces(tmp_path: Path) -> None:
    input_path = tmp_path / "input clip.y4m"
    input_path.write_bytes(b"")
    output_path = tmp_path / "output clip.mjpeg"
    timing_path = tmp_path / "timings.json"
    request = JobRequest(
        kind="codec",
        work_units=10,
        input_path=str(input_path),
        width=70,
        height=50,
        device="omp",
        threads=3,
        restart=2,
    )

    args = _codec_args(
        request,
        "mycodec.exe",
        input_path,
        output_path,
        timing_path,
    )

    assert args[-2:] == [str(input_path), str(output_path)]
    assert args[args.index("--threads") + 1] == "3"
    assert args[args.index("--restart") + 1] == "2"
    assert app.openapi()["paths"].keys() >= {
        "/health",
        "/jobs",
        "/jobs/{job_id}",
        "/workers",
    }


def test_me_job_validates_inputs_and_device_thread_options() -> None:
    with pytest.raises(ValidationError):
        JobRequest(kind="me", work_units=10, reference_path="ref.y4m")

    with pytest.raises(ValidationError):
        JobRequest(
            kind="me",
            work_units=10,
            reference_path="ref.y4m",
            current_path="curr.mp4",
        )

    for device in ("cpu", "cuda"):
        with pytest.raises(ValidationError):
            JobRequest(
                kind="me",
                work_units=10,
                reference_path="ref.y4m",
                current_path="curr.y4m",
                device=device,
                threads=2,
            )

    omp_request = JobRequest(
        kind="me",
        work_units=10,
        reference_path="ref.y4m",
        current_path="curr.y4m",
        device="omp",
        threads=2,
    )
    cuda_request = JobRequest(
        kind="me",
        work_units=10,
        reference_path="ref.y4m",
        current_path="curr.y4m",
        device="cuda",
    )
    assert omp_request.device == "omp"
    assert cuda_request.device == "cuda"


def test_pframe_job_requires_y4m_and_sequential_cpu() -> None:
    request = JobRequest(
        kind="pframe",
        work_units=10,
        input_path="https://example.test/clip.Y4M?token=local",
    )
    assert request.input_path.endswith(".Y4M?token=local")

    with pytest.raises(ValidationError):
        JobRequest(kind="pframe", work_units=10, input_path="clip.mp4")
    with pytest.raises(ValidationError):
        JobRequest(
            kind="pframe",
            work_units=10,
            input_path="clip.y4m",
            device="omp",
        )
    with pytest.raises(ValidationError):
        JobRequest(
            kind="pframe",
            work_units=10,
            input_path="clip.y4m",
            threads=2,
        )


@pytest.mark.parametrize(
    ("device", "threads"),
    [("cpu", None), ("omp", 3), ("cuda", None)],
)
def test_me_arguments_match_new_codec_cli(
    tmp_path: Path,
    device: Literal["cpu", "omp", "cuda"],
    threads: int | None,
) -> None:
    reference_path = tmp_path / "reference clip.y4m"
    current_path = tmp_path / "current clip.y4m"
    reference_path.write_bytes(b"")
    current_path.write_bytes(b"")
    output_path = tmp_path / "motion vectors.bin"
    timing_path = tmp_path / "timings.json"
    request = JobRequest(
        kind="me",
        work_units=10,
        reference_path=str(reference_path),
        current_path=str(current_path),
        radius=24,
        device=device,
        threads=threads,
    )

    args = _me_args(
        request,
        "mycodec.exe",
        reference_path,
        current_path,
        output_path,
        timing_path,
    )

    assert args[:2] == ["mycodec.exe", "me"]
    assert args[args.index("--radius") + 1] == "24"
    assert args[args.index("--device") + 1] == device
    if threads is not None:
        assert args[args.index("--threads") + 1] == str(threads)
    else:
        assert "--threads" not in args
    assert args[-3:] == [str(reference_path), str(current_path), str(output_path)]


def test_pframe_arguments_run_one_sequential_gop(tmp_path: Path) -> None:
    input_path = tmp_path / "input clip.y4m"
    input_path.write_bytes(b"")
    output_dir = tmp_path / "gop output"
    request = JobRequest(
        kind="pframe",
        work_units=10,
        input_path=str(input_path),
        quality=82,
        radius=12,
    )

    args = _pframe_args(request, "mycodec.exe", input_path, output_dir)

    assert args[:2] == ["mycodec.exe", "pframe"]
    assert args[args.index("--quality") + 1] == "82"
    assert args[args.index("--radius") + 1] == "12"
    assert args[-2:] == [str(input_path), str(output_dir)]


def test_http_y4m_keeps_extension_for_video_reader(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        "mycodec_cluster.worker.urlopen",
        lambda uri, timeout: io.BytesIO(b"YUV4MPEG2"),
    )

    local_path, transfer_seconds = asyncio.run(
        _prepare_input("https://example.test/clip.y4m?token=local", tmp_path)
    )

    assert local_path.suffix == ".y4m"
    assert local_path.read_bytes() == b"YUV4MPEG2"
    assert transfer_seconds is not None


def test_parallel_y4m_inputs_download_to_distinct_paths(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        "mycodec_cluster.worker.urlopen",
        lambda uri, timeout: io.BytesIO(uri.encode()),
    )

    async def scenario() -> tuple[Path, Path]:
        reference, _ = await _prepare_input(
            "https://example.test/clip.y4m?version=ref",
            tmp_path,
            "reference",
        )
        current, _ = await _prepare_input(
            "https://example.test/clip.y4m?version=current",
            tmp_path,
            "current",
        )
        return reference, current

    reference, current = asyncio.run(scenario())

    assert reference != current
    assert reference.name == "reference.y4m"
    assert current.name == "current.y4m"
    assert reference.read_bytes() != current.read_bytes()


def test_transfer_profile_checks_shared_and_http_contents(tmp_path: Path) -> None:
    payload = b"same input over both paths" * 100
    shared_path = tmp_path / "input.bin"
    shared_path.write_bytes(payload)

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            self.send_response(200)
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def log_message(self, format: str, *args: object) -> None:
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        url = f"http://127.0.0.1:{server.server_port}/input.bin"
        rows = run_profile(shared_path, url, 1, tmp_path / "transfer.csv")
    finally:
        server.shutdown()
        thread.join()
        server.server_close()

    assert [row["source_type"] for row in rows] == ["shared_fs", "http"]
    assert all(row["bytes"] == len(payload) for row in rows)


def test_me_job_executes_cli_and_persists_motion_vector_output(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def scenario() -> None:
        redis = fakeredis.aioredis.FakeRedis(decode_responses=True)
        reference_path = tmp_path / "reference.y4m"
        current_path = tmp_path / "current.y4m"
        reference_path.write_bytes(b"reference")
        current_path.write_bytes(b"current")
        request = JobRequest(
            kind="me",
            work_units=1,
            reference_path=str(reference_path),
            current_path=str(current_path),
        )
        await redis.hset(
            f"{JOB_PREFIX}me-job",
            mapping={
                "request": request.model_dump_json(),
                "status": "assigned",
                "worker_id": "worker-me",
            },
        )
        captured_args: list[str] = []

        async def fake_run_codec(
            args: list[str],
            timeout_seconds: float,
        ) -> tuple[int, str, str]:
            captured_args.extend(args)
            Path(args[-1]).write_bytes(b"motion-vector-output")
            timing_path = Path(args[args.index("--json") + 1])
            timing_path.write_text("[]", encoding="utf-8")
            return 0, "", ""

        monkeypatch.setattr("mycodec_cluster.worker._run_codec", fake_run_codec)
        await _execute_job(
            redis=redis,
            worker_id="worker-me",
            job_id="me-job",
            speed=1,
            output_dir=tmp_path / "worker-output",
            codec_path="mycodec.exe",
            timeout_seconds=1,
        )

        record = await redis.hgetall(f"{JOB_PREFIX}me-job")
        result = json.loads(record["result"])
        assert record["status"] == "completed"
        assert result["execution"] == "motion_estimation"
        assert Path(result["output_path"]).suffix == ".bin"
        assert result["output_bytes"] == len(b"motion-vector-output")
        assert result["stage_timings"] == []
        assert captured_args[1] == "me"
        assert captured_args[-3:-1] == [str(reference_path), str(current_path)]
        await redis.aclose()

    asyncio.run(scenario())


def test_pframe_job_executes_cli_and_persists_gop_package(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def scenario() -> None:
        redis = fakeredis.aioredis.FakeRedis(decode_responses=True)
        input_path = tmp_path / "input.y4m"
        input_path.write_bytes(b"YUV4MPEG2")
        request = JobRequest(
            kind="pframe",
            work_units=1,
            input_path=str(input_path),
            quality=80,
            radius=8,
        )
        await redis.hset(
            f"{JOB_PREFIX}pframe-job",
            mapping={
                "request": request.model_dump_json(),
                "status": "assigned",
                "worker_id": "worker-pframe",
            },
        )
        captured_args: list[str] = []
        expected_bytes = 0

        async def fake_run_codec(
            args: list[str],
            timeout_seconds: float,
        ) -> tuple[int, str, str]:
            nonlocal expected_bytes
            captured_args.extend(args)
            package_dir = Path(args[-1])
            package_dir.mkdir()
            files = {
                "reconstruction.y4m": b"YUV4MPEG2",
                "quality.csv": b"frame,type,prediction_psnr_y,reconstructed_psnr_y\n0,I,,48.0\n",
                "motion_vectors.mv.bin": b"mv",
            }
            for name, payload in files.items():
                (package_dir / name).write_bytes(payload)
                expected_bytes += len(payload)
            return 0, "", ""

        monkeypatch.setattr("mycodec_cluster.worker._run_codec", fake_run_codec)
        await _execute_job(
            redis=redis,
            worker_id="worker-pframe",
            job_id="pframe-job",
            speed=1,
            output_dir=tmp_path / "worker-output",
            codec_path="mycodec.exe",
            timeout_seconds=1,
        )

        record = await redis.hgetall(f"{JOB_PREFIX}pframe-job")
        result = json.loads(record["result"])
        package_dir = Path(result["output_path"]).parent
        assert record["status"] == "completed"
        assert result["execution"] == "pframe"
        assert Path(result["output_path"]) == package_dir / "reconstruction.y4m"
        assert Path(result["quality_path"]) == package_dir / "quality.csv"
        assert result["output_bytes"] == expected_bytes
        assert "stage_timings" not in result
        assert captured_args[1] == "pframe"
        assert captured_args[-2] == str(input_path)
        await redis.aclose()

    asyncio.run(scenario())


def test_dispatcher_retries_after_transient_redis_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def scenario() -> None:
        redis = fakeredis.aioredis.FakeRedis(decode_responses=True)
        original_xread = redis.xread
        xread_failures = 0
        retry_observed = asyncio.Event()

        async def fail_first_xread(*args: object, **kwargs: object) -> object:
            nonlocal xread_failures
            if xread_failures == 0:
                xread_failures += 1
                raise RedisConnectionError("simulated transient disconnect")
            retry_observed.set()
            return await original_xread(*args, **kwargs)

        monkeypatch.setattr(redis, "xread", fail_first_xread)
        await redis.sadd(WORKERS_SET, "worker-test")
        await redis.hset(
            f"{WORKER_PREFIX}worker-test",
            mapping={
                "last_seen": time.time(),
                "speed": 1000,
                "assigned_work": 0,
                "capabilities": json.dumps(["simulation"]),
            },
        )
        await redis.hset(
            f"{JOB_PREFIX}job-retry",
            mapping={
                "request": JobRequest(kind="simulation", work_units=0.01).model_dump_json(),
                "status": "queued",
                "work_units": 0.01,
            },
        )
        await redis.xadd(PENDING_STREAM, {"job_id": "job-retry"})
        dispatcher = asyncio.create_task(_dispatch_loop(redis, "mct"))
        try:
            await asyncio.wait_for(retry_observed.wait(), timeout=3)
            for _ in range(100):
                job = await redis.hgetall(f"{JOB_PREFIX}job-retry")
                if job.get("status") == "assigned":
                    break
                await asyncio.sleep(0.01)
            assert job["status"] == "assigned"
            assert job["worker_id"] == "worker-test"
            assert xread_failures == 1
        finally:
            dispatcher.cancel()
            with pytest.raises(asyncio.CancelledError):
                await dispatcher
            await redis.aclose()

    asyncio.run(scenario())


def test_dispatcher_routes_me_jobs_to_workers_with_matching_devices() -> None:
    async def scenario() -> None:
        redis = fakeredis.aioredis.FakeRedis(decode_responses=True)
        for worker_id, capabilities in (
            ("worker-intra", ["intra"]),
            ("worker-cpu", ["me"]),
            ("worker-omp", ["me-omp"]),
            ("worker-cuda", ["me-cuda"]),
            ("worker-pframe", ["pframe"]),
        ):
            await redis.sadd(WORKERS_SET, worker_id)
            await redis.hset(
                f"{WORKER_PREFIX}{worker_id}",
                mapping={
                    "last_seen": time.time(),
                    "speed": 1000,
                    "assigned_work": 0,
                    "capabilities": json.dumps(capabilities),
                },
            )
        expected_workers: dict[Literal["cpu", "omp", "cuda"], str] = {
            "cpu": "worker-cpu",
            "omp": "worker-omp",
            "cuda": "worker-cuda",
        }
        for device, worker_id in expected_workers.items():
            request = JobRequest(
                kind="me",
                work_units=1,
                reference_path="reference.y4m",
                current_path="current.y4m",
                device=device,
            )
            job_id = f"me-dispatch-{device}"
            await redis.hset(
                f"{JOB_PREFIX}{job_id}",
                mapping={
                    "request": request.model_dump_json(),
                    "status": "queued",
                    "work_units": 1,
                },
            )
            await redis.xadd(PENDING_STREAM, {"job_id": job_id})
        dispatcher = asyncio.create_task(_dispatch_loop(redis, "mct"))
        try:
            for device, worker_id in expected_workers.items():
                job_id = f"me-dispatch-{device}"
                for _ in range(100):
                    job = await redis.hgetall(f"{JOB_PREFIX}{job_id}")
                    if job.get("status") == "assigned":
                        break
                    await asyncio.sleep(0.01)
                assert job["status"] == "assigned"
                assert job["worker_id"] == worker_id

            pframe_request = JobRequest(
                kind="pframe",
                work_units=1,
                input_path="clip.y4m",
            )
            await redis.hset(
                f"{JOB_PREFIX}pframe-dispatch",
                mapping={
                    "request": pframe_request.model_dump_json(),
                    "status": "queued",
                    "work_units": 1,
                },
            )
            await redis.xadd(PENDING_STREAM, {"job_id": "pframe-dispatch"})
            for _ in range(100):
                pframe_job = await redis.hgetall(f"{JOB_PREFIX}pframe-dispatch")
                if pframe_job.get("status") == "assigned":
                    break
                await asyncio.sleep(0.01)
            assert pframe_job["status"] == "assigned"
            assert pframe_job["worker_id"] == "worker-pframe"
        finally:
            dispatcher.cancel()
            with pytest.raises(asyncio.CancelledError):
                await dispatcher
            await redis.aclose()

    asyncio.run(scenario())


def test_job_flows_from_api_through_scheduler_to_worker() -> None:
    async def scenario() -> None:
        redis = fakeredis.aioredis.FakeRedis(decode_responses=True)
        test_app = create_app(redis)
        async with test_app.router.lifespan_context(test_app):
            await redis.sadd(WORKERS_SET, "worker-test")
            await redis.hset(
                f"{WORKER_PREFIX}worker-test",
                mapping={
                    "last_seen": time.time(),
                    "speed": 1000,
                    "assigned_work": 0,
                    "capabilities": json.dumps(["simulation"]),
                },
            )
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=test_app),
                base_url="http://test",
            ) as client:
                response = await client.post(
                    "/jobs",
                    json={"kind": "simulation", "work_units": 0.01},
                )
                assert response.status_code == 202
                job_id = response.json()["job_id"]

                for _ in range(100):
                    job = await redis.hgetall(f"{JOB_PREFIX}{job_id}")
                    if job.get("status") == "assigned":
                        break
                    await asyncio.sleep(0.01)
                assert job["status"] == "assigned"
                assert job["worker_id"] == "worker-test"

                await _execute_job(
                    redis=redis,
                    worker_id="worker-test",
                    job_id=job_id,
                    speed=1000,
                    output_dir=Path("worker-output"),
                    codec_path=None,
                    timeout_seconds=1,
                )
                result = await client.get(f"/jobs/{job_id}")

        assert result.status_code == 200
        assert result.json()["status"] == "completed"
        assert json.loads(result.json()["result"])["execution"] == "simulated"

    asyncio.run(scenario())
