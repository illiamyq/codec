from __future__ import annotations

import asyncio
import json
import logging
import os
import time
import uuid
from contextlib import asynccontextmanager, suppress
from pathlib import Path
from typing import Annotated, Literal
from urllib.parse import urlsplit

from fastapi import FastAPI, HTTPException, status
from pydantic import BaseModel, ConfigDict, Field, model_validator
from redis.asyncio import Redis
from redis.exceptions import RedisError

from mycodec_cluster.scheduler import WorkItem, Worker, schedule

PENDING_STREAM = "mycodec:jobs:pending"
WORKERS_SET = "mycodec:workers"
JOB_PREFIX = "mycodec:job:"
WORKER_PREFIX = "mycodec:worker:"
WORKER_QUEUE_PREFIX = "mycodec:worker-queue:"
HEARTBEAT_TTL_SECONDS = 15.0
logger = logging.getLogger(__name__)


class JobRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    kind: Literal["simulation", "codec", "me", "pframe"]
    work_units: float = Field(gt=0, allow_inf_nan=False)
    input_path: str | None = None
    reference_path: str | None = None
    current_path: str | None = None
    width: int | None = Field(default=None, gt=0)
    height: int | None = Field(default=None, gt=0)
    fps: int = Field(default=30, gt=0)
    quality: int = Field(default=90, ge=1, le=100)
    restart: int = Field(default=-1, ge=-1, le=65535)
    radius: int = Field(default=16, ge=1, le=128)
    device: Literal["cpu", "omp", "cuda"] = "cpu"
    threads: int | None = Field(default=None, ge=1)

    @model_validator(mode="after")
    def require_job_inputs(self) -> JobRequest:
        if self.kind == "codec":
            if not self.input_path:
                raise ValueError("codec jobs require input_path")
            if self.width is None or self.height is None:
                raise ValueError("codec jobs require width and height")
            if self.device == "cpu" and self.threads is not None:
                raise ValueError("threads can only be set for omp or cuda")
        elif self.kind == "me":
            if not self.reference_path or not self.current_path:
                raise ValueError("me jobs require reference_path and current_path")
            if not all(_is_y4m_input(path) for path in (self.reference_path, self.current_path)):
                raise ValueError("me jobs require Y4M inputs")
            if self.device != "omp" and self.threads is not None:
                raise ValueError("threads can only be set for omp motion-estimation jobs")
        elif self.kind == "pframe":
            if not self.input_path:
                raise ValueError("pframe jobs require input_path")
            if not _is_y4m_input(self.input_path):
                raise ValueError("pframe jobs require a Y4M input")
            if self.device != "cpu" or self.threads is not None:
                raise ValueError("pframe jobs currently support sequential CPU execution only")
        return self


class JobAccepted(BaseModel):
    job_id: str
    status: Literal["queued"]


def _is_y4m_input(path: str) -> bool:
    source_path = urlsplit(path).path if path.startswith(("http://", "https://")) else path
    return Path(source_path).suffix.lower() == ".y4m"


def _decode_hash(values: dict[object, object]) -> dict[str, str]:
    return {
        key.decode() if isinstance(key, bytes) else str(key):
        value.decode() if isinstance(value, bytes) else str(value)
        for key, value in values.items()
    }


def _decode_text(value: object) -> str:
    return value.decode() if isinstance(value, bytes) else str(value)


def _job_capability(request: JobRequest) -> str:
    if request.kind == "me":
        return f"me-{request.device}"
    return {
        "simulation": "simulation",
        "codec": "intra",
        "pframe": "pframe",
    }[request.kind]


async def _active_workers(redis: Redis) -> list[Worker]:
    now = time.time()
    workers: list[Worker] = []
    worker_ids = await redis.smembers(WORKERS_SET)
    for raw_id in worker_ids:
        worker_id = _decode_text(raw_id)
        metadata = _decode_hash(await redis.hgetall(f"{WORKER_PREFIX}{worker_id}"))
        try:
            if now - float(metadata["last_seen"]) > HEARTBEAT_TTL_SECONDS:
                continue
            capabilities = set(json.loads(metadata["capabilities"]))
            if "me" in capabilities:
                capabilities.add("me-cpu")
            workers.append(
                Worker(
                    worker_id=worker_id,
                    speed=float(metadata["speed"]),
                    assigned_work=float(metadata.get("assigned_work", "0")),
                    capabilities=frozenset(capabilities),
                )
            )
        except (KeyError, TypeError, ValueError, json.JSONDecodeError):
            continue
    return workers


async def _dispatch_loop(redis: Redis, strategy: Literal["lpt", "mct"]) -> None:
    batch_size = int(os.getenv("MYCODEC_DISPATCH_BATCH_SIZE", "16"))
    cursor = "0-0"
    pending: list[tuple[str, str]] = []

    while True:
        try:
            if len(pending) < batch_size:
                response = await redis.xread(
                    {PENDING_STREAM: cursor},
                    count=batch_size - len(pending),
                    block=500,
                )
                if response:
                    entries = response[0][1]
                    for entry_id, fields in entries:
                        cursor = _decode_text(entry_id)
                        job_id = _decode_text(fields.get("job_id", ""))
                        if job_id:
                            pending.append((cursor, job_id))

            if not pending:
                continue

            workers = await _active_workers(redis)
            if not workers:
                await asyncio.sleep(0.5)
                continue

            runnable: list[tuple[str, str, WorkItem]] = []
            remaining: list[tuple[str, str]] = []
            for stream_id, job_id in pending:
                record = _decode_hash(await redis.hgetall(f"{JOB_PREFIX}{job_id}"))
                if record.get("status") != "queued":
                    continue
                try:
                    request = JobRequest.model_validate_json(record["request"])
                    capability = _job_capability(request)
                    item = WorkItem(job_id, request.work_units, capability)
                    if any(capability in worker.capabilities for worker in workers):
                        runnable.append((stream_id, job_id, item))
                    else:
                        remaining.append((stream_id, job_id))
                except (KeyError, ValueError):
                    await redis.hset(
                        f"{JOB_PREFIX}{job_id}",
                        mapping={"status": "failed", "error": "invalid stored job request"},
                    )

            if not runnable:
                pending = remaining
                await asyncio.sleep(0.5)
                continue

            try:
                assignments = schedule(
                    [item for _, _, item in runnable],
                    workers,
                    strategy,
                )
            except ValueError:
                pending = remaining + [
                    (stream_id, job_id) for stream_id, job_id, _ in runnable
                ]
                await asyncio.sleep(0.5)
                continue

            item_by_id = {item.job_id: (stream_id, item) for stream_id, _, item in runnable}
            assigned_ids: set[str] = set()
            for assignment in assignments:
                stream_id, item = item_by_id[assignment.job_id]
                job_id = assignment.job_id
                worker_id = assignment.worker_id
                now = time.time()
                async with redis.pipeline(transaction=True) as pipeline:
                    pipeline.hset(
                        f"{JOB_PREFIX}{job_id}",
                        mapping={
                            "status": "assigned",
                            "worker_id": worker_id,
                            "stream_id": stream_id,
                            "updated_at": now,
                        },
                    )
                    pipeline.xadd(
                        f"{WORKER_QUEUE_PREFIX}{worker_id}",
                        {"job_id": job_id},
                    )
                    pipeline.hincrbyfloat(
                        f"{WORKER_PREFIX}{worker_id}",
                        "assigned_work",
                        item.work_units,
                    )
                    await pipeline.execute()
                assigned_ids.add(job_id)

            pending = remaining + [
                (stream_id, job_id)
                for stream_id, job_id, _ in runnable
                if job_id not in assigned_ids
            ]
        except RedisError as error:
            logger.warning("Coordinator dispatcher lost Redis connection: %s", error)
            await asyncio.sleep(0.5)


def create_app(redis_client: Redis | None = None) -> FastAPI:
    strategy = os.getenv("MYCODEC_SCHEDULER", "mct").lower()
    if strategy not in ("lpt", "mct"):
        raise ValueError("MYCODEC_SCHEDULER must be 'lpt' or 'mct'")

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        client = redis_client or Redis.from_url(
            os.getenv("REDIS_URL", "redis://localhost:6379/0"),
            decode_responses=True,
        )
        await client.ping()
        app.state.redis = client
        dispatcher = asyncio.create_task(_dispatch_loop(client, strategy))
        try:
            yield
        finally:
            dispatcher.cancel()
            with suppress(asyncio.CancelledError):
                await dispatcher
            if redis_client is None:
                await client.aclose()

    app = FastAPI(title="mycodec cluster coordinator", lifespan=lifespan)

    @app.get("/health")
    async def health() -> dict[str, str]:
        try:
            await app.state.redis.ping()
        except Exception as error:
            raise HTTPException(status_code=503, detail="Redis unavailable") from error
        return {"status": "ok"}

    @app.post(
        "/jobs",
        response_model=JobAccepted,
        status_code=status.HTTP_202_ACCEPTED,
    )
    async def submit_job(request: JobRequest) -> JobAccepted:
        job_id = str(uuid.uuid4())
        now = time.time()
        try:
            async with app.state.redis.pipeline(transaction=True) as pipeline:
                pipeline.hset(
                    f"{JOB_PREFIX}{job_id}",
                    mapping={
                        "request": request.model_dump_json(),
                        "status": "queued",
                        "created_at": now,
                        "updated_at": now,
                        "work_units": request.work_units,
                    },
                )
                pipeline.xadd(PENDING_STREAM, {"job_id": job_id})
                await pipeline.execute()
        except Exception as error:
            raise HTTPException(status_code=503, detail="could not enqueue job") from error
        return JobAccepted(job_id=job_id, status="queued")

    @app.get("/jobs/{job_id}")
    async def get_job(job_id: Annotated[str, Field(min_length=1)]) -> dict[str, str]:
        record = _decode_hash(await app.state.redis.hgetall(f"{JOB_PREFIX}{job_id}"))
        if not record:
            raise HTTPException(status_code=404, detail="job not found")
        if "request" in record:
            record["request"] = json.dumps(
                json.loads(record["request"]),
                separators=(",", ":"),
            )
        return record

    @app.get("/workers")
    async def get_workers() -> list[dict[str, object]]:
        return [
            {
                "worker_id": worker.worker_id,
                "speed": worker.speed,
                "assigned_work": worker.assigned_work,
                "capabilities": sorted(worker.capabilities),
            }
            for worker in await _active_workers(app.state.redis)
        ]

    return app


app = create_app()
