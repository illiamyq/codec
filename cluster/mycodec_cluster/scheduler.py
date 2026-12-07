from __future__ import annotations

from dataclasses import dataclass
from math import isfinite
from typing import Literal

Strategy = Literal["lpt", "mct"]


@dataclass(frozen=True)
class WorkItem:
    job_id: str
    work_units: float
    capability: str = "simulation"

    def __post_init__(self) -> None:
        if not self.job_id:
            raise ValueError("job_id must not be empty")
        if not isfinite(self.work_units) or self.work_units <= 0:
            raise ValueError("work_units must be a finite positive number")


@dataclass(frozen=True)
class Worker:
    worker_id: str
    speed: float
    assigned_work: float = 0.0
    capabilities: frozenset[str] = frozenset({"simulation"})

    def __post_init__(self) -> None:
        if not self.worker_id:
            raise ValueError("worker_id must not be empty")
        if not isfinite(self.speed) or self.speed <= 0:
            raise ValueError("speed must be a finite positive number")
        if not isfinite(self.assigned_work) or self.assigned_work < 0:
            raise ValueError("assigned_work must be a finite non-negative number")


@dataclass(frozen=True)
class Assignment:
    job_id: str
    worker_id: str
    predicted_start_seconds: float
    predicted_finish_seconds: float


def schedule(
    jobs: list[WorkItem],
    workers: list[Worker],
    strategy: Strategy,
) -> list[Assignment]:
    """Assign a batch of jobs using relative work units and worker throughput."""
    if strategy not in ("lpt", "mct"):
        raise ValueError(f"unsupported scheduling strategy: {strategy}")
    if not workers:
        raise ValueError("at least one worker is required")
    if len({job.job_id for job in jobs}) != len(jobs):
        raise ValueError("job IDs in a batch must be unique")
    if len({worker.worker_id for worker in workers}) != len(workers):
        raise ValueError("worker IDs must be unique")

    loads = {worker.worker_id: worker.assigned_work for worker in workers}
    assignments: list[Assignment] = []
    ordered_jobs = (
        sorted(jobs, key=lambda job: (-job.work_units, job.job_id))
        if strategy == "lpt"
        else jobs
    )

    for job in ordered_jobs:
        eligible = [worker for worker in workers if job.capability in worker.capabilities]
        if not eligible:
            raise ValueError(f"no worker supports capability {job.capability!r}")

        worker = min(
            eligible,
            key=lambda candidate: (
                (loads[candidate.worker_id] + job.work_units) / candidate.speed,
                candidate.worker_id,
            ),
        )
        start = loads[worker.worker_id] / worker.speed
        finish = (loads[worker.worker_id] + job.work_units) / worker.speed
        assignments.append(
            Assignment(
                job_id=job.job_id,
                worker_id=worker.worker_id,
                predicted_start_seconds=start,
                predicted_finish_seconds=finish,
            )
        )
        loads[worker.worker_id] += job.work_units

    return assignments
