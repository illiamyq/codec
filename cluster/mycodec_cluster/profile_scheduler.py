from __future__ import annotations

import argparse
import csv
import statistics
import time
from pathlib import Path

from mycodec_cluster.scheduler import WorkItem, Worker, schedule

SYNTHETIC_WORKLOAD = (8.0, 1.0, 7.0, 2.0, 6.0, 3.0, 5.0, 4.0, 9.0, 1.5, 6.5, 2.5)
WORKERS = (
    Worker("node-a", speed=1.0),
    Worker("node-b", speed=0.8),
    Worker("node-c", speed=1.4),
)


def run_profile(repeats: int, output: Path) -> list[dict[str, float | int | str]]:
    if repeats < 1:
        raise ValueError("repeats must be at least 1")

    jobs = [
        WorkItem(f"job-{index:02d}", work, capability="simulation")
        for index, work in enumerate(SYNTHETIC_WORKLOAD)
    ]
    rows: list[dict[str, float | int | str]] = []

    for strategy in ("mct", "lpt"):
        elapsed_ms: list[float] = []
        makespan_seconds = 0.0
        for _ in range(repeats):
            started = time.perf_counter()
            assignments = schedule(jobs, list(WORKERS), strategy)
            elapsed_ms.append((time.perf_counter() - started) * 1000)
            makespan_seconds = max(
                assignment.predicted_finish_seconds for assignment in assignments
            )

        ordered = sorted(elapsed_ms)
        q1 = statistics.quantiles(ordered, n=4, method="inclusive")[0] if repeats > 1 else ordered[0]
        q3 = statistics.quantiles(ordered, n=4, method="inclusive")[2] if repeats > 1 else ordered[0]
        rows.append(
            {
                "strategy": strategy,
                "repeats": repeats,
                "jobs": len(jobs),
                "workers": len(WORKERS),
                "scheduler_median_ms": statistics.median(elapsed_ms),
                "scheduler_iqr_ms": q3 - q1,
                "simulated_makespan_seconds": makespan_seconds,
                "workload": "synthetic",
            }
        )

    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Profile LPT and MCT scheduling.")
    parser.add_argument("--repeats", type=int, default=101)
    parser.add_argument("--output", type=Path, default=Path("results/scheduler_profile.csv"))
    args = parser.parse_args()

    for row in run_profile(args.repeats, args.output):
        print(
            f"{row['strategy']}: scheduler median "
            f"{row['scheduler_median_ms']:.6f} ms, "
            f"IQR {row['scheduler_iqr_ms']:.6f} ms, "
            f"simulated makespan {row['simulated_makespan_seconds']:.3f} s"
        )
    print(f"CSV: {args.output}")
    print("Makespan is a deterministic simulation, not measured cluster execution.")


if __name__ == "__main__":
    main()
