from __future__ import annotations

import argparse
import asyncio
import json
import math
import time
from pathlib import Path

import httpx

from mycodec_cluster.gop_jobs import (
    SequenceGop,
    _read_y4m_info,
    estimate_pframe_work_units,
    split_y4m_sequence,
)


async def _submit_and_wait(
    api_url: str,
    gops: list[SequenceGop],
    width: int,
    height: int,
    quality: int,
    radius: int,
    timeout_seconds: float,
    poll_interval: float,
) -> list[dict[str, object]]:
    base_url = api_url.rstrip("/")
    async with httpx.AsyncClient(timeout=30.0) as client:
        submitted: list[tuple[SequenceGop, str, float]] = []
        for gop in gops:
            work_units = estimate_pframe_work_units(
                width,
                height,
                gop.frame_count,
                radius,
            )
            response = await client.post(
                f"{base_url}/jobs",
                json={
                    "kind": "pframe",
                    "work_units": work_units,
                    "input_path": str(gop.input_path),
                    "quality": quality,
                    "radius": radius,
                },
            )
            response.raise_for_status()
            submitted.append((gop, response.json()["job_id"], work_units))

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
                        f"P-frame job {job_id} failed: {record.get('error', 'unknown error')}"
                    )
                if record["status"] == "completed":
                    completed[job_id] = record
                    pending.discard(job_id)
            if not pending:
                break
            if time.monotonic() >= deadline:
                raise TimeoutError(
                    f"timed out waiting for P-frame jobs: {', '.join(sorted(pending))}"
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
                "reconstruction_path": result["output_path"],
                "quality_path": result["quality_path"],
                "output_bytes": result["output_bytes"],
                "duration_seconds": float(record["duration_seconds"]),
            }
        )
    return results


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Split a Y4M sequence into GOPs and submit sequential P-frame jobs."
    )
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--gop-frames", type=int, required=True)
    parser.add_argument(
        "--shared-dir",
        type=Path,
        required=True,
        help="directory visible at the same path to the submitter and every worker",
    )
    parser.add_argument("--api-url", default="http://127.0.0.1:8000")
    parser.add_argument("--quality", type=int, default=90)
    parser.add_argument("--radius", type=int, default=16)
    parser.add_argument("--timeout", type=float, default=3600.0)
    parser.add_argument("--poll-interval", type=float, default=1.0)
    args = parser.parse_args()

    if args.gop_frames < 1:
        parser.error("--gop-frames must be at least 1")
    if not 1 <= args.quality <= 100:
        parser.error("--quality must be in the range 1..100")
    if not 1 <= args.radius <= 128:
        parser.error("--radius must be in the range 1..128")
    if not math.isfinite(args.timeout) or args.timeout <= 0:
        parser.error("--timeout must be positive")
    if not math.isfinite(args.poll_interval) or args.poll_interval <= 0:
        parser.error("--poll-interval must be positive")

    run_dir, gops = split_y4m_sequence(
        args.input,
        args.shared_dir,
        args.gop_frames,
    )
    info = _read_y4m_info(gops[0].input_path)
    results = asyncio.run(
        _submit_and_wait(
            args.api_url,
            gops,
            info.width,
            info.height,
            args.quality,
            args.radius,
            args.timeout,
            args.poll_interval,
        )
    )
    manifest_path = run_dir / "batch_manifest.json"
    manifest_path.write_text(
        json.dumps(
            {
                "input": str(args.input.resolve()),
                "width": info.width,
                "height": info.height,
                "quality": args.quality,
                "radius": args.radius,
                "gop_frames": args.gop_frames,
                "total_frames": sum(int(result["frame_count"]) for result in results),
                "jobs": results,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"Completed {len(gops)} sequential P-frame GOP jobs.")
    print(f"GOP batch manifest: {manifest_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
