import pytest

from mycodec_cluster.scheduler import WorkItem, Worker, schedule


def test_lpt_schedules_largest_job_first() -> None:
    jobs = [
        WorkItem("small", 1),
        WorkItem("large", 9),
        WorkItem("medium", 5),
    ]
    workers = [Worker("a", 1), Worker("b", 1)]

    assignments = schedule(jobs, workers, "lpt")

    assert [item.job_id for item in assignments] == ["large", "medium", "small"]
    assert assignments[0].worker_id == "a"
    assert assignments[1].worker_id == "b"


def test_mct_accounts_for_worker_throughput() -> None:
    jobs = [WorkItem("job", 10)]
    workers = [Worker("slow", 1), Worker("fast", 2)]

    assignment = schedule(jobs, workers, "mct")[0]

    assert assignment.worker_id == "fast"
    assert assignment.predicted_finish_seconds == 5


def test_scheduler_respects_capabilities() -> None:
    jobs = [WorkItem("codec", 3, capability="intra")]
    workers = [
        Worker("sim-only", 100, capabilities=frozenset({"simulation"})),
        Worker("codec", 1, capabilities=frozenset({"intra"})),
    ]

    assignment = schedule(jobs, workers, "mct")[0]

    assert assignment.worker_id == "codec"


def test_scheduler_rejects_jobs_without_a_compatible_worker() -> None:
    with pytest.raises(ValueError, match="no worker supports"):
        schedule(
            [WorkItem("codec", 3, capability="intra")],
            [Worker("sim-only", 1)],
            "mct",
        )


@pytest.mark.parametrize("work_units", [0, -1, float("inf"), float("nan")])
def test_work_units_must_be_finite_and_positive(work_units: float) -> None:
    with pytest.raises(ValueError, match="work_units"):
        WorkItem("invalid", work_units)


def test_mct_preserves_arrival_order() -> None:
    jobs = [WorkItem("first", 1), WorkItem("second", 9)]
    workers = [Worker("a", 1), Worker("b", 1)]

    assignments = schedule(jobs, workers, "mct")

    assert [item.job_id for item in assignments] == ["first", "second"]
