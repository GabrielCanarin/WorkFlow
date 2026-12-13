import threading

from wf_create.runtime.jobs import Job


def test_job_reports_progress_and_finishes():
    job = Job()
    seen: list[tuple[float, str]] = []

    def work(report, cancelled) -> None:
        report(0.5, "halfway")
        seen.append((job.snapshot().progress, job.snapshot().message))

    started = job.start(work)
    job.join(5)

    state = job.snapshot()
    assert started
    assert seen == [(0.5, "halfway")]
    assert not state.running
    assert state.error is None


def test_job_records_the_error_of_failed_work():
    job = Job()

    def work(report, cancelled) -> None:
        raise RuntimeError("disk exploded")

    job.start(work)
    job.join(5)

    state = job.snapshot()
    assert not state.running
    assert state.error == "disk exploded"


def test_job_cancel_stops_the_work():
    job = Job()
    entered = threading.Event()
    observed: list[bool] = []

    def work(report, cancelled) -> None:
        entered.set()
        while not cancelled():
            threading.Event().wait(0.01)
        observed.append(True)

    job.start(work)
    entered.wait(5)
    job.cancel()
    job.join(5)

    assert observed == [True]
    assert not job.snapshot().running
    assert job.snapshot().error is None


def test_job_refuses_a_second_start_while_running():
    job = Job()
    release = threading.Event()
    job.start(lambda report, cancelled: release.wait(5))

    second = job.start(lambda report, cancelled: None)
    release.set()
    job.join(5)

    assert not second


def test_job_can_start_again_after_finishing():
    job = Job()
    job.start(lambda report, cancelled: None)
    job.join(5)

    assert job.start(lambda report, cancelled: None)
    job.join(5)
