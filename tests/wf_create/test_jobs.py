import threading

from wf_create.runtime.jobs import Job, Outcome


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


def test_job_cancel_after_the_work_finished_does_not_mask_success():
    job = Job()

    def work(report, cancelled) -> None:
        job.cancel()

    job.start(work)
    job.join(5)

    state = job.snapshot()
    assert state.message == "Done"
    assert state.outcome is Outcome.DONE
    assert state.error is None


def test_job_cancel_with_a_raised_error_reports_cancelled():
    job = Job()

    def work(report, cancelled) -> None:
        job.cancel()
        raise RuntimeError("stopped")

    job.start(work)
    job.join(5)

    assert job.snapshot().message == "Cancelled"
    assert job.snapshot().outcome is Outcome.CANCELLED


def test_job_abort_cancels_and_runs_the_abort_hook():
    job = Job()
    entered = threading.Event()
    aborted: list[bool] = []

    def work(report, cancelled) -> None:
        entered.set()
        while not cancelled():
            threading.Event().wait(0.01)

    job.start(work, abort=lambda: aborted.append(True))
    entered.wait(5)
    job.abort()
    job.join(5)

    assert aborted == [True]
    assert not job.snapshot().running


def test_job_outcome_is_pending_while_running_and_failed_after_an_error():
    job = Job()
    release = threading.Event()
    job.start(lambda report, cancelled: release.wait(5))

    running = job.snapshot().outcome
    release.set()
    job.join(5)
    assert running is Outcome.PENDING
    assert job.snapshot().outcome is Outcome.DONE

    def broken(report, cancelled) -> None:
        raise RuntimeError("boom")

    job.start(broken)
    job.join(5)

    assert job.snapshot().outcome is Outcome.FAILED
    assert job.snapshot().error == "boom"


def test_job_snapshots_carry_the_tag_of_the_running_work():
    job = Job()
    release = threading.Event()

    def work(report, cancelled) -> None:
        report(0.5, "halfway")
        release.wait(5)

    job.start(work, tag="generation-1")
    running = job.snapshot()
    release.set()
    job.join(5)
    job.start(lambda report, cancelled: None)
    untagged = job.snapshot()
    job.join(5)

    assert running.tag == "generation-1"
    assert untagged.tag is None
