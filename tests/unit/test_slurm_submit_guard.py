"""Unit tests for the one-shot Slurm submit adapter."""

from __future__ import annotations

import json
from io import BytesIO
from types import SimpleNamespace

import pytest
from dpdispatcher.submission import Job as DispatcherJob
from dpdispatcher.utils.job_status import JobStatus

from ion_CSP.slurm_submit_guard import (
    SlurmSubmitGuardError,
    install_guarded_slurm_submit,
    slurm_job_tag,
)


class FakeRemoteContext:
    """Small context double with remote files and scripted scheduler calls."""

    def __init__(self):
        self.remote_root = "/remote/ion-csp"
        self.files: dict[str, str] = {}
        self.calls: list[str] = []
        self.squeue_outputs = [""]
        self.sacct_outputs = [""]
        self.sbatch_result = (0, "12345\n", "")
        self.sbatch_raises = False
        self.query_failure: str | None = None

    def write_file(self, fname, write_str):
        self.files[fname] = write_str

    def read_file(self, fname):
        return self.files[fname]

    def check_file_exists(self, fname):
        return fname in self.files

    def block_call(self, command):
        self.calls.append(command)
        if "set -C; : > " in command:
            assert command.startswith(f"cd {self.remote_root} && ")
            lock_name = command.split("set -C; : > ", 1)[1].rstrip(")").strip("'\"")
            if lock_name in self.files:
                return self._result(1, "", "File exists")
            self.files[lock_name] = ""
            return self._result(0, "", "")
        if "mv -- " in command:
            assert command.startswith(f"cd {self.remote_root} && ")
            temp_name, final_name = command.split("mv -- ", 1)[1].split()
            temp_name = temp_name.strip("'\"")
            final_name = final_name.strip("'\"")
            self.files[final_name] = self.files.pop(temp_name)
            return self._result(0, "", "")
        if command.startswith("squeue "):
            if self.query_failure == "squeue":
                return self._result(1, "", "squeue unavailable")
            output = self.squeue_outputs.pop(0) if self.squeue_outputs else ""
            return self._result(0, output, "")
        if command.startswith("sacct "):
            if self.query_failure == "sacct":
                return self._result(1, "", "sacct unavailable")
            output = self.sacct_outputs.pop(0) if self.sacct_outputs else ""
            return self._result(0, output, "")
        if "sbatch --parsable" in command:
            if self.sbatch_raises:
                raise OSError("SSH transport closed after submit")
            return self._result(*self.sbatch_result)
        raise AssertionError(f"unexpected remote command: {command}")

    @staticmethod
    def _result(ret, stdout, stderr):
        return ret, None, BytesIO(stdout.encode()), BytesIO(stderr.encode())


class RemoteSlurm:
    """Class name intentionally matches dpdispatcher’s Slurm fallback check."""

    def __init__(self, context):
        self.context = context
        self.retry_count = 9
        self.original_do_submit = object()
        self.do_submit = self.original_do_submit
        self.status_results = []
        self.status_calls = []

    def serialize(self):
        return {"batch_type": "Slurm", "context_type": "SSHContext"}

    def gen_script(self, job):
        return "#!/bin/bash\n#SBATCH --parsable\nprintf ok\n"

    def gen_script_command(self, job):
        return "echo run\n"

    def check_status(self, job):
        self.status_calls.append(job.job_id)
        result = self.status_results.pop(0) if self.status_results else JobStatus.unknown
        if isinstance(result, BaseException):
            raise result
        return result

    def get_job_error(self, job):
        return None


class LocalContext:
    remote_root = "/tmp/local"


class LocalSlurm(RemoteSlurm):
    def serialize(self):
        return {"batch_type": "Slurm", "context_type": "LocalContext"}


@pytest.fixture
def job():
    return SimpleNamespace(job_hash="jobhash123", script_file_name="jobhash123.sub")


def _install(context, **kwargs):
    machine = RemoteSlurm(context)
    kwargs.setdefault("reconcile_timeout", 0)
    install_guarded_slurm_submit(machine, **kwargs)
    return machine


def _matching_lines(context):
    tag = slurm_job_tag(context.remote_root, "jobhash123")
    return tag, f"38680439|{tag.job_name}|{tag.comment}\n"


def _transient_status_error():
    return RuntimeError(
        "status command squeue fails to execute. "
        "error message:slurm_load_jobs error: Unexpected message received"
    )


def test_successful_sbatch_is_one_shot_and_persists_id(job):
    context = FakeRemoteContext()
    context.sbatch_result = (0, "12345;cluster\n", "")
    machine = _install(context)

    assert machine.retry_count == 0
    assert machine.do_submit(job) == "12345"
    assert context.files["jobhash123_job_id"] == "12345"
    assert context.files["jobhash123_ion_csp_slurm_submit.intent"]
    assert "jobhash123_ion_csp_slurm_submit.lock" in context.files

    sbatch_calls = [call for call in context.calls if "sbatch --parsable" in call]
    assert len(sbatch_calls) == 1
    tag = slurm_job_tag(context.remote_root, job.job_hash)
    assert f"--job-name={tag.job_name}" in sbatch_calls[0]
    assert f"--comment={tag.comment}" in sbatch_calls[0]
    assert f"#SBATCH --job-name={tag.job_name}" in context.files[job.script_file_name]
    assert f"#SBATCH --comment={tag.comment}" in context.files[job.script_file_name]
    sacct_calls = [call for call in context.calls if call.startswith("sacct ")]
    assert "--starttime=" in sacct_calls[0]
    assert "1970-01-01" not in sacct_calls[0]


def test_existing_intent_does_not_rewrite_running_submission_scripts(job):
    context = FakeRemoteContext()
    context.sbatch_result = (0, "12345\n", "")
    machine = _install(context)
    assert machine.do_submit(job) == "12345"

    context.files[job.script_file_name] = "running-script-sentinel"
    context.files[f"{job.script_file_name}.run"] = "running-run-sentinel"
    tag, matching_squeue = _matching_lines(context)
    context.squeue_outputs = [matching_squeue.replace("38680439", "12345")]
    context.sacct_outputs = [
        f"12345|{tag.job_name}|{tag.comment}|2026-11-12T00:00:00|RUNNING|0:0\n"
    ]

    assert machine.do_submit(job) == "12345"
    assert context.files[job.script_file_name] == "running-script-sentinel"
    assert context.files[f"{job.script_file_name}.run"] == "running-run-sentinel"
    assert len([call for call in context.calls if "sbatch --parsable" in call]) == 1


def test_accepted_but_error_response_recovers_exact_job_without_retry(job):
    context = FakeRemoteContext()
    tag, matching_squeue = _matching_lines(context)
    context.sbatch_result = (1, "", "Unexpected message")
    context.squeue_outputs = ["", matching_squeue]
    context.sacct_outputs = ["", f"38680439|{tag.job_name}|{tag.comment}|2026-11-12T00:00:00|PENDING|0:0\n"]
    machine = _install(context)

    assert machine.do_submit(job) == "38680439"
    assert context.files["jobhash123_job_id"] == "38680439"
    assert len([call for call in context.calls if "sbatch --parsable" in call]) == 1


def test_non_numeric_sbatch_response_is_reconciled_not_accepted_directly(job):
    context = FakeRemoteContext()
    tag, matching_squeue = _matching_lines(context)
    context.sbatch_result = (0, "12345.batch\n", "")
    context.squeue_outputs = ["", matching_squeue]
    context.sacct_outputs = [
        "",
        f"38680439|{tag.job_name}|{tag.comment}|2026-11-12T00:00:00|PENDING|0:0\n",
    ]
    machine = _install(context)

    assert machine.do_submit(job) == "38680439"
    assert context.files["jobhash123_job_id"] == "38680439"
    assert len([call for call in context.calls if "sbatch --parsable" in call]) == 1


def test_accepted_error_polls_accounting_without_resubmitting(job):
    context = FakeRemoteContext()
    tag, matching_squeue = _matching_lines(context)
    context.sbatch_result = (1, "", "response lost")
    context.squeue_outputs = ["", "", matching_squeue]
    context.sacct_outputs = [
        "",
        "",
        f"38680439|{tag.job_name}|{tag.comment}|2026-11-12T00:00:00|PENDING|0:0\n",
    ]
    now = [0.0]
    sleeps = []

    def clock():
        return now[0]

    def sleep(seconds):
        sleeps.append(seconds)
        now[0] += seconds

    machine = _install(
        context,
        reconcile_timeout=3,
        reconcile_interval=1,
        sleep_fn=sleep,
        clock_fn=clock,
    )

    assert machine.do_submit(job) == "38680439"
    assert sleeps == [1]
    assert len([call for call in context.calls if "sbatch --parsable" in call]) == 1


def test_sbatch_transport_loss_reconciles_before_failing(job):
    context = FakeRemoteContext()
    tag, matching_squeue = _matching_lines(context)
    context.sbatch_raises = True
    context.squeue_outputs = ["", matching_squeue]
    context.sacct_outputs = [
        "",
        f"38680439|{tag.job_name}|{tag.comment}|2026-11-12T00:00:00|PENDING|0:0\n",
    ]
    machine = _install(context)

    assert machine.do_submit(job) == "38680439"
    assert context.files["jobhash123_job_id"] == "38680439"
    assert len([call for call in context.calls if "sbatch --parsable" in call]) == 1


def test_zero_reconciliation_matches_fail_closed_and_second_call_never_submits(job):
    context = FakeRemoteContext()
    context.sbatch_result = (1, "", "accepted but response lost")
    context.squeue_outputs = ["", ""]
    context.sacct_outputs = ["", ""]
    machine = _install(context)

    with pytest.raises(SlurmSubmitGuardError, match="not uniquely recoverable"):
        machine.do_submit(job)
    first_sbatch_count = len([call for call in context.calls if "sbatch --parsable" in call])
    assert first_sbatch_count == 1

    # The durable intent/lock makes a later dpdispatcher recovery call
    # fail-closed rather than invoking sbatch for a second time.
    with pytest.raises(SlurmSubmitGuardError, match="refusing to resubmit"):
        machine.do_submit(job)
    assert len([call for call in context.calls if "sbatch --parsable" in call]) == 1


def test_multiple_matching_ids_fail_closed(job):
    context = FakeRemoteContext()
    tag = slurm_job_tag(context.remote_root, job.job_hash)
    context.sbatch_result = (1, "", "ambiguous")
    context.squeue_outputs = ["", f"1|{tag.job_name}|{tag.comment}\n2|{tag.job_name}|{tag.comment}\n"]
    context.sacct_outputs = ["", ""]
    machine = _install(context)

    with pytest.raises(SlurmSubmitGuardError, match="multiple Slurm jobs"):
        machine.do_submit(job)
    assert len([call for call in context.calls if "sbatch --parsable" in call]) == 1


def test_query_failure_blocks_sbatch_before_first_attempt(job):
    context = FakeRemoteContext()
    context.query_failure = "squeue"
    machine = _install(context)

    with pytest.raises(SlurmSubmitGuardError, match="squeue reconciliation failed"):
        machine.do_submit(job)
    assert not any("sbatch --parsable" in call for call in context.calls)


def test_stale_intent_is_fail_closed_without_a_wide_sacct_query(job):
    context = FakeRemoteContext()
    context.sbatch_result = (0, "12345\n", "")
    machine = _install(context)
    assert machine.do_submit(job) == "12345"
    intent_name = "jobhash123_ion_csp_slurm_submit.intent"
    intent = json.loads(context.files[intent_name])
    intent["created_at"] = "2000-01-01T00:00:00+00:00"
    context.files[intent_name] = json.dumps(intent)

    with pytest.raises(SlurmSubmitGuardError, match="older than the accounting"):
        machine.do_submit(job)
    assert len([call for call in context.calls if "sbatch --parsable" in call]) == 1


def test_local_context_is_a_no_op(job):
    context = LocalContext()
    machine = LocalSlurm(context)
    original = machine.do_submit
    original_check_status = machine.check_status

    assert install_guarded_slurm_submit(machine) is machine
    assert machine.do_submit is original
    assert machine.check_status.__func__ is original_check_status.__func__
    assert machine.check_status.__self__ is original_check_status.__self__
    assert machine.retry_count == 9


def test_transient_status_error_retries_and_recovers(job):
    context = FakeRemoteContext()
    machine = _install(context, status_retry_interval=0.25)
    job.job_id = "38680439"
    sleeps = []
    machine._ion_csp_slurm_sleep_fn = sleeps.append
    machine.status_results = [_transient_status_error(), JobStatus.running]

    assert machine.check_status(job) == JobStatus.running
    assert machine.status_calls == [job.job_id, job.job_id]
    assert sleeps == [0.25]


@pytest.mark.parametrize(
    "prior_status",
    [JobStatus.waiting, JobStatus.running, JobStatus.completing],
)
def test_exhausted_status_retry_preserves_prior_active_status(
    job, monkeypatch, prior_status
):
    context = FakeRemoteContext()
    machine = _install(context, status_retry_interval=0.1)
    job.job_id = "38680439"
    job.job_state = prior_status
    machine.status_results = [_transient_status_error() for _ in range(3)]
    sleeps = []
    machine._ion_csp_slurm_sleep_fn = sleeps.append
    warnings = []
    monkeypatch.setattr(
        "ion_CSP.slurm_submit_guard.dlog.warning",
        lambda *args, **kwargs: warnings.append((args, kwargs)),
    )

    assert machine.check_status(job) == prior_status
    assert len(machine.status_calls) == 3
    assert sleeps == [0.1, 0.1]
    assert len(warnings) == 1


@pytest.mark.parametrize(
    "prior_status",
    [None, JobStatus.unsubmitted, JobStatus.unknown],
)
def test_exhausted_status_retry_uses_waiting_for_unresolved_job_with_valid_id(
    job, prior_status
):
    context = FakeRemoteContext()
    machine = _install(context, sleep_fn=lambda _seconds: None)
    job.job_id = "38680439"
    job.job_state = prior_status
    machine.status_results = [_transient_status_error() for _ in range(3)]

    assert machine.check_status(job) == JobStatus.waiting


@pytest.mark.parametrize("prior_status", [JobStatus.terminated, JobStatus.finished])
def test_exhausted_status_retry_preserves_terminal_state(
    job, monkeypatch, prior_status
):
    context = FakeRemoteContext()
    machine = _install(context, sleep_fn=lambda _seconds: None)
    job.job_id = "38680439"
    job.job_state = prior_status
    machine.status_results = [_transient_status_error() for _ in range(3)]
    warnings = []
    monkeypatch.setattr(
        "ion_CSP.slurm_submit_guard.dlog.warning",
        lambda *args, **kwargs: warnings.append((args, kwargs)),
    )

    assert machine.check_status(job) == prior_status
    assert job.job_state == prior_status
    assert len(warnings) == 1


def test_exhausted_status_retry_preserves_compatible_failed_state(job, monkeypatch):
    import ion_CSP.slurm_submit_guard as guard_module

    failed_status = 7
    compatible_statuses = SimpleNamespace(
        waiting=JobStatus.waiting,
        running=JobStatus.running,
        completing=JobStatus.completing,
        terminated=JobStatus.terminated,
        finished=JobStatus.finished,
        failed=failed_status,
        unsubmitted=JobStatus.unsubmitted,
        unknown=JobStatus.unknown,
    )
    monkeypatch.setattr(guard_module, "JobStatus", compatible_statuses)
    context = FakeRemoteContext()
    machine = _install(context, sleep_fn=lambda _seconds: None)
    job.job_id = "38680439"
    job.job_state = failed_status
    machine.status_results = [_transient_status_error() for _ in range(3)]

    assert machine.check_status(job) == failed_status
    assert job.job_state == failed_status


def test_exhausted_status_retry_without_active_state_or_job_id_propagates(job):
    context = FakeRemoteContext()
    machine = _install(context, sleep_fn=lambda _seconds: None)
    job.job_id = ""
    job.job_state = JobStatus.terminated
    machine.status_results = [_transient_status_error() for _ in range(3)]

    with pytest.raises(RuntimeError, match="Unexpected message received"):
        machine.check_status(job)


@pytest.mark.parametrize("prior_status", [JobStatus.unknown, JobStatus.running])
def test_exhausted_status_retry_with_invalid_job_id_propagates(job, prior_status):
    context = FakeRemoteContext()
    machine = _install(context, sleep_fn=lambda _seconds: None)
    job.job_id = "not-a-slurm-job-id"
    job.job_state = prior_status
    machine.status_results = [_transient_status_error() for _ in range(3)]

    with pytest.raises(RuntimeError, match="Unexpected message received"):
        machine.check_status(job)


def test_later_status_poll_recovers_after_a_fallback(job):
    context = FakeRemoteContext()
    machine = _install(context, sleep_fn=lambda _seconds: None)
    job.job_id = "38680439"
    job.job_state = JobStatus.running
    machine.status_results = [
        _transient_status_error(),
        _transient_status_error(),
        _transient_status_error(),
        JobStatus.completing,
    ]

    assert machine.check_status(job) == JobStatus.running
    assert machine.check_status(job) == JobStatus.completing
    assert len(machine.status_calls) == 4


def test_dispatcher_job_state_remains_active_then_recovers_on_later_poll():
    context = FakeRemoteContext()
    machine = _install(context, sleep_fn=lambda _seconds: None)
    dispatcher_job = DispatcherJob(
        [],
        resources=SimpleNamespace(serialize=lambda: {}, wait_time=0),
        machine=machine,
    )
    dispatcher_job.job_id = "38680439"
    dispatcher_job.job_state = JobStatus.running
    machine.status_results = [
        _transient_status_error(),
        _transient_status_error(),
        _transient_status_error(),
        JobStatus.finished,
    ]

    dispatcher_job.get_job_state()
    assert dispatcher_job.job_state == JobStatus.running
    dispatcher_job.get_job_state()
    assert dispatcher_job.job_state == JobStatus.finished


def test_dispatcher_terminal_state_does_not_trigger_a_new_submission():
    context = FakeRemoteContext()
    machine = _install(context, sleep_fn=lambda _seconds: None)
    dispatcher_job = DispatcherJob(
        [],
        resources=SimpleNamespace(serialize=lambda: {}, wait_time=0),
        machine=machine,
    )
    dispatcher_job.job_id = "38680439"
    dispatcher_job.job_state = JobStatus.terminated
    machine.status_results = [_transient_status_error() for _ in range(3)]

    dispatcher_job.get_job_state()
    assert dispatcher_job.job_state == JobStatus.terminated
    with pytest.raises(RuntimeError, match="failed 1 times"):
        dispatcher_job.handle_unexpected_job_state()
    assert not any("sbatch --parsable" in call for call in context.calls)


def test_unrelated_status_runtime_error_is_not_retried(job):
    context = FakeRemoteContext()
    machine = _install(context)
    job.job_id = "38680439"
    machine.status_results = [RuntimeError("squeue unavailable for another reason")]

    with pytest.raises(RuntimeError, match="another reason"):
        machine.check_status(job)
    assert len(machine.status_calls) == 1


def test_remote_guard_installation_is_idempotent_for_status_wrapper():
    context = FakeRemoteContext()
    machine = _install(context)
    guarded_status = machine.check_status

    assert install_guarded_slurm_submit(machine) is machine
    assert machine.check_status is guarded_status
