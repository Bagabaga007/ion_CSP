"""One-shot Slurm submission protection for VASP dispatches.

``dpdispatcher``'s Slurm implementation decorates ``do_submit`` with a retry
decorator.  That is unsafe for ``sbatch --parsable``: a non-zero return can
mean that Slurm accepted the job and only the response was lost.  Retrying in
that situation creates a second VASP job.

This module deliberately installs a *per-instance* ``do_submit`` adapter.  It
does not change dpdispatcher's Slurm class, and it is not installed for local
contexts.  The adapter records an intent and an atomic lock before invoking
``sbatch``.  Once an intent exists, every later call reconciles the exact
``job_name``/``comment`` pair through both ``squeue`` and ``sacct``; it never
submits that intent again.
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
import shlex
import time
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from types import MethodType
from typing import Any, Iterable

try:  # dpdispatcher is a runtime dependency, but keep import errors explicit.
    from dpdispatcher.machines.slurm import Slurm
    from dpdispatcher.utils.job_status import JobStatus
    from dpdispatcher.dlog import dlog
except ImportError:  # pragma: no cover - exercised only in incomplete installs.
    Slurm = None  # type: ignore[assignment,misc]
    JobStatus = None  # type: ignore[assignment,misc]
    dlog = logging.getLogger(__name__)


_JOB_ID_RE = re.compile(r"^(?:\d+)(?:_[0-9]+)?(?:\+[0-9]+)?$")
_SBATCH_RESPONSE_RE = re.compile(r"^\d+(?:;[^;\s]+)?$")
_SLURM_JOB_NAME_PREFIX = "IONCSP_"
_SLURM_COMMENT_PREFIX = "IONCSP_"
_INTENT_SUFFIX = "_ion_csp_slurm_submit.intent"
_LOCK_SUFFIX = "_ion_csp_slurm_submit.lock"
_ACCOUNTING_LOOKBACK = timedelta(days=1)
_ACCOUNTING_MAX_AGE = timedelta(days=7)
_TRANSIENT_STATUS_ERROR = "slurm_load_jobs error: Unexpected message received"


class SlurmSubmitGuardError(RuntimeError):
    """A submission could not be proven safe to continue.

    Every error raised by the guard is fail-closed: the caller may inspect the
    persisted intent and scheduler state, but must not transparently submit
    the same intent again.
    """


@dataclass(frozen=True)
class SlurmJobTag:
    """Stable scheduler identity derived from a remote root and job hash."""

    remote_root: str
    job_hash: str
    job_name: str
    comment: str


def slurm_job_tag(remote_root: str, job_hash: str) -> SlurmJobTag:
    """Return deterministic, scheduler-safe identity fields.

    A 128-bit digest is retained in both fields.  This keeps the job name
    comfortably below Slurm's display-width defaults while making collisions
    impractical for the remote-root/job-hash pair that dpdispatcher uses.
    """

    root = str(remote_root)
    digest = hashlib.sha256(f"{root}\0{job_hash}".encode("utf-8")).hexdigest()
    return SlurmJobTag(
        remote_root=root,
        job_hash=str(job_hash),
        job_name=f"{_SLURM_JOB_NAME_PREFIX}{digest[:32]}",
        comment=f"{_SLURM_COMMENT_PREFIX}{digest[:32]}",
    )


def intent_filename(job_hash: str) -> str:
    """Return the remote intent filename for a dpdispatcher job hash."""

    return f"{job_hash}{_INTENT_SUFFIX}"


def lock_filename(job_hash: str) -> str:
    """Return the remote lock filename for a dpdispatcher job hash."""

    return f"{job_hash}{_LOCK_SUFFIX}"


def install_guarded_slurm_submit(
    machine: Any,
    *,
    reconcile_timeout: float = 90.0,
    reconcile_interval: float = 2.0,
    status_retry_attempts: int = 3,
    status_retry_interval: float = 1.0,
    sleep_fn: Any = time.sleep,
    clock_fn: Any = time.monotonic,
) -> Any:
    """Install the one-shot submit adapter on one VASP machine instance.

    ``LocalContext`` and ``LazyLocalContext`` are intentionally no-ops.  The
    guard is only useful for a Slurm machine backed by a remote context; the
    local shell path must retain dpdispatcher's ordinary behavior.

    The adapter is assigned to the instance rather than changing the Slurm
    class.  This shadows the class-level ``@retry`` method for this machine
    only, so no hidden retry can occur on an ambiguous ``sbatch`` response.
    Calling this function repeatedly for the same instance is idempotent.
    """

    if not _is_slurm_machine(machine) or _is_local_context(machine):
        return machine
    if getattr(machine, "_ion_csp_slurm_submit_guard_installed", False):
        return machine
    if reconcile_timeout < 0:
        raise ValueError("reconcile_timeout must be non-negative")
    if reconcile_interval < 0:
        raise ValueError("reconcile_interval must be non-negative")
    if status_retry_attempts < 1:
        raise ValueError("status_retry_attempts must be at least one")
    if status_retry_interval < 0:
        raise ValueError("status_retry_interval must be non-negative")

    # dpdispatcher uses ``retry_count`` while handling terminal jobs.  Keep
    # this instance one-shot even after an ambiguous submit response reaches
    # its outer state machine.
    machine.retry_count = 0
    machine._ion_csp_slurm_reconcile_timeout = float(reconcile_timeout)
    machine._ion_csp_slurm_reconcile_interval = float(reconcile_interval)
    machine._ion_csp_slurm_status_retry_attempts = int(status_retry_attempts)
    machine._ion_csp_slurm_status_retry_interval = float(status_retry_interval)
    machine._ion_csp_slurm_sleep_fn = sleep_fn
    machine._ion_csp_slurm_clock_fn = clock_fn
    machine.do_submit = MethodType(_guarded_do_submit, machine)
    original_check_status = getattr(machine, "check_status", None)
    if callable(original_check_status):
        machine._ion_csp_slurm_original_check_status = original_check_status
        machine.check_status = MethodType(_guarded_check_status, machine)
    machine._ion_csp_slurm_submit_guard_installed = True
    return machine


# Keep the descriptive name used by the first implementation as a small
# compatibility alias.  VASP integration uses the explicit public API above.
install_slurm_submit_guard = install_guarded_slurm_submit


def _guarded_check_status(machine: Any, job: Any) -> Any:
    """Retry a specific transient Slurm query error without failing the job.

    A temporary ``squeue`` controller response must not turn an already
    submitted VASP job into a failed dispatch.  Only the known Slurm error is
    retried; all other status errors keep dpdispatcher’s original behavior.
    """

    check_status = machine._ion_csp_slurm_original_check_status
    attempts = machine._ion_csp_slurm_status_retry_attempts
    interval = machine._ion_csp_slurm_status_retry_interval
    sleep_fn = machine._ion_csp_slurm_sleep_fn
    last_error: RuntimeError | None = None

    for attempt in range(attempts):
        try:
            return check_status(job)
        except RuntimeError as exc:
            if _TRANSIENT_STATUS_ERROR not in str(exc):
                raise
            last_error = exc
            if attempt + 1 < attempts:
                sleep_fn(interval)

    assert last_error is not None
    fallback_status = _status_after_transient_poll_error(job)
    if fallback_status is None:
        prior_status = getattr(job, "job_state", None)
        dlog.warning(
            "Transient Slurm status query failed for job %s after %d attempts; "
            "keeping prior status %s and propagating the polling error",
            getattr(job, "job_hash", "<unknown>"),
            attempts,
            getattr(prior_status, "name", str(prior_status)),
        )
        raise last_error

    dlog.warning(
        "Transient Slurm status query failed for job %s after %d attempts; "
        "preserving status %s for this poll",
        getattr(job, "job_hash", "<unknown>"),
        attempts,
        getattr(fallback_status, "name", str(fallback_status)),
    )
    return fallback_status


def _status_after_transient_poll_error(job: Any) -> Any | None:
    """Return only a state justified by prior evidence and a valid job ID."""

    if JobStatus is None or not _has_valid_job_id(job):
        return None
    status = getattr(job, "job_state", None)

    active_statuses = (
        JobStatus.waiting,
        JobStatus.running,
        JobStatus.completing,
    )
    terminal_statuses = tuple(
        candidate
        for candidate in (
            getattr(JobStatus, "terminated", None),
            getattr(JobStatus, "finished", None),
            getattr(JobStatus, "failed", None),
        )
        if candidate is not None
    )
    if status in (*active_statuses, *terminal_statuses):
        return status
    if status is None or status in (JobStatus.unsubmitted, JobStatus.unknown):
        return JobStatus.waiting
    return None


def _has_valid_job_id(job: Any) -> bool:
    """Require a Slurm-shaped identifier before reporting a retained state."""

    job_id = str(getattr(job, "job_id", "")).strip()
    return _JOB_ID_RE.fullmatch(job_id) is not None


def _is_slurm_machine(machine: Any) -> bool:
    if Slurm is not None and isinstance(machine, Slurm):
        return True
    # This fallback keeps the adapter straightforward to exercise with a
    # small fake machine in unit tests and with compatible dpdispatcher forks.
    if machine.__class__.__name__.lower() == "slurm":
        return True
    try:
        description = machine.serialize()
    except (AttributeError, TypeError, ValueError):
        return False
    return isinstance(description, dict) and str(
        description.get("batch_type", "")
    ).lower() == "slurm"


def _is_local_context(machine: Any) -> bool:
    context = getattr(machine, "context", None)
    if context is None:
        return False
    context_name = context.__class__.__name__.lower()
    if context_name in {"localcontext", "lazylocalcontext"}:
        return True
    try:
        machine_description = machine.serialize()
    except (AttributeError, TypeError, ValueError):
        machine_description = None
    if isinstance(machine_description, dict):
        return str(machine_description.get("context_type", "")).lower() in {
            "localcontext",
            "lazylocalcontext",
        }
    return False


def _guarded_do_submit(machine: Any, job: Any) -> str:
    """Bound per-instance ``do_submit`` implementation with no retry layer."""

    context = getattr(machine, "context", None)
    if context is None:
        raise SlurmSubmitGuardError("Slurm submit guard requires a bound context")

    remote_root = getattr(context, "remote_root", None)
    if remote_root is None:
        raise SlurmSubmitGuardError("Slurm submit guard requires context.remote_root")
    tag = slurm_job_tag(str(remote_root), job.job_hash)
    intent_name = intent_filename(job.job_hash)
    lock_name = lock_filename(job.job_hash)

    payload = _intent_payload(tag)
    intent_exists = _context_file_exists(context, intent_name)
    lock_exists = _context_file_exists(context, lock_name)
    if intent_exists or lock_exists:
        # Existing state is evidence of a prior or concurrent attempt.  Never
        # call sbatch in this branch, even if the scheduler query is empty.
        existing_intent = _validate_existing_intent(context, intent_name, payload)
        sacct_start = _sacct_starttime_from_intent(existing_intent)
        recovered_id = _reconcile_until_resolved(
            context,
            tag,
            sacct_start=sacct_start,
            timeout=machine._ion_csp_slurm_reconcile_timeout,
            interval=machine._ion_csp_slurm_reconcile_interval,
            sleep_fn=machine._ion_csp_slurm_sleep_fn,
            clock_fn=machine._ion_csp_slurm_clock_fn,
        )
        if recovered_id is None:
            raise SlurmSubmitGuardError(
                f"existing Slurm submit intent for {job.job_hash} has no "
                "uniquely recoverable job ID; refusing to resubmit"
            )
        _persist_job_id(context, job, recovered_id)
        return recovered_id

    # mkdir/creation with noclobber is atomic on the remote filesystem.  A
    # failed creation is treated as a possible concurrent owner, never as a
    # reason to retry sbatch.
    if not _acquire_remote_lock(context, lock_name):
        existing_intent = _validate_existing_intent(context, intent_name, payload)
        sacct_start = _sacct_starttime_from_intent(existing_intent)
        recovered_id = _reconcile_until_resolved(
            context,
            tag,
            sacct_start=sacct_start,
            timeout=machine._ion_csp_slurm_reconcile_timeout,
            interval=machine._ion_csp_slurm_reconcile_interval,
            sleep_fn=machine._ion_csp_slurm_sleep_fn,
            clock_fn=machine._ion_csp_slurm_clock_fn,
        )
        if recovered_id is None:
            raise SlurmSubmitGuardError(
                f"concurrent Slurm submit intent for {job.job_hash} has no "
                "uniquely recoverable job ID; refusing to resubmit"
            )
        _persist_job_id(context, job, recovered_id)
        return recovered_id

    try:
        _atomic_write_intent(context, intent_name, payload)
    except Exception as exc:
        raise SlurmSubmitGuardError(
            f"could not persist Slurm submit intent for {job.job_hash}; "
            "refusing to call sbatch"
        ) from exc

    intent_obj = json.loads(payload)
    sacct_start = _sacct_starttime_from_intent(intent_obj)

    # A preflight protects against an accepted job whose intent/lock was lost
    # by an earlier client.  With a fresh lock, zero matches is the only state
    # that permits the one sbatch call.
    preflight_id = _reconcile_exact_job_id(context, tag, sacct_start=sacct_start)
    if preflight_id is not None:
        _persist_job_id(context, job, preflight_id)
        return preflight_id

    # Only the new-lock/zero-preflight-match branch may write the submission
    # scripts.  Recovery must not truncate a script that a previously
    # accepted job is still executing.
    script_file_name = job.script_file_name
    script_str = machine.gen_script(job)
    script_str = _with_slurm_identity(script_str, tag)
    context.write_file(fname=script_file_name, write_str=script_str)
    script_run_name = f"{script_file_name}.run"
    context.write_file(
        fname=script_run_name,
        write_str=machine.gen_script_command(job),
    )

    command = "cd {} && sbatch --parsable --job-name={} --comment={} {}".format(
        shlex.quote(str(context.remote_root)),
        shlex.quote(tag.job_name),
        shlex.quote(tag.comment),
        shlex.quote(script_file_name),
    )
    sbatch_transport_error = None
    try:
        ret, stdout_text, stderr_text = _call(context, command)
    except SlurmSubmitGuardError as exc:
        # A transport/read failure is indistinguishable from an accepted job
        # whose response was lost.  Reconcile before surfacing the failure;
        # this catch is scoped to sbatch and cannot suppress query failures.
        sbatch_transport_error = exc
        ret, stdout_text, stderr_text = -1, "", ""
    direct_id = _parse_sbatch_response(stdout_text) if ret == 0 else None
    if direct_id is not None:
        _persist_job_id(context, job, direct_id)
        return direct_id

    # Do not distinguish a transport error from an accepted-but-error
    # response.  In either case, reconcile once and fail closed if the exact
    # scheduler identity cannot be proven.
    try:
        recovered_id = _reconcile_until_resolved(
            context,
            tag,
            sacct_start=sacct_start,
            timeout=machine._ion_csp_slurm_reconcile_timeout,
            interval=machine._ion_csp_slurm_reconcile_interval,
            sleep_fn=machine._ion_csp_slurm_sleep_fn,
            clock_fn=machine._ion_csp_slurm_clock_fn,
        )
    except SlurmSubmitGuardError:
        raise
    if recovered_id is not None:
        _persist_job_id(context, job, recovered_id)
        return recovered_id

    detail = stderr_text.strip() or stdout_text.strip() or "no scheduler ID"
    if sbatch_transport_error is not None:
        raise SlurmSubmitGuardError(
            f"sbatch transport failed for {job.job_hash}; scheduler identity "
            "was not uniquely recoverable, refusing to resubmit"
        ) from sbatch_transport_error
    raise SlurmSubmitGuardError(
        f"sbatch response for {job.job_hash} was not uniquely recoverable "
        f"(return code {ret}); refusing to resubmit: {detail}"
    )


def _intent_payload(tag: SlurmJobTag) -> str:
    return json.dumps(
        {
            "schema": 1,
            "remote_root": tag.remote_root,
            "job_hash": tag.job_hash,
            "job_name": tag.job_name,
            "comment": tag.comment,
            "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        },
        ensure_ascii=True,
        sort_keys=True,
        separators=(",", ":"),
    ) + "\n"


def _validate_existing_intent(
    context: Any, intent_name: str, expected: str
) -> dict[str, Any]:
    if not _context_file_exists(context, intent_name):
        raise SlurmSubmitGuardError(
            f"remote Slurm lock {intent_name} exists without an intent; "
            "refusing to submit"
        )
    try:
        actual = context.read_file(intent_name)
    except Exception as exc:
        raise SlurmSubmitGuardError(
            f"cannot read remote Slurm intent {intent_name}; refusing to submit"
        ) from exc
    try:
        actual_obj = json.loads(actual)
        expected_obj = json.loads(expected)
    except (TypeError, ValueError) as exc:
        raise SlurmSubmitGuardError(
            f"remote Slurm intent {intent_name} is malformed; refusing to submit"
        ) from exc
    for key in ("schema", "remote_root", "job_hash", "job_name", "comment"):
        if actual_obj.get(key) != expected_obj.get(key):
            raise SlurmSubmitGuardError(
                f"remote Slurm intent {intent_name} does not match this job; "
                "refusing to submit"
            )
    if not isinstance(actual_obj.get("created_at"), str):
        raise SlurmSubmitGuardError(
            f"remote Slurm intent {intent_name} has no valid creation time; "
            "refusing to submit"
        )
    return actual_obj


def _sacct_starttime_from_intent(intent: dict[str, Any]) -> str:
    """Bound sacct's date range while covering delayed accounting records."""

    value = intent.get("created_at")
    try:
        created_at = datetime.fromisoformat(value)
    except (TypeError, ValueError) as exc:
        raise SlurmSubmitGuardError(
            "remote Slurm intent has an invalid creation time; refusing to submit"
        ) from exc
    if created_at.tzinfo is None:
        created_at = created_at.replace(tzinfo=timezone.utc)
    created_at = created_at.astimezone(timezone.utc)
    now = datetime.now(timezone.utc)
    if created_at > now + timedelta(minutes=5):
        raise SlurmSubmitGuardError(
            "remote Slurm intent creation time is in the future; refusing to submit"
        )
    if now - created_at > _ACCOUNTING_MAX_AGE:
        raise SlurmSubmitGuardError(
            "remote Slurm intent is older than the accounting recovery window; "
            "refusing to submit"
        )
    start = max(created_at - _ACCOUNTING_LOOKBACK, now - _ACCOUNTING_MAX_AGE)
    return start.strftime("%Y-%m-%dT%H:%M:%S")


def _acquire_remote_lock(context: Any, lock_name: str) -> bool:
    command = _remote_shell_command(
        context, f"(set -C; : > {shlex.quote(lock_name)})"
    )
    ret, _stdout, stderr = _call(context, command)
    if ret == 0:
        return True
    # A pre-existing lock is a normal concurrent/recovery condition.  Any
    # other failure is still fail-closed because we cannot prove ownership.
    if _context_file_exists(context, lock_name):
        return False
    detail = stderr.strip() or "lock creation failed"
    raise SlurmSubmitGuardError(
        f"cannot atomically acquire remote Slurm lock {lock_name}: {detail}"
    )


def _atomic_write_intent(context: Any, intent_name: str, payload: str) -> None:
    temp_name = f"{intent_name}.tmp"
    context.write_file(fname=temp_name, write_str=payload)
    ret, _stdout, stderr = _call(
        context,
        _remote_shell_command(
            context,
            f"mv -- {shlex.quote(temp_name)} {shlex.quote(intent_name)}",
        ),
    )
    if ret != 0:
        raise SlurmSubmitGuardError(
            f"atomic rename of remote Slurm intent {intent_name} failed: "
            f"{stderr.strip() or 'unknown error'}"
        )


def _with_slurm_identity(script: str, tag: SlurmJobTag) -> str:
    """Add identity directives without relying on user shell quoting."""

    lines = script.splitlines(keepends=True)
    identity_lines = [
        f"#SBATCH --job-name={tag.job_name}\n",
        f"#SBATCH --comment={tag.comment}\n",
    ]
    insert_at = 1 if lines and lines[0].startswith("#!") else 0
    lines[insert_at:insert_at] = identity_lines
    return "".join(lines)


def _reconcile_until_resolved(
    context: Any,
    tag: SlurmJobTag,
    *,
    sacct_start: str,
    timeout: float,
    interval: float,
    sleep_fn: Any,
    clock_fn: Any,
) -> str | None:
    """Poll only scheduler state; never repeat ``sbatch``.

    Slurm accounting can lag the controller by tens of seconds.  A zero-match
    response is therefore retried for a bounded period, while query errors and
    multiple matches fail immediately as uncertain.  The timeout is measured
    with an injectable monotonic clock so unit tests need not wait.
    """

    deadline = clock_fn() + max(0.0, timeout)
    while True:
        recovered_id = _reconcile_exact_job_id(
            context, tag, sacct_start=sacct_start
        )
        if recovered_id is not None:
            return recovered_id
        now = clock_fn()
        if now >= deadline:
            return None
        remaining = deadline - now
        wait_for = min(max(0.0, interval), remaining)
        if wait_for <= 0.0:
            # A non-progressing injected clock/interval must still terminate
            # rather than spin forever on an empty scheduler response.
            return None
        sleep_fn(wait_for)


def _reconcile_exact_job_id(
    context: Any, tag: SlurmJobTag, *, sacct_start: str
) -> str | None:
    """Union exact matches from squeue and sacct, failing on uncertainty."""

    squeue_command = (
        "squeue --noheader "
        f"--name={shlex.quote(tag.job_name)} "
        f"--format={shlex.quote('%i|%.64j|%.64k')}"
    )
    sacct_command = (
        "sacct --noheader --parsable2 "
        f"--name={shlex.quote(tag.job_name)} "
        f"--starttime={shlex.quote(sacct_start)} "
        "--format=JobIDRaw,JobName%64,Comment%64,Submit,State,ExitCode"
    )

    squeue_ret, squeue_out, squeue_err = _call(context, squeue_command)
    if squeue_ret != 0:
        raise SlurmSubmitGuardError(
            f"squeue reconciliation failed for {tag.job_hash}: "
            f"{squeue_err.strip() or 'unknown error'}"
        )
    squeue_ids = _parse_squeue_matches(squeue_out, tag)

    sacct_ret, sacct_out, sacct_err = _call(context, sacct_command)
    if sacct_ret != 0:
        raise SlurmSubmitGuardError(
            f"sacct reconciliation failed for {tag.job_hash}: "
            f"{sacct_err.strip() or 'unknown error'}"
        )
    sacct_ids = _parse_sacct_matches(sacct_out, tag)

    job_ids = squeue_ids | sacct_ids
    if len(job_ids) > 1:
        raise SlurmSubmitGuardError(
            f"multiple Slurm jobs match {tag.job_name}/{tag.comment}: "
            + ", ".join(sorted(job_ids))
        )
    return next(iter(job_ids), None)


def _parse_squeue_matches(output: str, tag: SlurmJobTag) -> set[str]:
    matches: set[str] = set()
    for line in _nonempty_lines(output):
        fields = line.split("|")
        if len(fields) != 3:
            raise SlurmSubmitGuardError(
                f"unexpected squeue reconciliation output for {tag.job_hash}"
            )
        job_id, job_name, comment = (field.strip() for field in fields)
        if job_name != tag.job_name or comment != tag.comment:
            continue
        canonical = _canonical_job_id(job_id)
        if canonical is None:
            raise SlurmSubmitGuardError(
                f"invalid matching squeue job ID for {tag.job_hash}: {job_id!r}"
            )
        matches.add(canonical)
    return matches


def _parse_sacct_matches(output: str, tag: SlurmJobTag) -> set[str]:
    matches: set[str] = set()
    for line in _nonempty_lines(output):
        fields = line.split("|")
        if len(fields) < 3:
            raise SlurmSubmitGuardError(
                f"unexpected sacct reconciliation output for {tag.job_hash}"
            )
        job_id, job_name, comment = (field.strip() for field in fields[:3])
        if job_name != tag.job_name or comment != tag.comment:
            continue
        canonical = _canonical_job_id(job_id)
        if canonical is None:
            raise SlurmSubmitGuardError(
                f"invalid matching sacct job ID for {tag.job_hash}: {job_id!r}"
            )
        matches.add(canonical)
    return matches


def _canonical_job_id(value: str) -> str | None:
    value = value.strip().split(";", 1)[0].strip()
    # sacct can report a batch/extern step (123.batch).  It is the same
    # allocation identity for this purpose, so collapse the step suffix.
    if "." in value:
        base, _step = value.split(".", 1)
        value = base
    return value if _JOB_ID_RE.fullmatch(value) else None


def _parse_sbatch_response(output: str) -> str | None:
    tokens = [line.strip() for line in output.splitlines() if line.strip()]
    if len(tokens) != 1:
        return None
    token = tokens[0]
    if _SBATCH_RESPONSE_RE.fullmatch(token) is None:
        return None
    return token.split(";", 1)[0]


def _persist_job_id(context: Any, job: Any, job_id: str) -> None:
    if not job_id:
        raise SlurmSubmitGuardError("refusing to persist an empty Slurm job ID")
    try:
        context.write_file(fname=f"{job.job_hash}_job_id", write_str=job_id)
    except Exception as exc:
        raise SlurmSubmitGuardError(
            f"could not persist dpdispatcher job ID for {job.job_hash}"
        ) from exc


def _context_file_exists(context: Any, filename: str) -> bool:
    try:
        return bool(context.check_file_exists(filename))
    except Exception as exc:
        raise SlurmSubmitGuardError(
            f"cannot inspect remote Slurm state {filename}; refusing to submit"
        ) from exc


def _call(context: Any, command: str) -> tuple[int, str, str]:
    try:
        result = context.block_call(command)
        ret, _stdin, stdout, stderr = result
    except Exception as exc:
        raise SlurmSubmitGuardError(
            f"remote Slurm command could not be queried: {command}"
        ) from exc
    try:
        return int(ret), _stream_text(stdout), _stream_text(stderr)
    except Exception as exc:
        raise SlurmSubmitGuardError(
            f"remote Slurm command returned unreadable output: {command}"
        ) from exc


def _stream_text(stream: Any) -> str:
    if stream is None:
        return ""
    if hasattr(stream, "read"):
        value = stream.read()
    elif hasattr(stream, "readlines"):
        value = "".join(stream.readlines())
    else:
        value = stream
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    if isinstance(value, str):
        return value
    if isinstance(value, Iterable):
        return "".join(
            item.decode("utf-8", errors="replace") if isinstance(item, bytes) else str(item)
            for item in value
        )
    return str(value)


def _remote_shell_command(context: Any, command: str) -> str:
    """Run a state-mutating helper explicitly below the bound remote root.

    SSHContext already changes directory before ``block_call``; the explicit
    prefix is harmless there and is important for compatible contexts whose
    command working directory is not guaranteed by the implementation.
    """

    remote_root = getattr(context, "remote_root", None)
    if remote_root is None:
        raise SlurmSubmitGuardError(
            "remote Slurm helper command requires context.remote_root"
        )
    return f"cd {shlex.quote(str(remote_root))} && {command}"


def _nonempty_lines(output: str) -> list[str]:
    return [line.strip() for line in output.splitlines() if line.strip()]


__all__ = [
    "SlurmJobTag",
    "SlurmSubmitGuardError",
    "install_guarded_slurm_submit",
    "install_slurm_submit_guard",
    "intent_filename",
    "lock_filename",
    "slurm_job_tag",
]
