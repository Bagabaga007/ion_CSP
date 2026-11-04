import hashlib
import os
import secrets
import sys
import subprocess
import time
import pytest
from ion_CSP.failed_write_trace import (
    MAX_RAW_BYTES,
    MAX_SUMMARY_BYTES,
    RANK_DIRECTORY,
    encode_summary,
    parse_trace,
    rank_pid_mapping,
    supervise,
    main,
)


def _mapping():
    return {1001: 0, 1002: 1, 1003: 2, 1004: 3}


def _trace(path="/scratch/task/OUTCAR", pid=1001):
    return (
        f'{pid} 1793590000.001 write(6<{path}>, ""..., 1) = -1 EFBIG (File size limit exceeded)\n'
        f'{pid} 1793590000.002 --- SIGXFSZ {{si_signo=SIGXFSZ}} ---\n'
    )


def _failed_write(path, errno, pid=1001, timestamp="1793590000.001"):
    return (
        f'{pid} {timestamp} write(9<{path}>, ""..., 1) = -1 {errno} (synthetic failure)\n'
    )


def _parse(source, *, stage_dir, task_root=None, **kwargs):
    return parse_trace(
        source,
        stage_dir=stage_dir,
        task_root=stage_dir if task_root is None else task_root,
        **kwargs,
    )


def test_failed_write_with_deleted_path_is_confirmed_but_reports_size_unavailable(tmp_path):
    trace = _trace(f"{tmp_path}/OUTCAR (deleted)")
    summary = _parse(trace, stage_dir=tmp_path, pid_to_rank=_mapping())
    assert summary["status"] == "failed_fd_path_confirmed"
    assert summary["events"][0]["rank"] == 0
    assert summary["events"][0]["path"] == "OUTCAR"
    assert summary["events"][0]["path_state"] == "stage_relative"
    assert summary["events"][0]["leaf_state"] == "unverified_or_deleted"
    assert summary["events"][0]["requested_bytes"] == 1
    assert summary["events"][0]["requested_units"] == "bytes"
    assert "size" not in summary["events"][0]
    assert len(encode_summary(summary)) <= MAX_SUMMARY_BYTES


def test_multiple_failed_fd_paths_are_ambiguous(tmp_path):
    trace = _trace(f"{tmp_path}/OUTCAR") + _trace(f"{tmp_path}/vasprun.xml")
    summary = _parse(trace, stage_dir=tmp_path, pid_to_rank=_mapping())
    assert summary["status"] == "offender_unconfirmed"
    assert summary["trace_parse_ambiguous"]
    assert {row["path"] for row in summary["events"]} == {"OUTCAR", "vasprun.xml"}


def test_unresolved_second_failed_fd_prevents_false_confirmation(tmp_path):
    trace = _trace(f"{tmp_path}/OUTCAR") + _trace("/etc/unknown-offender")
    summary = _parse(trace, stage_dir=tmp_path, pid_to_rank=_mapping())
    assert summary["status"] == "offender_unconfirmed"
    assert summary["trace_parse_ambiguous"]


def test_trace_without_complete_rank_mapping_is_unconfirmed(tmp_path):
    summary = _parse(_trace(), stage_dir=tmp_path, pid_to_rank={1001: 0})
    assert summary["status"] == "offender_unconfirmed"
    assert summary["rank_mapping"] == "incomplete_or_invalid"
    assert summary["events"][0]["pid"] == 1001


def test_truncated_and_overlong_trace_fail_closed(tmp_path):
    truncated = _parse(_trace(), stage_dir=tmp_path, pid_to_rank=_mapping(), truncated=True)
    overlong = _parse(
        ("1001 1793590000.0 " + "x" * 17000 + "\n" + _trace()),
        stage_dir=tmp_path,
        pid_to_rank=_mapping(),
    )
    assert truncated["status"] == "offender_unconfirmed"
    assert truncated["trace_truncated"]
    assert overlong["status"] == "offender_unconfirmed"
    assert overlong["trace_overlong_line"]
    too_large = _parse(b"x" * (MAX_RAW_BYTES + 1), stage_dir=tmp_path, pid_to_rank=_mapping())
    assert too_large["status"] == "offender_unconfirmed"
    assert too_large["trace_truncated"]


def test_incomplete_final_line_is_not_parsed(tmp_path):
    partial = f'1001 1793590001.0 write(9<{tmp_path}/SECOND>, ""..., 1) = -1 EFBIG'
    summary = _parse(_trace(f"{tmp_path}/OUTCAR") + partial,
                          stage_dir=tmp_path, pid_to_rank=_mapping())
    assert summary["status"] == "offender_unconfirmed"
    assert summary["trace_truncated"]
    assert summary["trace_efbig_observed"] == 1
    assert [row["path"] for row in summary["events"]] == ["OUTCAR"]


def test_outside_path_is_not_exposed_or_confirmed(tmp_path):
    summary = _parse(_trace("/etc/shadow"), stage_dir=tmp_path, pid_to_rank=_mapping())
    assert summary["status"] == "offender_unconfirmed"
    assert summary["events"][0]["path"] is None
    assert summary["events"][0]["path_state"] == "outside_allowlist"
    assert "/etc/shadow" not in encode_summary(summary).decode()


def test_stage_and_sibling_task_root_paths_are_scoped_and_versioned(tmp_path):
    stage = tmp_path / "stage"
    stage.mkdir(mode=0o700)
    sibling = tmp_path / "sibling"
    sibling.mkdir()
    (stage / "OUTCAR").write_text("current stage leaf")
    (sibling / "result.dat").write_text("task sibling leaf")

    in_stage = _parse(
        _trace(str(stage / "OUTCAR")), stage_dir=stage, task_root=tmp_path,
        pid_to_rank=_mapping(),
    )
    in_sibling = _parse(
        _trace(str(sibling / "result.dat")), stage_dir=stage, task_root=tmp_path,
        pid_to_rank=_mapping(),
    )

    assert in_stage["status"] == in_sibling["status"] == "failed_fd_path_confirmed"
    assert in_stage["schema"] == "ion-csp-failed-write-trace-v2"
    assert in_stage["compatibility"] == "v1-summary-fields-preserved; path-and-confirmation-semantics-v2"
    assert in_stage["trace_efbig_observed"] == 1
    assert in_stage["events"][0]["path"] == "OUTCAR"
    assert in_stage["events"][0]["path_scope"] == "stage"
    assert in_stage["events"][0]["leaf_state"] == "present_regular"
    assert in_sibling["events"][0]["path"] == "sibling/result.dat"
    assert in_sibling["events"][0]["path_scope"] == "task_root"
    assert in_sibling["events"][0]["path_state"] == "task_relative"


def test_task_root_can_come_from_environment_but_missing_root_fails_closed(tmp_path, monkeypatch):
    import ion_CSP.failed_write_trace as trace_module

    monkeypatch.setenv(trace_module.TASK_ROOT_ENV, str(tmp_path))
    from_environment = parse_trace(_trace(str(tmp_path / "OUTCAR")), stage_dir=tmp_path,
                                   pid_to_rank=_mapping())
    assert from_environment["status"] == "failed_fd_path_confirmed"

    monkeypatch.delenv(trace_module.TASK_ROOT_ENV)
    unavailable = parse_trace(_trace(str(tmp_path / "OUTCAR")), stage_dir=tmp_path,
                              pid_to_rank=_mapping())
    assert unavailable["status"] == "offender_unconfirmed"
    assert unavailable["events"][0]["path"] is None
    assert unavailable["events"][0]["path_state"] == "resolution_unavailable"


@pytest.mark.parametrize(
    ("annotation", "expected_state"),
    (("OUTCAR", "relative_annotation"), ("../OUTCAR", "relative_escape"),
     ("/unrelated/../OUTCAR", "relative_escape")),
)
def test_relative_and_dotdot_annotations_never_resolve(tmp_path, annotation, expected_state):
    summary = _parse(_trace(annotation), stage_dir=tmp_path, pid_to_rank=_mapping())
    assert summary["status"] == "offender_unconfirmed"
    assert summary["events"][0]["path"] is None
    assert summary["events"][0]["path_state"] == expected_state


def test_missing_symlink_and_replaced_parents_fail_closed(tmp_path, monkeypatch):
    import ion_CSP.failed_write_trace as trace_module

    task_root = tmp_path / "task"
    task_root.mkdir(mode=0o700)
    outside = tmp_path / "outside-parent-sentinel"
    outside.mkdir(exist_ok=True)
    (outside / "secret.dat").write_text("not diagnostic output")
    symlink_parent = task_root / "symlink-parent"
    symlink_parent.symlink_to(outside, target_is_directory=True)
    missing = _parse(_trace(str(task_root / "missing" / "secret.dat")),
                     stage_dir=task_root, task_root=task_root, pid_to_rank=_mapping())
    symlinked = _parse(_trace(str(symlink_parent / "secret.dat")),
                       stage_dir=task_root, task_root=task_root, pid_to_rank=_mapping())
    assert missing["events"][0]["path"] is None
    assert missing["events"][0]["path_state"] == "resolution_unavailable"
    assert symlinked["events"][0]["path"] is None
    assert symlinked["events"][0]["path_state"] == "resolution_unavailable"

    parent = task_root / "replace-me"
    parent.mkdir()
    (parent / "OUTCAR").write_text("target")
    original = trace_module._PathScope._verify_candidate_chain
    changed = False

    def replace_parent(scope, chain):
        nonlocal changed
        if not changed:
            parent.rename(task_root / "moved-parent")
            parent.symlink_to(outside, target_is_directory=True)
            changed = True
        return original(scope, chain)

    monkeypatch.setattr(trace_module._PathScope, "_verify_candidate_chain", replace_parent)
    replaced = _parse(_trace(str(parent / "OUTCAR")), stage_dir=task_root,
                      task_root=task_root, pid_to_rank=_mapping())
    assert replaced["status"] == "offender_unconfirmed"
    assert replaced["events"][0]["path"] is None
    assert replaced["events"][0]["path_state"] == "identity_changed"
    assert "outside-parent-sentinel" not in encode_summary(replaced).decode()


def test_symlink_leaf_is_rejected_but_missing_or_deleted_leaf_is_observed(tmp_path):
    task_root = tmp_path / "task"
    task_root.mkdir(mode=0o700)
    external = tmp_path / "external-leaf-sentinel"
    external.write_text("private")
    link = task_root / "OUTCAR-link"
    link.symlink_to(external)
    symlink_leaf = _parse(_trace(str(link)), stage_dir=task_root, task_root=task_root,
                          pid_to_rank=_mapping())
    missing_leaf = _parse(_trace(str(task_root / "deleted-leaf")), stage_dir=task_root,
                          task_root=task_root, pid_to_rank=_mapping())
    deleted_leaf = _parse(_trace(str(task_root / "deleted-marked (deleted)")),
                          stage_dir=task_root, task_root=task_root, pid_to_rank=_mapping())

    assert symlink_leaf["events"][0]["path"] is None
    assert symlink_leaf["events"][0]["path_state"] == "resolution_unavailable"
    assert missing_leaf["events"][0]["path"] == "deleted-leaf"
    assert missing_leaf["events"][0]["leaf_state"] == "unverified_or_deleted"
    assert deleted_leaf["events"][0]["path"] == "deleted-marked"
    assert deleted_leaf["events"][0]["leaf_state"] == "unverified_or_deleted"
    assert "external-leaf-sentinel" not in encode_summary(symlink_leaf).decode()


def test_ambiguous_delimiters_forged_deleted_suffix_and_bad_escapes_are_redacted(tmp_path):
    malformed = [
        _trace(f"{tmp_path}/name>outside-sentinel"),
        _trace(f"{tmp_path}/OUTCAR>(deleted) forged-suffix"),
        _trace(f"{tmp_path}/bad\\qescape"),
        _trace(f"{tmp_path}/bad\\xGGescape"),
    ]
    for trace in malformed:
        summary = _parse(trace, stage_dir=tmp_path, pid_to_rank=_mapping())
        assert summary["status"] == "offender_unconfirmed"
        assert summary["events"][0]["path"] is None
        serialized = encode_summary(summary).decode()
        assert "outside-sentinel" not in serialized
        assert "forged-suffix" not in serialized
        assert "bad" not in serialized


def test_recognized_strace_hex_escape_resolves_only_the_decoded_relative_name(tmp_path):
    target = tmp_path / "OUTCAR with space"
    target.write_text("leaf")
    escaped = str(target).replace(" ", "\\x20")
    summary = _parse(_trace(escaped), stage_dir=tmp_path, pid_to_rank=_mapping())
    assert summary["status"] == "failed_fd_path_confirmed"
    assert summary["events"][0]["path"] == "OUTCAR with space"


def test_replaced_stage_identity_invalidates_previously_resolved_path(tmp_path, monkeypatch):
    import ion_CSP.failed_write_trace as trace_module

    task_root = tmp_path / "task"
    task_root.mkdir(mode=0o700)
    stage = task_root / "stage"
    stage.mkdir(mode=0o700)
    (stage / "OUTCAR").write_text("leaf")
    outside = tmp_path / "replacement-target"
    outside.mkdir()
    real_resolve = trace_module._PathScope.resolve
    replaced = False

    def resolve_then_replace(scope, path, *, deleted=False):
        nonlocal replaced
        result = real_resolve(scope, path, deleted=deleted)
        if not replaced:
            stage.rename(task_root / "old-stage")
            stage.symlink_to(outside, target_is_directory=True)
            replaced = True
        return result

    monkeypatch.setattr(trace_module._PathScope, "resolve", resolve_then_replace)
    summary = _parse(_trace(str(task_root / "stage" / "OUTCAR")),
                     stage_dir=stage, task_root=task_root, pid_to_rank=_mapping())
    assert summary["status"] == "offender_unconfirmed"
    assert summary["events"][0]["path"] is None
    assert summary["events"][0]["path_state"] == "identity_changed"


def test_invalid_utf8_trace_line_is_ambiguous_and_not_serialized(tmp_path):
    private = b"private-invalid-utf8-sentinel\xff"
    trace = (
        b"1001 1793590000.001 write(6<" + str(tmp_path).encode() + b"/"
        + private + b">, \"\"..., 1) = -1 EFBIG (failure)\n"
        + b"1001 1793590000.002 --- SIGXFSZ {si_signo=SIGXFSZ} ---\n"
    )
    summary = _parse(trace, stage_dir=tmp_path, pid_to_rank=_mapping())
    assert summary["status"] == "offender_unconfirmed"
    assert summary["trace_parse_ambiguous"]
    assert private[:-1].decode() not in encode_summary(summary).decode()


def test_duplicate_efbig_and_fd_reuse_are_never_confirmed(tmp_path):
    duplicate = _parse(_trace(str(tmp_path / "OUTCAR")) * 2,
                       stage_dir=tmp_path, pid_to_rank=_mapping())
    reused = _parse(
        _trace(str(tmp_path / "OUTCAR")) + _trace(str(tmp_path / "SECOND")),
        stage_dir=tmp_path, pid_to_rank=_mapping(),
    )
    assert duplicate["trace_efbig_observed"] == 2
    assert duplicate["status"] == "offender_unconfirmed"
    assert duplicate["trace_parse_ambiguous"]
    assert reused["trace_efbig_observed"] == 2
    assert reused["status"] == "offender_unconfirmed"
    assert {event["fd"] for event in reused["events"]} == {6}
    assert {event["path"] for event in reused["events"]} == {"OUTCAR", "SECOND"}


def test_sigxfsz_before_efbig_does_not_confirm(tmp_path):
    trace = (
        "1001 1793590000.001 --- SIGXFSZ {si_signo=SIGXFSZ} ---\n"
        + _failed_write(str(tmp_path / "OUTCAR"), "EFBIG", pid=1001,
                        timestamp="1793590000.002")
    )
    summary = _parse(trace, stage_dir=tmp_path, pid_to_rank=_mapping())
    assert summary["status"] == "offender_unconfirmed"
    assert summary["events"][0]["sigxfsz_seen"] is False


def test_environment_and_exception_output_never_echo_untrusted_path(tmp_path, monkeypatch, capsys):
    secret = "/host/private/task/sentinel-raw-path"
    summary = _parse(_trace(secret), stage_dir=tmp_path, pid_to_rank=_mapping())
    serialized = encode_summary(summary).decode()
    assert secret not in serialized
    assert "sentinel-raw-path" not in serialized

    fake_strace = tmp_path / "strace"
    fake_strace.write_bytes(b"offline hash fixture")
    monkeypatch.setattr("ion_CSP.failed_write_trace.STRACE", str(fake_strace))
    monkeypatch.setenv("ION_CSP_STRACE_SHA256", hashlib.sha256(fake_strace.read_bytes()).hexdigest())
    monkeypatch.setenv("ION_CSP_CAPTURE_VASP_DIAGNOSTICS", "1")
    monkeypatch.setenv("ION_CSP_CAPTURE_FAILED_WRITE_TRACE", "1")
    monkeypatch.setenv("ION_CSP_VASP_MAX_ATTEMPTS", "1")
    monkeypatch.setenv("ION_CSP_FAILED_WRITE_TASK_ROOT", str(tmp_path))
    monkeypatch.setattr(
        "ion_CSP.failed_write_trace.supervise",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(ValueError(secret)),
    )
    assert main(["run", "--token", secrets.token_hex(16), "--ranks", "4"]) == 125
    captured = capsys.readouterr()
    assert secret not in captured.out + captured.err
    assert "sentinel-raw-path" not in captured.out + captured.err


def test_rank_pid_mapping_reads_only_exact_private_empty_records(tmp_path):
    token = secrets.token_hex(16)
    rank_dir = tmp_path / RANK_DIRECTORY
    rank_dir.mkdir(mode=0o700)
    os.chmod(rank_dir, 0o700)
    for rank, pid in enumerate((101, 102, 103, 104)):
        name = f"r-{token}-{rank}-p{pid}-2147483648-2147483648-{secrets.token_hex(16)}.rec"
        (rank_dir / name).touch(mode=0o600)
    mapping, state = rank_pid_mapping(tmp_path, token)
    assert state == "complete"
    assert mapping == {101: 0, 102: 1, 103: 2, 104: 3}
    assert all(item.stat().st_size == 0 for item in rank_dir.iterdir())


def test_rank_pid_mapping_rejects_duplicate_pid_or_rank(tmp_path):
    token = secrets.token_hex(16)
    rank_dir = tmp_path / RANK_DIRECTORY
    rank_dir.mkdir(mode=0o700)
    os.chmod(rank_dir, 0o700)
    for rank, pid in ((0, 101), (1, 101), (2, 103), (3, 104)):
        name = f"r-{token}-{rank}-p{pid}-1-1-{secrets.token_hex(16)}.rec"
        (rank_dir / name).touch(mode=0o600)
    mapping, state = rank_pid_mapping(tmp_path, token)
    assert mapping == {}
    assert state == "ambiguous_rank_mapping"


def test_summary_never_serializes_raw_trace_or_exceeds_limit(tmp_path):
    summary = _parse(_trace(f"{tmp_path}/OUTCAR"), stage_dir=tmp_path, pid_to_rank=_mapping())
    serialized = encode_summary(summary)
    assert len(serialized) <= MAX_SUMMARY_BYTES
    assert b"File size limit exceeded" not in serialized
    assert b'"path":"OUTCAR"' in serialized


def test_unrelated_failures_do_not_evict_later_efbig_target(tmp_path):
    noise = "".join(
        _failed_write(f"/scratch/noise-{index}", ("ENOSPC", "EIO", "EDQUOT")[index % 3],
                      timestamp=f"1793590000.{index:03d}")
        for index in range(160)
    )
    summary = _parse(noise + _trace(f"{tmp_path}/OUTCAR"),
                          stage_dir=tmp_path, pid_to_rank=_mapping())
    assert summary["status"] == "failed_fd_path_confirmed"
    assert summary["events"][0]["path"] == "OUTCAR"
    assert summary["trace_failed_writes_observed"] == 161
    assert summary["trace_efbig_observed"] == 1
    assert summary["trace_sigxfsz_observed"] == 1
    assert summary["trace_events_observed"] == 2
    assert summary["trace_events_retained"] == 2
    assert summary["event_count"] == 2
    assert summary["trace_events_omitted"] is False
    assert summary["trace_events_omitted_count"] == 0
    assert summary["trace_events_deduplicated"] == 0


def test_repeated_candidates_are_deduplicated_and_competing_target_is_visible(tmp_path):
    trace = _trace(f"{tmp_path}/OUTCAR") * 64 + _trace(f"{tmp_path}/OTHER")
    summary = _parse(trace, stage_dir=tmp_path, pid_to_rank=_mapping())
    assert summary["status"] == "offender_unconfirmed"
    assert summary["trace_parse_ambiguous"]
    assert summary["trace_failed_writes_observed"] == 65
    assert summary["trace_efbig_observed"] == 65
    assert summary["trace_sigxfsz_observed"] == 65
    assert summary["trace_events_observed"] == 130
    assert summary["trace_events_retained"] == 3
    assert summary["event_count"] == 3
    assert summary["trace_events_omitted"] is False
    assert summary["trace_events_omitted_count"] == 0
    assert summary["trace_events_deduplicated"] == 127
    assert {row["path"] for row in summary["events"]} == {"OUTCAR", "OTHER"}
    assert len(encode_summary(summary)) <= MAX_SUMMARY_BYTES


def test_relevant_candidate_overflow_is_counted_and_fails_closed(tmp_path, monkeypatch):
    import ion_CSP.failed_write_trace as trace_module

    monkeypatch.setattr(trace_module, "MAX_EVENTS", 2)
    trace = "".join(
        _trace(f"{tmp_path}/candidate-{index}.bin")
        for index in range(3)
    )
    summary = _parse(trace, stage_dir=tmp_path, pid_to_rank=_mapping())
    assert summary["status"] == "offender_unconfirmed"
    assert summary["trace_events_overflow"]
    assert summary["trace_parse_ambiguous"]
    assert len(summary["events"]) == 2
    assert summary["trace_events_observed"] == 6
    assert summary["trace_events_retained"] == 3
    assert summary["event_count"] == 3
    assert summary["trace_events_omitted"] is True
    assert summary["trace_events_omitted_count"] == 1
    assert summary["trace_events_deduplicated"] == 2
    assert summary["trace_events_observed"] == (
        summary["trace_events_retained"]
        + summary["trace_events_omitted_count"]
        + summary["trace_events_deduplicated"]
    )


def test_summary_cap_drops_only_bounded_evidence_and_updates_counts(tmp_path):
    paths = [tmp_path / ("p" + str(index) + "x" * 220) for index in range(96)]
    trace = "".join(_trace(str(path)) for path in paths)
    summary = _parse(trace, stage_dir=tmp_path, pid_to_rank=_mapping())
    serialized = encode_summary(summary)
    assert len(serialized) <= MAX_SUMMARY_BYTES
    assert summary["status"] == "offender_unconfirmed"
    assert summary["summary_truncated"]
    assert summary["trace_events_overflow"]
    assert 0 < len(summary["events"]) < len(paths)
    assert summary["trace_events_retained"] == len(summary["events"]) + len(summary["signal_pids"])
    assert summary["event_count"] == summary["trace_events_retained"]
    assert summary["trace_events_omitted"] is True
    assert summary["trace_events_omitted_count"] == len(paths) - len(summary["events"])
    assert summary["trace_events_observed"] == (
        summary["trace_events_retained"]
        + summary["trace_events_omitted_count"]
        + summary["trace_events_deduplicated"]
    )


def test_huge_numeric_pid_is_ambiguous_not_a_parser_exception(tmp_path):
    trace = "9" * 5000 + " 1793590000.0 write(6</tmp/OUTCAR>, \"\"..., 1) = -1 EFBIG\n"
    summary = _parse(trace + _trace(f"{tmp_path}/OUTCAR"), stage_dir=tmp_path,
                          pid_to_rank=_mapping())
    assert summary["status"] == "offender_unconfirmed"
    assert summary["trace_parse_ambiguous"]


def test_path_input_rejects_symlink_and_fifo_without_reading(tmp_path):
    target = tmp_path / "target"
    target.write_bytes(_trace(f"{tmp_path}/OUTCAR").encode())
    target.chmod(0o600)
    link = tmp_path / "trace-link"
    link.symlink_to(target)
    fifo = tmp_path / "trace-fifo"
    os.mkfifo(fifo, 0o600)
    for path in (link, fifo):
        result = _parse(path, stage_dir=tmp_path, pid_to_rank=_mapping())
        assert result["status"] == "offender_unconfirmed"
        assert result["trace_truncated"]


def test_real_strace_deleted_path_syntax_and_size_state(tmp_path):
    summary = _parse(_trace(f"{tmp_path}/OUTCAR>(deleted)").replace(">(deleted)>", ">(deleted)"),
                          stage_dir=tmp_path, pid_to_rank=_mapping())
    assert summary["status"] == "failed_fd_path_confirmed"
    assert summary["events"][0]["path"] == "OUTCAR"
    assert summary["events"][0]["leaf_state"] == "unverified_or_deleted"
    assert summary["events"][0]["size_state"] == "size_unavailable"


def test_supervisor_traces_local_fake_writer_without_vasp(tmp_path):
    stage = tmp_path / "stage"
    stage.mkdir(mode=0o700)
    code = (
        "import os,resource,signal,time; "
        "resource.setrlimit(resource.RLIMIT_FSIZE,(1024,1024)); "
        "signal.signal(signal.SIGXFSZ,signal.SIG_IGN); "
        "fd=os.open('target.bin',os.O_CREAT|os.O_WRONLY,0o600); "
        "os.write(fd,b'x'*1024); time.sleep(.4); "
        "\ntry: os.write(fd,b'x')\nexcept OSError: pass\n"
    )
    summary = supervise([sys.executable, "-c", code], stage_dir=stage, task_root=stage,
                        token=secrets.token_hex(16))
    # Some interpreter/ptrace combinations allow the inode witness and some
    # deny it. Both must preserve the truthful provenance flag.
    assert summary["trace_identity_unwitnessed"] is (not summary["trace_fd_witnessed"])
    assert not summary["trace_truncated"]
    assert not summary["trace_path_changed"]
    assert not summary["trace_overflow"]
    assert summary["raw_trace_cleanup_required"]
    assert summary["status"] == "offender_unconfirmed"  # no four-rank VASP mapping
    assert summary["events"][0]["path"] == "target.bin"
    assert (stage / "ION_CSP_VASP_FAILED_WRITE_TRACE.json").is_file()
    assert (stage / ".ion_csp_failed_write.strace").is_file()


def test_fixed_cli_denies_missing_hash_and_never_calls_mpirun(monkeypatch):
    monkeypatch.setenv("ION_CSP_CAPTURE_VASP_DIAGNOSTICS", "1")
    monkeypatch.setenv("ION_CSP_CAPTURE_FAILED_WRITE_TRACE", "1")
    monkeypatch.setenv("ION_CSP_VASP_MAX_ATTEMPTS", "1")
    monkeypatch.delenv("ION_CSP_STRACE_SHA256", raising=False)
    monkeypatch.setattr("ion_CSP.failed_write_trace.supervise",
                        lambda *_args, **_kwargs: (_ for _ in ()).throw(AssertionError("launched")))
    assert main(["run", "--token", secrets.token_hex(16), "--ranks", "4"]) == 125


def test_missing_task_root_fails_preflight_before_any_child_launch(monkeypatch, tmp_path):
    fake_strace = tmp_path / "strace"
    fake_strace.write_bytes(b"offline hash fixture")
    monkeypatch.setattr("ion_CSP.failed_write_trace.STRACE", str(fake_strace))
    monkeypatch.setenv("ION_CSP_STRACE_SHA256", hashlib.sha256(fake_strace.read_bytes()).hexdigest())
    monkeypatch.setenv("ION_CSP_CAPTURE_VASP_DIAGNOSTICS", "1")
    monkeypatch.setenv("ION_CSP_CAPTURE_FAILED_WRITE_TRACE", "1")
    monkeypatch.setenv("ION_CSP_VASP_MAX_ATTEMPTS", "1")
    monkeypatch.delenv("ION_CSP_FAILED_WRITE_TASK_ROOT", raising=False)
    launched = []
    monkeypatch.setattr("ion_CSP.failed_write_trace.subprocess.Popen",
                        lambda *args, **kwargs: launched.append((args, kwargs)))

    assert main(["run", "--token", secrets.token_hex(16), "--ranks", "4"]) == 125
    assert launched == []


def test_fixed_cli_passes_only_reviewed_mpi_command(monkeypatch, tmp_path):
    fake_strace = tmp_path / "strace"
    fake_strace.write_bytes(b"offline fixed hash fixture")
    monkeypatch.setattr("ion_CSP.failed_write_trace.STRACE", str(fake_strace))
    monkeypatch.setenv("ION_CSP_STRACE_SHA256", hashlib.sha256(fake_strace.read_bytes()).hexdigest())
    monkeypatch.setenv("ION_CSP_CAPTURE_VASP_DIAGNOSTICS", "1")
    monkeypatch.setenv("ION_CSP_CAPTURE_FAILED_WRITE_TRACE", "1")
    monkeypatch.setenv("ION_CSP_VASP_MAX_ATTEMPTS", "1")
    monkeypatch.setenv("ION_CSP_FAILED_WRITE_TASK_ROOT", str(tmp_path))
    calls = []
    def fake_supervise(argv, *, stage_dir, task_root, token):
        calls.append((list(argv), stage_dir, task_root, token))
        return {"strace_returncode": 255}
    monkeypatch.setattr("ion_CSP.failed_write_trace.supervise", fake_supervise)
    token = secrets.token_hex(16)
    assert main(["run", "--token", token, "--ranks", "4"]) == 255
    assert calls == [(["mpirun", "-n", "4", "python", "-m",
                       "ion_CSP.vasp_launch_diagnostics", "exec"], ".", str(tmp_path), token)]


def test_supervisor_overflow_stops_fake_group(tmp_path, monkeypatch):
    stage = tmp_path / "overflow-stage"
    stage.mkdir(mode=0o700)
    monkeypatch.setattr("ion_CSP.failed_write_trace.MAX_RAW_BYTES", 1)
    code = (
        "import os,resource,signal,time; "
        "resource.setrlimit(resource.RLIMIT_FSIZE,(1024,1024)); "
        "signal.signal(signal.SIGXFSZ,signal.SIG_IGN); "
        "fd=os.open('target.bin',os.O_CREAT|os.O_WRONLY,0o600); "
        "os.write(fd,b'x'*1024); "
        "\ntry: os.write(fd,b'x')\nexcept OSError: pass\n"
        "time.sleep(30)\n"
    )
    summary = supervise([sys.executable, "-c", code], stage_dir=stage, task_root=stage,
                        token=secrets.token_hex(16), watch_interval=0.01)
    assert summary["trace_overflow"]
    assert summary["status"] == "offender_unconfirmed"
    assert summary["trace_truncated"]


def test_supervisor_poll_exception_terminates_fake_group(tmp_path, monkeypatch):
    stage = tmp_path / "cancel-stage"
    stage.mkdir(mode=0o700)
    started = []
    real_popen = subprocess.Popen
    def record_popen(*args, **kwargs):
        proc = real_popen(*args, **kwargs)
        started.append(proc)
        return proc
    from ion_CSP import failed_write_trace as trace_module
    real_identity = trace_module._raw_identity_ok
    def fail_after_child_ready(*args):
        if (stage / "ready").exists():
            raise RuntimeError("synthetic watchdog exception after child ready")
        return real_identity(*args)
    monkeypatch.setattr("ion_CSP.failed_write_trace.subprocess.Popen", record_popen)
    monkeypatch.setattr("ion_CSP.failed_write_trace._raw_identity_ok", fail_after_child_ready)
    child = ("import os,time; "
             "open('ready','w').write(str(os.getpid())); time.sleep(30)")
    with pytest.raises(RuntimeError, match="after child ready"):
        supervise([sys.executable, "-c", child], stage_dir=stage, task_root=stage,
                  token=secrets.token_hex(16), watch_interval=0.01)
    assert len(started) == 1 and started[0].poll() is not None
    assert (stage / "ready").exists()
    # A just-killed descendant may remain briefly as a zombie under PID 1;
    # require no *live* member of the private process group.
    for _ in range(20):
        result = subprocess.run(["ps", "-eo", "pgid=,stat="], capture_output=True,
                                text=True, check=True)
        live = [line for line in result.stdout.splitlines()
                if line.split() and line.split()[0] == str(started[0].pid)
                and not line.split()[1].startswith("Z")]
        if not live:
            break
        time.sleep(0.05)
    assert not live
