"""Bounded, opt-in local VASP failed-write tracing and evidence parsing.

The VASP shell wrappers invoke this module only when explicitly enabled in a
reviewed local profile. Raw strace output is private scratch and must be
removed by the scope-external worker after the task scope is empty.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import signal
import stat
import subprocess
import time
from pathlib import Path
from typing import Any, Sequence


STRACE = "/usr/bin/strace"
RAW_TRACE_NAME = ".ion_csp_failed_write.strace"
SUMMARY_NAME = "ION_CSP_VASP_FAILED_WRITE_TRACE.json"
RANK_DIRECTORY = ".ion_csp_vasp_limit_ranks"
MAX_RAW_BYTES = 8 * 1024 * 1024  # hard parser cap; soft supervisor polling threshold
WATCH_INTERVAL_SECONDS = 0.1
MAX_SUMMARY_BYTES = 16 * 1024
MAX_TRACE_LINE_BYTES = 16 * 1024
MAX_EVENTS = 128
MAX_RANK_SCAN = 128
MAX_PATH_CHARS = 1024
TASK_ROOT_ENV = "ION_CSP_FAILED_WRITE_TASK_ROOT"
TRACE_SCHEMA = "ion-csp-failed-write-trace-v2"
_TOKEN_RE = re.compile(r"^[0-9a-f]{32}$")
_RANK_RE = re.compile(
    r"^r-([0-9a-f]{32})-(0|[1-3])-p([1-9][0-9]{0,9})-"
    r"(inf|unknown|[0-9]{1,32})-(inf|unknown|[0-9]{1,32})-"
    r"([0-9a-f]{32})\.rec$"
)
_PREFIX_RE = re.compile(
    r"^(?:(?P<pid>[1-9][0-9]{0,9})\s+)?"
    r"(?P<time>[0-9]{1,12}(?:\.[0-9]{1,9})?)\s+(?P<body>.*)$"
)
_SYS_RE = re.compile(r"^(?P<name>[a-z][a-z0-9_]*)\((?P<args>.*)\)\s+=\s+(?P<result>.*)$")
_ERRNO_RE = re.compile(r"^-1\s+(?P<errno>[A-Z0-9]+)(?:\s|$)")
_TARGET_SYSCALLS = frozenset(
    {"write", "writev", "pwrite64", "pwritev", "pwritev2", "ftruncate", "truncate", "fallocate"}
)


def _strict_path_text(value: os.PathLike[str] | str) -> str | None:
    try:
        text = os.fspath(value)
        if not isinstance(text, str):
            return None
        text.encode("utf-8", "strict")
    except (TypeError, ValueError, UnicodeError):
        return None
    if not text or len(text) > MAX_PATH_CHARS or any(ord(ch) < 32 or ord(ch) == 127 for ch in text):
        return None
    return text


def _absolute_components(path: str) -> tuple[str, ...] | None:
    if not path.startswith("/") or path.startswith("//"):
        return None
    if not path or path == "/":
        return None
    components = path[1:].split("/")
    if any(component in {"", ".", ".."} for component in components):
        return None
    return tuple(components)


def _same_directory(left: os.stat_result, right: os.stat_result) -> bool:
    return (
        stat.S_ISDIR(left.st_mode)
        and stat.S_ISDIR(right.st_mode)
        and (left.st_dev, left.st_ino) == (right.st_dev, right.st_ino)
    )


class _PathScope:
    """Identity-anchored task and stage directory handles for FD path checks."""

    def __init__(
        self,
        task_root: os.PathLike[str] | str | None,
        stage_dir: os.PathLike[str] | str,
    ) -> None:
        self.root_path: str | None = None
        self.stage_path: str | None = None
        self.root_components: tuple[str, ...] = ()
        self.stage_components: tuple[str, ...] = ()
        self.root_fd: int | None = None
        self.stage_chain: list[tuple[int, str, int, os.stat_result]] = []
        self.stage_fd: int | None = None
        self.valid = False
        self.state = "resolution_unavailable"
        self._closed = False
        self._initialize(task_root, stage_dir)

    def _walk(
        self, components: Sequence[str], *, keep: bool = False
    ) -> tuple[list[tuple[int, str, int, os.stat_result]] | None, str | None]:
        if self.root_fd is None:
            return None, "resolution_unavailable"
        chain: list[tuple[int, str, int, os.stat_result]] = []
        parent_fd = self.root_fd
        flags = os.O_RDONLY | os.O_DIRECTORY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_CLOEXEC", 0)
        for component in components:
            try:
                child_fd = os.open(component, flags, dir_fd=parent_fd)
            except OSError:
                self._close_chain(chain)
                return None, "resolution_unavailable"
            try:
                child_stat = os.fstat(child_fd)
                named_stat = os.stat(component, dir_fd=parent_fd, follow_symlinks=False)
            except OSError:
                os.close(child_fd)
                self._close_chain(chain)
                return None, "identity_changed"
            if not _same_directory(child_stat, named_stat):
                os.close(child_fd)
                self._close_chain(chain)
                return None, "identity_changed"
            chain.append((parent_fd, component, child_fd, child_stat))
            parent_fd = child_fd
        if not keep:
            return chain, None
        return chain, None

    @staticmethod
    def _close_chain(chain: Sequence[tuple[int, str, int, os.stat_result]]) -> None:
        for _parent_fd, _component, child_fd, _expected in reversed(chain):
            try:
                os.close(child_fd)
            except OSError:
                pass

    def _verify_chain(
        self, chain: Sequence[tuple[int, str, int, os.stat_result]]
    ) -> bool:
        try:
            for parent_fd, component, child_fd, expected in chain:
                opened = os.fstat(child_fd)
                named = os.stat(component, dir_fd=parent_fd, follow_symlinks=False)
                if not _same_directory(opened, expected) or not _same_directory(named, expected):
                    return False
        except OSError:
            return False
        return True

    def _verify_root(self) -> bool:
        if self.root_fd is None or self.root_path is None:
            return False
        try:
            opened = os.fstat(self.root_fd)
            named = os.lstat(self.root_path)
        except OSError:
            return False
        return (
            _same_directory(opened, named)
            and opened.st_uid == os.geteuid()
            and named.st_uid == os.geteuid()
            and not opened.st_mode & 0o077
            and not named.st_mode & 0o077
        )

    def _verify_stage(self) -> bool:
        if self.stage_path is None or self.stage_fd is None:
            return False
        if not self._verify_chain(self.stage_chain):
            return False
        try:
            opened = os.fstat(self.stage_fd)
            named = os.lstat(self.stage_path)
        except OSError:
            return False
        return (
            _same_directory(opened, named)
            and opened.st_uid == os.geteuid()
            and named.st_uid == os.geteuid()
            and not opened.st_mode & 0o077
            and not named.st_mode & 0o077
        )

    def _initialize(
        self,
        task_root: os.PathLike[str] | str | None,
        stage_dir: os.PathLike[str] | str,
    ) -> None:
        if task_root is None:
            task_root = os.environ.get(TASK_ROOT_ENV)
        root_text = _strict_path_text(task_root) if task_root is not None else None
        stage_text = _strict_path_text(stage_dir)
        if root_text is None or stage_text is None:
            return
        if not root_text.startswith("/") or root_text.startswith("//"):
            return
        root_text = root_text.rstrip("/")
        root_components = _absolute_components(root_text)
        if root_components is None:
            return
        try:
            stage_abs = os.path.abspath(stage_text)
        except (OSError, ValueError):
            return
        stage_components = _absolute_components(stage_abs)
        if stage_components is None or stage_components[: len(root_components)] != root_components:
            return
        root_path = "/" + "/".join(root_components)
        flags = os.O_RDONLY | os.O_DIRECTORY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_CLOEXEC", 0)
        root_fd: int | None = None
        try:
            before = os.lstat(root_path)
            if (not stat.S_ISDIR(before.st_mode) or before.st_uid != os.geteuid()
                    or before.st_mode & 0o077):
                return
            root_fd = os.open(root_path, flags)
            opened = os.fstat(root_fd)
            if not _same_directory(opened, before):
                os.close(root_fd)
                root_fd = None
                self.state = "identity_changed"
                return
        except OSError:
            if root_fd is not None:
                os.close(root_fd)
            return

        self.root_path = root_path
        self.stage_path = stage_abs
        self.root_components = root_components
        self.stage_components = stage_components[len(root_components):]
        self.root_fd = root_fd
        self.state = "resolution_unavailable"
        chain, state = self._walk(self.stage_components, keep=True)
        if chain is None:
            if state == "identity_changed":
                self.state = state
            return
        self.stage_chain = chain
        self.stage_fd = chain[-1][2] if chain else root_fd
        if not self._verify_root() or not self._verify_stage():
            self.state = "identity_changed"
            return
        self.valid = True
        self.state = "verified"

    def verify(self) -> bool:
        if not self.valid or self.state != "verified":
            return False
        if not self._verify_root() or not self._verify_stage():
            self.valid = False
            self.state = "identity_changed"
            return False
        return True

    def _verify_candidate_chain(
        self, chain: Sequence[tuple[int, str, int, os.stat_result]]
    ) -> bool:
        if not self.verify() or not self._verify_chain(chain):
            self.valid = False
            self.state = "identity_changed"
            return False
        return True

    def resolve(self, path: str | None, *, deleted: bool = False) -> tuple[str | None, str, str | None, str]:
        if not self.valid:
            return None, self.state, None, "unverified_or_deleted"
        if not self.verify():
            return None, "identity_changed", None, "unverified_or_deleted"
        if path is None:
            return None, "resolution_unavailable", None, "unverified_or_deleted"
        if len(path) > MAX_PATH_CHARS:
            return None, "resolution_unavailable", None, "unverified_or_deleted"
        try:
            path.encode("utf-8", "strict")
        except UnicodeError:
            return None, "resolution_unavailable", None, "unverified_or_deleted"
        if any(ord(ch) < 32 or ord(ch) == 127 for ch in path):
            return None, "resolution_unavailable", None, "unverified_or_deleted"
        if not path.startswith("/"):
            components = path.split("/")
            state = "relative_escape" if ".." in components else "relative_annotation"
            return None, state, None, "unverified_or_deleted"
        if path.startswith("//"):
            return None, "resolution_unavailable", None, "unverified_or_deleted"
        components = path[1:].split("/")
        if ".." in components:
            return None, "relative_escape", None, "unverified_or_deleted"
        if any(component in {"", "."} for component in components):
            return None, "resolution_unavailable", None, "unverified_or_deleted"
        if tuple(components[: len(self.root_components)]) != self.root_components:
            return None, "outside_allowlist", None, "unverified_or_deleted"
        relative = tuple(components[len(self.root_components):])
        if not relative:
            return None, "resolution_unavailable", None, "unverified_or_deleted"
        in_stage = (
            len(relative) > len(self.stage_components)
            and relative[: len(self.stage_components)] == self.stage_components
        )
        if in_stage:
            output_components = relative[len(self.stage_components):]
            scope = "stage"
        else:
            output_components = relative
            scope = "task_root"
        if not output_components or any(component in {"", ".", ".."} for component in output_components):
            return None, "resolution_unavailable", None, "unverified_or_deleted"

        parent_components = relative[:-1]
        chain, state = self._walk(parent_components)
        if chain is None:
            if state == "identity_changed":
                self.valid = False
                self.state = "identity_changed"
            return None, state or "resolution_unavailable", None, "unverified_or_deleted"
        leaf_name = relative[-1]
        leaf_state = "unverified_or_deleted"
        result_state = "stage_relative" if scope == "stage" else "task_relative"
        try:
            if not self._verify_candidate_chain(chain):
                return None, "identity_changed", None, leaf_state
            parent_fd = chain[-1][2] if chain else self.root_fd
            if parent_fd is None:
                return None, "resolution_unavailable", None, leaf_state
            try:
                leaf_stat = os.stat(leaf_name, dir_fd=parent_fd, follow_symlinks=False)
            except FileNotFoundError:
                leaf_stat = None
            except OSError:
                return None, "resolution_unavailable", None, leaf_state
            if leaf_stat is not None:
                if stat.S_ISLNK(leaf_stat.st_mode) or not stat.S_ISREG(leaf_stat.st_mode):
                    return None, "resolution_unavailable", None, leaf_state
                if not deleted:
                    # O_PATH witnesses inode identity without opening a
                    # substituted device/FIFO for I/O or reading content.
                    flags = os.O_PATH | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_CLOEXEC", 0)
                    try:
                        leaf_fd = os.open(leaf_name, flags, dir_fd=parent_fd)
                    except PermissionError:
                        leaf_fd = None
                    except FileNotFoundError:
                        leaf_fd = None
                    except OSError:
                        return None, "identity_changed", None, leaf_state
                    if leaf_fd is not None:
                        try:
                            opened_leaf = os.fstat(leaf_fd)
                        finally:
                            os.close(leaf_fd)
                        if not stat.S_ISREG(opened_leaf.st_mode) or (
                            opened_leaf.st_dev, opened_leaf.st_ino
                        ) != (leaf_stat.st_dev, leaf_stat.st_ino):
                            return None, "identity_changed", None, leaf_state
                        leaf_state = "present_regular"
            if not self._verify_candidate_chain(chain):
                return None, "identity_changed", None, "unverified_or_deleted"
        finally:
            self._close_chain(chain)
        return "/".join(output_components), result_state, scope, leaf_state

    def close(self) -> None:
        if self._closed:
            return
        self._close_chain(self.stage_chain)
        if self.root_fd is not None:
            try:
                os.close(self.root_fd)
            except OSError:
                pass
        self._closed = True


def _decode_strace_path(raw: str) -> str | None:
    """Decode only recognized C-style strace escapes into strict UTF-8 text."""
    output = bytearray()
    simple_escapes = {
        "a": 0x07, "b": 0x08, "f": 0x0C, "n": 0x0A,
        "r": 0x0D, "t": 0x09, "v": 0x0B,
        "\\": 0x5C, '"': 0x22, "'": 0x27,
    }
    index = 0
    try:
        while index < len(raw):
            char = raw[index]
            if char != "\\":
                output.extend(char.encode("utf-8", "strict"))
                index += 1
                continue
            index += 1
            if index >= len(raw):
                return None
            escape = raw[index]
            if escape in simple_escapes:
                output.append(simple_escapes[escape])
                index += 1
                continue
            if escape == "x" and index + 2 < len(raw) and re.fullmatch(r"[0-9a-fA-F]{2}", raw[index + 1:index + 3]):
                output.append(int(raw[index + 1:index + 3], 16))
                index += 3
                continue
            octal = re.match(r"[0-7]{3}", raw[index:index + 3])
            if octal:
                value = int(octal.group(0), 8)
                if value > 0xFF:
                    return None
                output.append(value)
                index += 3
                continue
            return None
        decoded = output.decode("utf-8", "strict")
    except (UnicodeError, ValueError):
        return None
    if any(ord(ch) < 32 or ord(ch) == 127 for ch in decoded):
        return None
    return decoded


def _first_fd_path(args: str) -> tuple[int | None, str | None, bool, str]:
    """Parse one complete absolute-capable strace -y descriptor annotation."""
    match = re.match(r"\s*(?P<fd>[0-9]{1,10})<", args)
    if not match:
        return None, None, False, "fd_path_unavailable"
    end = args.find(">", match.end())
    if end < 0:
        return None, None, False, "resolution_unavailable"
    raw = args[match.end():end]
    if "<" in raw or "\\x00" in raw:
        return None, None, False, "resolution_unavailable"
    tail = args[end + 1:]
    suffix_deleted = tail.startswith("(deleted)")
    if suffix_deleted:
        tail = tail[len("(deleted)"):]
    if tail and tail[0] not in {",", ")"}:
        return None, None, False, "resolution_unavailable"
    if "(deleted)" in tail or (suffix_deleted and raw.endswith(" (deleted)")):
        return None, None, False, "resolution_unavailable"
    deleted = suffix_deleted or raw.endswith(" (deleted)")
    if raw.endswith(" (deleted)"):
        raw = raw[:-len(" (deleted)")]
    decoded = _decode_strace_path(raw)
    if decoded is None:
        return None, None, False, "resolution_unavailable"
    return int(match.group("fd")), decoded, deleted, "observed"


def rank_pid_mapping(stage_dir: os.PathLike[str] | str, token: str) -> tuple[dict[int, int], str]:
    """Read exact new-format, empty rank records without consuming them."""
    if not _TOKEN_RE.fullmatch(token):
        return {}, "invalid_token"
    rank_dir = Path(stage_dir) / RANK_DIRECTORY
    try:
        directory_fd = os.open(
            rank_dir, os.O_RDONLY | os.O_DIRECTORY | getattr(os, "O_NOFOLLOW", 0)
        )
    except OSError:
        return {}, "rank_records_unavailable"
    try:
        dst = os.fstat(directory_fd)
        if not stat.S_ISDIR(dst.st_mode) or dst.st_uid != os.geteuid() or dst.st_mode & 0o077:
            return {}, "invalid_rank_directory"
        mapping: dict[int, int] = {}
        seen_ranks: set[int] = set()
        seen_pids: set[int] = set()
        with os.scandir(directory_fd) as entries:
            for index, entry in enumerate(entries):
                if index >= MAX_RANK_SCAN:
                    return {}, "rank_scan_overflow"
                match = _RANK_RE.fullmatch(entry.name)
                if match is None or match.group(1) != token:
                    continue
                rank, pid = int(match.group(2)), int(match.group(3))
                try:
                    item = os.stat(entry.name, dir_fd=directory_fd, follow_symlinks=False)
                except OSError:
                    return {}, "rank_record_changed"
                if (not stat.S_ISREG(item.st_mode) or item.st_size != 0 or item.st_uid != os.geteuid()
                        or item.st_nlink != 1 or item.st_mode & 0o077):
                    return {}, "invalid_rank_record"
                if rank in seen_ranks or pid in seen_pids:
                    return {}, "ambiguous_rank_mapping"
                mapping[pid] = rank
                seen_ranks.add(rank)
                seen_pids.add(pid)
        if seen_ranks != {0, 1, 2, 3}:
            return mapping, "incomplete_rank_mapping"
        return mapping, "complete"
    finally:
        os.close(directory_fd)


def _argument_list(args: str) -> list[str]:
    """Split syscall arguments without splitting nested structures/strings."""
    result: list[str] = []
    start = 0
    depth = 0
    quoted = False
    escaped = False
    for index, char in enumerate(args):
        if quoted:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                quoted = False
        elif char == '"':
            quoted = True
        elif char in "([{<":
            depth += 1
        elif char in ")]}>":
            depth = max(0, depth - 1)
        elif char == "," and depth == 0:
            result.append(args[start:index].strip())
            start = index + 1
    result.append(args[start:].strip())
    return result


def _requested_bytes(name: str, args: str) -> int | None:
    fields = _argument_list(args)
    indexes = {
        "write": 2, "pwrite64": 2,
        "ftruncate": 1, "truncate": 1, "fallocate": 3,
    }
    index = indexes.get(name)
    if index is None or index >= len(fields):
        return None
    value = fields[index]
    if not re.fullmatch(r"[0-9]{1,20}", value):
        return None
    parsed = int(value)
    return parsed if parsed <= (1 << 63) - 1 else None


def parse_trace(
    source: bytes | str | os.PathLike[str],
    *,
    stage_dir: os.PathLike[str] | str,
    task_root: os.PathLike[str] | str | None = None,
    pid_to_rank: dict[int, int] | None = None,
    truncated: bool = False,
    _path_scope: _PathScope | None = None,
) -> dict[str, Any]:
    """Parse synthetic or private strace data into a bounded evidence summary.

    `source` may be bytes/text for tests or a raw trace path.  Input reads are
    capped at MAX_RAW_BYTES+1; no trace text is copied to returned fields.
    """
    if isinstance(source, os.PathLike):
        try:
            source_fd = os.open(
                source, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
                | getattr(os, "O_NONBLOCK", 0),
            )
            try:
                item = os.fstat(source_fd)
                if (not stat.S_ISREG(item.st_mode) or item.st_uid != os.geteuid()
                        or item.st_nlink != 1 or item.st_mode & 0o077):
                    raise OSError("trace source is not a private regular file")
                data = os.pread(source_fd, MAX_RAW_BYTES + 1, 0)
            finally:
                os.close(source_fd)
        except OSError:
            data = b""
            truncated = True
    elif isinstance(source, str):
        data = source.encode("utf-8", "replace")[: MAX_RAW_BYTES + 1]
    else:
        data = source[: MAX_RAW_BYTES + 1]
    if len(data) > MAX_RAW_BYTES:
        data = data[:MAX_RAW_BYTES]
        truncated = True
    if data and not data.endswith(b"\n"):
        truncated = True
    owns_path_scope = _path_scope is None
    path_scope = _path_scope or _PathScope(task_root, stage_dir)
    mapping = pid_to_rank or {}
    # The trace can contain many routine ENOSPC/EIO failures before the
    # EFBIG/SIGXFSZ evidence of interest.  Count every recognized failure, but
    # retain only bounded EFBIG candidates and SIGXFSZ PIDs.
    candidates: dict[tuple[Any, ...], dict[str, Any]] = {}
    candidate_duplicates: dict[tuple[Any, ...], int] = {}
    candidate_keys_by_pid: dict[int, set[tuple[Any, ...]]] = {}
    candidate_signaled_after: set[tuple[Any, ...]] = set()
    signal_pids: set[int] = set()
    failed_writes_observed = 0
    efbig_observed = 0
    sigxfsz_observed = 0
    efbig_omitted = 0
    signal_omitted = 0
    efbig_deduplicated = 0
    signal_deduplicated = 0
    overlong = False
    malformed = False
    relevant_overflow = False
    # splitlines() also treats several non-newline bytes as line boundaries.
    # strace emits LF records, so only complete LF-terminated records count.
    start = 0
    while True:
        end = data.find(b"\n", start)
        if end < 0:
            break
        raw_line = data[start:end]
        if raw_line.endswith(b"\r"):
            raw_line = raw_line[:-1]
        start = end + 1
        if len(raw_line) > MAX_TRACE_LINE_BYTES:
            overlong = True
            continue
        try:
            line = raw_line.decode("utf-8", "strict")
        except UnicodeDecodeError:
            malformed = True
            continue
        prefix = _PREFIX_RE.match(line)
        if not prefix:
            # An unrecognized line can hide a relevant failure.  Never certify
            # an earlier FD after losing even one trace record.
            malformed = True
            continue
        pid = int(prefix.group("pid")) if prefix.group("pid") else None
        timestamp = prefix.group("time")
        body = prefix.group("body")
        if body.startswith("--- SIGXFSZ"):
            sigxfsz_observed += 1
            if pid is None:
                signal_omitted += 1
                malformed = True
            else:
                if pid in signal_pids:
                    signal_deduplicated += 1
                elif len(signal_pids) < MAX_EVENTS:
                    signal_pids.add(pid)
                else:
                    signal_omitted += 1
                    relevant_overflow = True
                candidate_signaled_after.update(candidate_keys_by_pid.get(pid, set()))
            continue
        parsed = _SYS_RE.match(body)
        if not parsed or parsed.group("name") not in _TARGET_SYSCALLS:
            if "<unfinished ...>" in body:
                malformed = True
            continue
        errno_match = _ERRNO_RE.match(parsed.group("result"))
        if not errno_match:
            continue
        name, args, err = parsed.group("name"), parsed.group("args"), errno_match.group("errno")
        failed_writes_observed += 1
        if pid is None:
            malformed = True
            if err == "EFBIG":
                efbig_observed += 1
                efbig_omitted += 1
            continue
        if err != "EFBIG":
            continue
        efbig_observed += 1
        if name != "truncate":
            fd, fd_path, deleted, annotation_state = _first_fd_path(args)
        else:
            fd, fd_path, deleted, annotation_state = None, None, False, "fd_path_unavailable"
        if annotation_state == "observed":
            safe_path, path_state, path_scope_label, leaf_state = path_scope.resolve(
                fd_path, deleted=deleted
            )
        else:
            safe_path, path_state, path_scope_label, leaf_state = (
                None, annotation_state, None, "unverified_or_deleted"
            )
        row = {
            "kind": "failed_write", "pid": pid, "timestamp": timestamp,
            "syscall": name, "errno": err,
            "fd": fd,
            "requested_bytes": _requested_bytes(name, args),
            "requested_units": "iovecs" if name in {"writev", "pwritev", "pwritev2"} else "bytes",
            "path": safe_path, "path_state": path_state,
            "path_scope": path_scope_label, "leaf_state": leaf_state,
            "size_state": "size_unavailable",
        }
        key = (pid, name, fd, safe_path, path_state, path_scope_label, leaf_state)
        if key in candidates:
            candidate_duplicates[key] += 1
            efbig_deduplicated += 1
        elif len(candidates) < MAX_EVENTS:
            candidates[key] = row
            candidate_duplicates[key] = 0
            candidate_keys_by_pid.setdefault(pid, set()).add(key)
        else:
            efbig_omitted += 1
            relevant_overflow = True

    # Keep every path claim fail-closed if the task/stage identity changed at
    # any point while the trace was being inspected.
    if path_scope.state == "identity_changed":
        for event in candidates.values():
            event["path"] = None
            event["path_state"] = "identity_changed"
            event["path_scope"] = None
            event["leaf_state"] = "unverified_or_deleted"
    elif path_scope.valid and not path_scope.verify():
        for event in candidates.values():
            event["path"] = None
            event["path_state"] = "identity_changed"
            event["path_scope"] = None
            event["leaf_state"] = "unverified_or_deleted"

    candidate_rows: list[dict[str, Any]] = []
    candidate_keys = list(candidates)
    for event in candidates.values():
        row = dict(event)
        row["sigxfsz_seen"] = candidate_keys[len(candidate_rows)] in candidate_signaled_after
        rank = mapping.get(row["pid"])
        if rank is not None:
            row["rank"] = rank
        candidate_rows.append(row)
    signal_rows = sorted(signal_pids)
    # A second EFBIG is relevant even when it has no safe path or matching
    # signal.  Ignoring it could falsely certify a different file descriptor.
    mapping_valid = set(mapping.values()) == {0, 1, 2, 3} and len(mapping) == 4
    confirmed = (
        efbig_observed == 1
        and len(candidate_rows) == 1
        and candidate_rows[0]["sigxfsz_seen"]
        and candidate_rows[0].get("rank") in {0, 1, 2, 3}
        and candidate_rows[0]["path"] is not None
        and candidate_rows[0]["path_state"] in {"stage_relative", "task_relative"}
    )
    events_observed = efbig_observed + sigxfsz_observed
    events_retained = len(candidate_rows) + len(signal_rows)
    events_omitted = efbig_omitted + signal_omitted
    events_deduplicated = efbig_deduplicated + signal_deduplicated
    parse_ambiguous = bool(
        truncated or overlong or malformed or relevant_overflow or events_omitted
        or len(candidate_rows) > 1 or efbig_observed != 1
    )
    if truncated or overlong or malformed or relevant_overflow or events_omitted:
        status = "offender_unconfirmed"
    elif mapping_valid and confirmed:
        status = "failed_fd_path_confirmed"
    else:
        status = "offender_unconfirmed"
    summary: dict[str, Any] = {
        "schema": TRACE_SCHEMA,
        "compatibility": "v1-summary-fields-preserved; path-and-confirmation-semantics-v2",
        "status_semantics": "one_efbig_then_same_pid_sigxfsz_v2",
        "status": status,
        "trace_truncated": bool(truncated),
        "trace_overlong_line": bool(overlong),
        "trace_parse_ambiguous": parse_ambiguous,
        "trace_events_overflow": bool(relevant_overflow),
        "trace_events_observed": events_observed,
        "trace_events_retained": events_retained,
        "trace_events_omitted": bool(events_omitted),
        "trace_events_omitted_count": events_omitted,
        "trace_events_deduplicated": events_deduplicated,
        "trace_failed_writes_observed": failed_writes_observed,
        "trace_efbig_observed": efbig_observed,
        "trace_sigxfsz_observed": sigxfsz_observed,
        "rank_mapping": "complete" if mapping_valid else "incomplete_or_invalid",
        "events": candidate_rows,
        "signal_pids": signal_rows,
        "event_count": events_retained,
    }
    encoded = json.dumps(summary, separators=(",", ":"), ensure_ascii=True).encode("ascii")
    # Keep the most useful bounded candidate rows while maintaining exact
    # observed/retained/omitted accounting if long sanitized paths fill the
    # public summary budget.
    while len(encoded) > MAX_SUMMARY_BYTES and summary["events"]:
        removed_key = candidate_keys[len(summary["events"]) - 1]
        summary["events"].pop()
        duplicates = candidate_duplicates[removed_key]
        efbig_deduplicated -= duplicates
        efbig_omitted += 1 + duplicates
        events_retained -= 1
        events_omitted += 1 + duplicates
        events_deduplicated -= duplicates
        summary["trace_events_retained"] = events_retained
        summary["trace_events_omitted"] = bool(events_omitted)
        summary["trace_events_omitted_count"] = events_omitted
        summary["trace_events_deduplicated"] = events_deduplicated
        summary["event_count"] = events_retained
        summary["trace_parse_ambiguous"] = True
        summary["trace_events_overflow"] = True
        summary["status"] = "offender_unconfirmed"
        summary["summary_truncated"] = True
        encoded = json.dumps(summary, separators=(",", ":"), ensure_ascii=True).encode("ascii")
    if len(encoded) > MAX_SUMMARY_BYTES:
        # The fixed metadata and capped PID list should fit.  If a future field
        # unexpectedly breaks that invariant, fail closed with a compact row.
        summary = {
            "schema": TRACE_SCHEMA,
            "compatibility": "v1-summary-fields-preserved; path-and-confirmation-semantics-v2",
            "status_semantics": "one_efbig_then_same_pid_sigxfsz_v2",
            "status": "offender_unconfirmed",
            "trace_truncated": bool(truncated),
            "trace_overlong_line": bool(overlong),
            "trace_parse_ambiguous": True,
            "trace_events_overflow": True,
            "trace_events_observed": events_observed,
            "trace_events_retained": 0,
            "trace_events_omitted": bool(events_observed),
            "trace_events_omitted_count": events_observed,
            "trace_events_deduplicated": 0,
            "trace_failed_writes_observed": failed_writes_observed,
            "trace_efbig_observed": efbig_observed,
            "trace_sigxfsz_observed": sigxfsz_observed,
            "rank_mapping": "complete" if mapping_valid else "incomplete_or_invalid",
            "events": [],
            "signal_pids": [],
            "event_count": 0,
            "summary_truncated": True,
        }
        encoded = json.dumps(summary, separators=(",", ":"), ensure_ascii=True).encode("ascii")
    if owns_path_scope:
        path_scope.close()
    return summary


def encode_summary(summary: dict[str, Any]) -> bytes:
    """Serialize only the bounded public summary (never raw strace text)."""
    payload = json.dumps(summary, separators=(",", ":"), ensure_ascii=True).encode("ascii")
    if len(payload) > MAX_SUMMARY_BYTES:
        raise ValueError("summary exceeds 16 KiB")
    return payload


def _write_summary_marker(stage: Path, summary: dict[str, Any]) -> None:
    """Create the fixed summary marker without following or replacing files."""
    marker_fd = os.open(
        stage / SUMMARY_NAME,
        os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0),
        0o600,
    )
    try:
        payload = encode_summary(summary)
        view = memoryview(payload)
        while view:
            written = os.write(marker_fd, view)
            if written <= 0:
                raise OSError("short write while creating failed-write summary")
            view = view[written:]
        os.fsync(marker_fd)
    finally:
        os.close(marker_fd)


def _terminate_group(proc: subprocess.Popen[Any]) -> None:
    """Bounded TERM/KILL for the private tracer session, including children."""
    try:
        os.killpg(proc.pid, signal.SIGTERM)
    except ProcessLookupError:
        pass
    try:
        proc.wait(timeout=1.0)
    except subprocess.TimeoutExpired:
        pass
    # The leader may have exited while Hydra/ranks remain in the group.
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    proc.wait(timeout=2.0)


def _tracer_has_raw_fd(pid: int, expected: os.stat_result) -> bool:
    """Witness the tracer writing the exclusive inode, not a replaced path."""
    try:
        with os.scandir(f"/proc/{pid}/fd") as entries:
            for index, entry in enumerate(entries):
                if index >= 256:
                    return False
                try:
                    item = os.stat(entry.path)
                except OSError:
                    continue
                if (item.st_dev, item.st_ino) == (expected.st_dev, expected.st_ino):
                    return True
    except OSError:
        return False
    return False


def _raw_identity_ok(raw_path: Path, expected: os.stat_result) -> tuple[bool, int]:
    try:
        item = raw_path.lstat()
    except OSError:
        return False, 0
    return (
        stat.S_ISREG(item.st_mode) and item.st_uid == os.geteuid()
        and item.st_nlink == 1 and not item.st_mode & 0o077
        and (item.st_dev, item.st_ino) == (expected.st_dev, expected.st_ino),
        item.st_size,
    )


def supervise(
    argv: Sequence[str],
    *,
    stage_dir: os.PathLike[str] | str,
    task_root: os.PathLike[str] | str | None = None,
    token: str,
    watch_interval: float = WATCH_INTERVAL_SECONDS,
) -> dict[str, Any]:
    """Run fixed strace around argv and return bounded metadata.

    This is an offline candidate only.  The caller remains responsible for
    task-scope limits, preserving mpirun status, and scope-external raw cleanup.
    """
    if not argv or any(not isinstance(arg, str) or "\x00" in arg for arg in argv):
        raise ValueError("argv must be a non-empty sequence of NUL-free strings")
    if not math.isfinite(watch_interval) or not 0.01 <= watch_interval <= 1.0:
        raise ValueError("invalid watch interval")
    if not _TOKEN_RE.fullmatch(token):
        raise ValueError("invalid diagnostic token")
    path_scope = _PathScope(task_root, stage_dir)
    if not path_scope.valid:
        path_scope.close()
        raise ValueError("failed-write task root unavailable")
    stage = Path(stage_dir)
    raw_fd: int | None = None
    try:
        stage_stat = stage.lstat()
        if (not stat.S_ISDIR(stage_stat.st_mode) or stage_stat.st_uid != os.geteuid()
                or stage_stat.st_mode & 0o077):
            raise OSError("stage directory is not a private task-owned directory")
        raw_path = stage / RAW_TRACE_NAME
        raw_fd = os.open(raw_path, os.O_RDWR | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0), 0o600)
        initial = os.fstat(raw_fd)
        if not stat.S_ISREG(initial.st_mode) or initial.st_uid != os.geteuid() or initial.st_nlink != 1:
            raise OSError("raw trace file failed inode checks")
    except BaseException:
        if raw_fd is not None:
            os.close(raw_fd)
        path_scope.close()
        raise
    command = [STRACE, "--kill-on-exit", "-I", "1", "--seccomp-bpf", "-f", "-y", "-ttt", "-s", "0",
               "-o", str(raw_path), "-e", "trace=write,writev,pwrite64,pwritev,pwritev2,ftruncate,truncate,fallocate",
               "-e", "signal=SIGXFSZ", "-e", "status=failed,unfinished", "--", *argv]
    overflow = False
    path_changed = False
    tracer_fd_witnessed = False
    proc: subprocess.Popen[Any] | None = None
    try:
        # The fixed exec-only shell keeps every argument separate (no eval or
        # interpolation). On this host, direct Python -> strace launch loses
        # `-y` FD targets; the extra exec preserves the native trace output.
        proc = subprocess.Popen(
            ["/bin/sh", "-c", 'exec "$@"', "ion-csp-strace", *command],
            cwd=stage, start_new_session=True, close_fds=True,
        )
        previous_sigterm = signal.getsignal(signal.SIGTERM)
        def _cancel(_signum: int, _frame: Any) -> None:
            raise InterruptedError("failed-write tracer cancelled")
        signal.signal(signal.SIGTERM, _cancel)
        try:
            while proc.poll() is None:
                tracer_fd_witnessed |= _tracer_has_raw_fd(proc.pid, initial)
                valid, size = _raw_identity_ok(raw_path, initial)
                if not valid:
                    path_changed = True
                    break
                if size > MAX_RAW_BYTES:
                    overflow = True
                    break
                time.sleep(watch_interval)
        finally:
            signal.signal(signal.SIGTERM, previous_sigterm)
        if overflow or path_changed:
            _terminate_group(proc)
        returncode = proc.wait(timeout=2.0)
        valid, size = _raw_identity_ok(raw_path, initial)
        if not valid:
            path_changed = True
        if size > MAX_RAW_BYTES:
            overflow = True
        rank_map, rank_state = rank_pid_mapping(stage, token)
        if path_changed:
            parsed = parse_trace(
                b"", stage_dir=stage, task_root=task_root, pid_to_rank=rank_map,
                truncated=True, _path_scope=path_scope,
            )
        else:
            data = os.pread(raw_fd, MAX_RAW_BYTES + 1, 0)
            parsed = parse_trace(data, stage_dir=stage, pid_to_rank=rank_map,
                                 task_root=task_root, truncated=overflow,
                                 _path_scope=path_scope)
        if not tracer_fd_witnessed:
            parsed["status"] = "offender_unconfirmed"
        parsed["trace_identity_unwitnessed"] = not tracer_fd_witnessed
        parsed["rank_mapping"] = "complete" if rank_state == "complete" else rank_state
        parsed["trace_overflow"] = overflow
        parsed["trace_path_changed"] = path_changed
        parsed["trace_fd_witnessed"] = tracer_fd_witnessed
        parsed["raw_trace_cleanup_required"] = True
        parsed["strace_returncode"] = returncode
        if not path_scope.verify():
            parsed["status"] = "offender_unconfirmed"
            parsed["trace_parse_ambiguous"] = True
            for event in parsed.get("events", []):
                event["path"] = None
                event["path_state"] = "identity_changed"
                event["path_scope"] = None
                event["leaf_state"] = "unverified_or_deleted"
        encode_summary(parsed)
        if path_scope.valid:
            _write_summary_marker(stage, parsed)
        return parsed
    except BaseException:
        if proc is not None:
            _terminate_group(proc)
        raise
    finally:
        os.close(raw_fd)
        path_scope.close()


def main(argv: Sequence[str] | None = None) -> int:
    """Fixed local-only launcher; no caller-supplied scientific command."""
    parser = argparse.ArgumentParser(description="Internal local VASP failed-write diagnostic")
    parser.add_argument("run", choices=("run",))
    parser.add_argument("--token", required=True)
    parser.add_argument("--ranks", type=int, required=True)
    args = parser.parse_args(argv)
    expected_hash = os.environ.get("ION_CSP_STRACE_SHA256", "")
    if (args.ranks != 4 or not _TOKEN_RE.fullmatch(args.token)
            or os.environ.get("ION_CSP_CAPTURE_VASP_DIAGNOSTICS") != "1"
            or os.environ.get("ION_CSP_CAPTURE_FAILED_WRITE_TRACE") != "1"
            or os.environ.get("ION_CSP_VASP_MAX_ATTEMPTS") != "1"
            or not re.fullmatch(r"[0-9a-f]{64}", expected_hash)):
        print("ion_CSP: failed-write diagnostic launch gate denied", file=os.sys.stderr)
        return 125
    try:
        with open(STRACE, "rb") as binary:
            actual_hash = hashlib.file_digest(binary, "sha256").hexdigest()
        if actual_hash != expected_hash:
            raise ValueError("strace binary hash mismatch")
        command = ["mpirun", "-n", "4", "python", "-m",
                   "ion_CSP.vasp_launch_diagnostics", "exec"]
        summary = supervise(command, stage_dir=".", task_root=os.environ.get(TASK_ROOT_ENV),
                            token=args.token)
    except (OSError, ValueError, subprocess.SubprocessError, InterruptedError):
        # Never print paths, raw trace lines, or exception text to vasp.log.
        print("ion_CSP: failed-write diagnostic unavailable", file=os.sys.stderr)
        return 125
    result = summary["strace_returncode"]
    return 128 - result if result < 0 else result


if __name__ == "__main__":
    raise SystemExit(main())
