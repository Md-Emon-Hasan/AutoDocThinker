"""Durable, resumable, single-writer persistence for eval runs.

Three guarantees, each one bought by a specific mechanism:

1. **An interrupt costs at most one unit of work.** Every case is
   written the moment it completes, to ``<path>.tmp`` followed by
   ``os.replace`` -- which is atomic on both POSIX and Windows. A reader
   therefore sees either the previous content or the new content, never
   a half-written file. ``os.rename`` is *not* used: on Windows it
   raises when the destination exists.

2. **Re-running never redoes finished work.** ``RunStore.pending``
   subtracts what is already on disk from what was asked for, so the
   same command can be issued repeatedly -- after a crash, a rate-limit
   stop, or an API key swap -- and only the missing cases cost anything.

3. **Two processes never share one output directory.** An exclusive
   lock file is created with ``O_CREAT | O_EXCL``, which fails if the
   file exists. Without it, two runs would each hold their own view of
   the results and the slower one would overwrite the faster one's work
   with no error at all.

Provenance is recorded per case, not just per run: a run that was
resumed after swapping API keys can legitimately contain records
produced by two different keys, and ``RunStore.provenance_summary``
makes that visible instead of letting it average silently into one
number.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import platform
import re
import sys
import time
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

LOCK_FILENAME = ".run.lock"
_UNSAFE_CHARS = re.compile(r"[^A-Za-z0-9._-]")


class LockHeldError(RuntimeError):
    """Raised when another process already owns the output directory."""


def key_fingerprint(secret: str | None) -> str:
    """Stable, non-reversible identifier for an API key.

    The key itself must never reach disk or a report, but which key
    produced a record matters: provider quotas are per organization, so
    a mid-run key swap can change rate-limit behaviour and, if it also
    changes the account, what the model actually was.
    """
    if not secret:
        return "none"
    return "sha256:" + hashlib.sha256(secret.encode("utf-8")).hexdigest()[:16]


def safe_case_id(case_id: str) -> str:
    """Map an arbitrary case id onto a filename that is legal on Windows.

    Long or exotic ids are hashed rather than truncated, because two ids
    that truncate to the same name would silently share one result file.
    """
    cleaned = _UNSAFE_CHARS.sub("_", case_id)
    if cleaned != case_id or len(cleaned) > 80:
        digest = hashlib.sha256(case_id.encode("utf-8")).hexdigest()[:12]
        return f"{cleaned[:60]}__{digest}"
    return cleaned


def atomic_write_json(path: Path, payload: Any) -> None:
    """Write JSON so that an interrupt can never leave a partial file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2, sort_keys=True)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(tmp, path)  # atomic; os.rename would fail on Windows


def read_json(path: Path) -> Any | None:
    try:
        with open(path, encoding="utf-8") as handle:
            return json.load(handle)
    except (OSError, json.JSONDecodeError):
        return None


def _process_alive(pid: int) -> bool | None:
    """True/False if it can be determined, None if it cannot.

    ``os.kill(pid, 0)`` is a safe liveness probe on POSIX but NOT on
    Windows, where os.kill terminates the process regardless of the
    signal value -- so Windows goes through OpenProcess instead.
    """
    if pid <= 0:
        return None
    if sys.platform == "win32":
        try:
            import ctypes

            PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
            kernel32 = ctypes.windll.kernel32
            handle = kernel32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, pid)
            if not handle:
                return False
            kernel32.CloseHandle(handle)
            return True
        except Exception:
            return None
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return None


@dataclass
class ExclusiveLock:
    """Single-writer guard over an output directory.

    Never steals a lock automatically, even a stale-looking one: the
    rule is refuse and exit. It does report enough (pid, age, liveness)
    for a human to decide, and ``release_stale`` makes that decision
    explicit rather than implicit.
    """

    directory: Path
    _acquired: bool = False

    @property
    def path(self) -> Path:
        return self.directory / LOCK_FILENAME

    def acquire(self) -> "ExclusiveLock":
        self.directory.mkdir(parents=True, exist_ok=True)
        try:
            fd = os.open(self.path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError:
            raise LockHeldError(self.describe_holder()) from None
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(
                {
                    "pid": os.getpid(),
                    "host": platform.node(),
                    "started_at": time.time(),
                },
                handle,
            )
        self._acquired = True
        return self

    def describe_holder(self) -> str:
        info = read_json(self.path) or {}
        pid = int(info.get("pid", -1))
        age = time.time() - float(info.get("started_at", time.time()))
        alive = _process_alive(pid)
        if alive is False:
            state = "that process is NOT running -- the lock is stale"
        elif alive is True:
            state = "that process is still running"
        else:
            state = "could not determine whether that process is running"
        return (
            f"{self.path} is held by pid {pid} on {info.get('host', '?')}, "
            f"created {age / 60:.1f} min ago; {state}. "
            "Refusing to run: two processes writing one output directory "
            "silently destroy each other's progress. "
            "If it is stale, delete the lock file and re-run."
        )

    def release(self) -> None:
        if self._acquired:
            with contextlib.suppress(FileNotFoundError):
                self.path.unlink()
            self._acquired = False

    def __enter__(self) -> "ExclusiveLock":
        return self.acquire()

    def __exit__(self, *exc_info: object) -> None:
        self.release()


class RunStore:
    """One directory of per-case JSON records, keyed by case id."""

    def __init__(self, directory: Path) -> None:
        self.directory = Path(directory)

    def path_for(self, case_id: str) -> Path:
        return self.directory / f"{safe_case_id(case_id)}.json"

    def has(self, case_id: str) -> bool:
        return self.path_for(case_id).is_file()

    def write(
        self,
        case_id: str,
        payload: dict,
        *,
        model_id: str | None = None,
        api_key: str | None = None,
    ) -> None:
        """Persist one completed case, stamped with its provenance."""
        record = {
            "case_id": case_id,
            "written_at": time.time(),
            "model_id": model_id,
            "key_fingerprint": key_fingerprint(api_key),
            **payload,
        }
        atomic_write_json(self.path_for(case_id), record)

    def read(self, case_id: str) -> dict | None:
        return read_json(self.path_for(case_id))

    def pending(self, case_ids: Iterable[str]) -> list[str]:
        """The subset still to do. This is what makes resume the default."""
        return [case_id for case_id in case_ids if not self.has(case_id)]

    def read_all(self) -> dict[str, dict]:
        if not self.directory.is_dir():
            return {}
        records: dict[str, dict] = {}
        for path in sorted(self.directory.glob("*.json")):
            record = read_json(path)
            if isinstance(record, dict) and "case_id" in record:
                records[record["case_id"]] = record
        return records

    def provenance_summary(self) -> dict[str, Any]:
        """Flag a directory whose records did not all come from one setup.

        A mixed-model directory is not averaged into a single number
        without saying so; the report has to show it.
        """
        records = self.read_all().values()
        models = sorted({str(r.get("model_id")) for r in records})
        keys = sorted({str(r.get("key_fingerprint")) for r in records})
        return {
            "n_records": len(records),
            "model_ids": models,
            "key_fingerprints": keys,
            "mixed_model": len(models) > 1,
            "mixed_key": len(keys) > 1,
        }
