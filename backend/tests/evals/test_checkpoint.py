"""Unit tests for evals.checkpoint.

These pin the three properties the run mechanics exist for: an
interrupt costs at most one unit, a re-run never redoes finished work,
and two processes cannot share one output directory.
"""

import json
import os

import pytest

from evals.checkpoint import (
    LOCK_FILENAME,
    ExclusiveLock,
    LockHeldError,
    RunStore,
    atomic_write_json,
    key_fingerprint,
    read_json,
    safe_case_id,
)


class TestAtomicWrite:
    def test_writes_and_reads_back(self, tmp_path):
        target = tmp_path / "out.json"
        atomic_write_json(target, {"a": 1})
        assert read_json(target) == {"a": 1}

    def test_creates_parent_directories(self, tmp_path):
        target = tmp_path / "deep" / "nested" / "out.json"
        atomic_write_json(target, {"a": 1})
        assert target.is_file()

    def test_overwrites_existing_file(self, tmp_path):
        """os.rename raises on Windows when the destination exists;
        os.replace is what makes a re-write atomic rather than fatal."""
        target = tmp_path / "out.json"
        atomic_write_json(target, {"v": 1})
        atomic_write_json(target, {"v": 2})
        assert read_json(target) == {"v": 2}

    def test_leaves_no_temp_file_behind(self, tmp_path):
        target = tmp_path / "out.json"
        atomic_write_json(target, {"a": 1})
        assert list(tmp_path.glob("*.tmp")) == []

    def test_previous_content_survives_a_failed_write(self, tmp_path, monkeypatch):
        """If serialisation blows up mid-write, the old file must still
        be intact -- that is the whole point of writing to .tmp first."""
        target = tmp_path / "out.json"
        atomic_write_json(target, {"v": "good"})

        class Unserialisable:
            pass

        with pytest.raises(TypeError):
            atomic_write_json(target, {"v": Unserialisable()})

        assert read_json(target) == {"v": "good"}

    def test_read_json_returns_none_for_missing_file(self, tmp_path):
        assert read_json(tmp_path / "nope.json") is None

    def test_read_json_returns_none_for_corrupt_file(self, tmp_path):
        target = tmp_path / "bad.json"
        target.write_text("{not json", encoding="utf-8")
        assert read_json(target) is None


class TestCaseIdSafety:
    def test_plain_id_is_unchanged(self):
        assert safe_case_id("scifact-q42") == "scifact-q42"

    def test_path_separators_cannot_escape_the_directory(self):
        assert "/" not in safe_case_id("../../etc/passwd")
        assert "\\" not in safe_case_id(r"..\..\windows")

    def test_distinct_long_ids_do_not_collide(self):
        a = "q" * 200 + "A"
        b = "q" * 200 + "B"
        assert safe_case_id(a) != safe_case_id(b)

    def test_is_deterministic(self):
        assert safe_case_id("a b/c") == safe_case_id("a b/c")


class TestKeyFingerprint:
    def test_does_not_contain_the_secret(self):
        secret = "gsk_supersecretvalue"
        assert secret not in key_fingerprint(secret)

    def test_same_key_same_fingerprint(self):
        assert key_fingerprint("abc") == key_fingerprint("abc")

    def test_different_keys_differ(self):
        assert key_fingerprint("abc") != key_fingerprint("abd")

    def test_missing_key(self):
        assert key_fingerprint(None) == "none"


class TestRunStoreResume:
    def test_write_then_has(self, tmp_path):
        store = RunStore(tmp_path)
        assert store.has("c1") is False
        store.write("c1", {"answer": "x"})
        assert store.has("c1") is True

    def test_pending_subtracts_completed_work(self, tmp_path):
        store = RunStore(tmp_path)
        store.write("c1", {"answer": "x"})
        store.write("c3", {"answer": "z"})
        assert store.pending(["c1", "c2", "c3", "c4"]) == ["c2", "c4"]

    def test_pending_is_everything_on_a_fresh_directory(self, tmp_path):
        store = RunStore(tmp_path / "fresh")
        assert store.pending(["a", "b"]) == ["a", "b"]

    def test_record_carries_case_id_and_payload(self, tmp_path):
        store = RunStore(tmp_path)
        store.write("c1", {"answer": "x"}, model_id="m1", api_key="k")
        record = store.read("c1")
        assert record["case_id"] == "c1"
        assert record["answer"] == "x"
        assert record["model_id"] == "m1"
        assert record["key_fingerprint"] == key_fingerprint("k")

    def test_read_missing_case(self, tmp_path):
        assert RunStore(tmp_path).read("nope") is None

    def test_read_all_ignores_unrelated_files(self, tmp_path):
        store = RunStore(tmp_path)
        store.write("c1", {"answer": "x"})
        (tmp_path / "notes.json").write_text('{"no_case_id": 1}', encoding="utf-8")
        (tmp_path / "half.json.tmp").write_text("{", encoding="utf-8")
        assert list(store.read_all()) == ["c1"]


class TestProvenanceSummary:
    def test_single_model_is_not_flagged(self, tmp_path):
        store = RunStore(tmp_path)
        store.write("c1", {}, model_id="m1", api_key="k")
        store.write("c2", {}, model_id="m1", api_key="k")
        summary = store.provenance_summary()
        assert summary["mixed_model"] is False
        assert summary["mixed_key"] is False
        assert summary["n_records"] == 2

    def test_mixed_model_is_flagged(self, tmp_path):
        """A resumed run that switched models must not average silently."""
        store = RunStore(tmp_path)
        store.write("c1", {}, model_id="m1", api_key="k")
        store.write("c2", {}, model_id="m2", api_key="k")
        assert store.provenance_summary()["mixed_model"] is True

    def test_mixed_key_is_flagged(self, tmp_path):
        store = RunStore(tmp_path)
        store.write("c1", {}, model_id="m1", api_key="k1")
        store.write("c2", {}, model_id="m1", api_key="k2")
        summary = store.provenance_summary()
        assert summary["mixed_key"] is True
        assert summary["mixed_model"] is False


class TestExclusiveLock:
    def test_acquire_creates_the_lock_file(self, tmp_path):
        with ExclusiveLock(tmp_path):
            assert (tmp_path / LOCK_FILENAME).is_file()

    def test_lock_is_released_on_exit(self, tmp_path):
        with ExclusiveLock(tmp_path):
            pass
        assert not (tmp_path / LOCK_FILENAME).exists()

    def test_lock_is_released_even_when_the_body_raises(self, tmp_path):
        with pytest.raises(ValueError), ExclusiveLock(tmp_path):
            raise ValueError("boom")
        assert not (tmp_path / LOCK_FILENAME).exists()

    def test_second_acquire_is_refused(self, tmp_path):
        with ExclusiveLock(tmp_path), pytest.raises(LockHeldError):
            ExclusiveLock(tmp_path).acquire()

    def test_refusal_message_names_the_holder(self, tmp_path):
        with ExclusiveLock(tmp_path), pytest.raises(LockHeldError) as excinfo:
            ExclusiveLock(tmp_path).acquire()
        assert str(os.getpid()) in str(excinfo.value)

    def test_a_stale_lock_is_reported_as_stale(self, tmp_path):
        """A dead holder must be named as dead, so a human can clear it --
        but the lock is still never stolen automatically."""
        (tmp_path / LOCK_FILENAME).write_text(
            json.dumps({"pid": 2**31 - 1, "host": "gone", "started_at": 0}),
            encoding="utf-8",
        )
        message = ExclusiveLock(tmp_path).describe_holder()
        assert "stale" in message.lower()

    def test_lock_survives_a_corrupt_lock_file(self, tmp_path):
        (tmp_path / LOCK_FILENAME).write_text("{not json", encoding="utf-8")
        with pytest.raises(LockHeldError):
            ExclusiveLock(tmp_path).acquire()

    def test_releasing_an_unheld_lock_is_harmless(self, tmp_path):
        ExclusiveLock(tmp_path).release()

    def test_lock_does_not_block_a_different_directory(self, tmp_path):
        with ExclusiveLock(tmp_path / "a"), ExclusiveLock(tmp_path / "b"):
            pass
