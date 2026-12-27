"""Regressions from the PR #20 adversarial audit."""

import sqlite3

import pytest

from engramer import OnlineMemory, ssd
from engramer.semantic import _negation_feature


@pytest.mark.parametrize(
    "text",
    ["room №.42", "room №:42", "room Nº.42", "room nº:42", "room Ｎº.42", "room №．42"],
)
def test_numero_followed_by_punctuation_is_numbering(text):
    # These were already handled by NFKC before the numero rewrite was added.
    assert _negation_feature(text) is False
    assert _negation_feature("not " + text) is True


def test_failed_create_leaves_nothing_behind(tmp_path, monkeypatch):
    def no_wal(db):
        raise sqlite3.OperationalError("OnlineMemory requires SQLite WAL mode")

    monkeypatch.setattr(ssd, "_require_wal", no_wal)
    with pytest.raises(sqlite3.OperationalError, match="WAL"):
        OnlineMemory.create(tmp_path, vocab_size=10)
    assert list(tmp_path.iterdir()) == []
    monkeypatch.undo()
    with OnlineMemory.create(tmp_path, vocab_size=10) as memory:
        memory.update([[1, 2, 3]])
        assert memory.lookup([1, 2])


@pytest.mark.parametrize("marker", ["№", "Nº", "nº", "Ｎº", "ｎº"])
@pytest.mark.parametrize("punctuation", ["\u2024", "\ufe13", "\ufe52", "\ufe55", " .", " :"])
def test_numero_compatibility_punctuation(marker, punctuation):
    text = f"room {marker}{punctuation}42"
    assert _negation_feature(text) is False
    assert _negation_feature("not " + text) is True
    assert _negation_feature("no 42 rooms") is True


@pytest.mark.parametrize("failure_stage", ["read_open", "writer_wal", "partial_schema"])
def test_create_failure_stages_are_retryable(tmp_path, monkeypatch, failure_stage):
    # Inject real SQLite failures at the read-only reopen, writer WAL setup,
    # and the last CREATE TABLE, after earlier DDL has succeeded.
    connect = sqlite3.connect

    def failing_connect(*args, **kwargs):
        uri = str(args[0])
        if failure_stage == "read_open" and "?mode=ro" in uri:
            raise sqlite3.OperationalError("injected read open failure")
        db = connect(*args, **kwargs)

        def authorize(action, arg1, arg2, database, source):
            if (
                failure_stage == "writer_wal"
                and "?mode=rw" in uri
                and action == sqlite3.SQLITE_PRAGMA
                and arg1 == "journal_mode"
            ) or (
                failure_stage == "partial_schema"
                and action == sqlite3.SQLITE_CREATE_TABLE
                and arg1 == "counts"
            ):
                return sqlite3.SQLITE_DENY
            return sqlite3.SQLITE_OK

        db.set_authorizer(authorize)
        return db

    with monkeypatch.context() as m:
        m.setattr(ssd.sqlite3, "connect", failing_connect)
        with pytest.raises(sqlite3.DatabaseError):
            OnlineMemory.create(tmp_path, vocab_size=10)
    assert list(tmp_path.iterdir()) == []
    with OnlineMemory.create(tmp_path, vocab_size=10) as memory:
        memory.update([[1, 2, 3]])
        expected = memory.lookup([1, 2])
    with pytest.raises(FileExistsError):
        OnlineMemory.create(tmp_path, vocab_size=10)
    with OnlineMemory(tmp_path) as memory:
        assert memory.lookup([1, 2]) == expected


def test_create_cleanup_does_not_delete_replaced_file(tmp_path, monkeypatch):
    replacement = tmp_path / "replacement"
    replacement.write_bytes(b"unrelated file")

    def replace_and_fail(file, cfg):
        replacement.replace(file)
        raise sqlite3.OperationalError("injected schema failure")

    monkeypatch.setattr(ssd, "_create_schema", replace_and_fail)
    with pytest.raises(sqlite3.OperationalError, match="schema failure") as error:
        OnlineMemory.create(tmp_path, vocab_size=10)
    assert isinstance(error.value.__cause__, RuntimeError)
    assert (tmp_path / "engramer.sqlite3").read_bytes() == b"unrelated file"


def test_cleanup_error_preserves_initialization_error(tmp_path, monkeypatch):
    from pathlib import Path

    unlink = Path.unlink

    def fail_schema(file, cfg):
        raise sqlite3.OperationalError("schema initialization failure")

    def fail_unlink(path, *args, **kwargs):
        if path.name == "engramer.sqlite3":
            raise PermissionError("injected cleanup failure")
        return unlink(path, *args, **kwargs)

    with monkeypatch.context() as m:
        m.setattr(ssd, "_create_schema", fail_schema)
        m.setattr(Path, "unlink", fail_unlink)
        with pytest.raises(sqlite3.OperationalError, match="initialization failure") as error:
            OnlineMemory.create(tmp_path, vocab_size=10)
    assert isinstance(error.value.__cause__, PermissionError)
    assert (tmp_path / "engramer.sqlite3").exists()
