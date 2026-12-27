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
