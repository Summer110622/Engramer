"""Regression tests for SQLite WAL concurrency, stale-WAL cleanup and corrupt row checks."""

import shutil
import sqlite3

import pytest

from engramer import EngramAdapter, OnlineMemory, SSDMemory


def test_failed_online_create_leaves_no_orphan_database(tmp_path):
    target = tmp_path / "live"
    with pytest.raises(ValueError, match="cache_mib"):
        OnlineMemory.create(target, vocab_size=12, cache_mib=0)
    assert not (target / "engramer.sqlite3").exists()

    with OnlineMemory.create(target, vocab_size=12, cache_mib=2) as mem:
        mem.update([])
        assert mem.num_contexts == 0
        mem.update([[1, 2, 3]])
        assert mem.lookup([1, 2])
        with pytest.raises(TypeError):
            mem.update_texts(b"bytes", tokenizer=None)
    # Clean close checkpoints WAL and removes -wal/-shm sidecars.
    assert not (target / "engramer.sqlite3-wal").exists()


def test_wal_concurrency_and_stale_wal_purge_on_save_ssd(tmp_path):
    live_dir = tmp_path / "wal_live"
    snap_dir = tmp_path / "snap"
    with OnlineMemory.create(live_dir, vocab_size=16) as writer:
        writer.update([[1, 2, 3]])
        mode = writer._db.execute("PRAGMA journal_mode").fetchone()[0].lower()
        assert mode == "wal"
        with SSDMemory.from_pretrained(live_dir) as reader:
            cursor = reader._db.execute("SELECT key FROM memory")
            assert cursor.fetchone() is not None
            writer.update([[4, 5, 6]])
            cursor.close()
        # Copy directory while WAL sidecar is active, then overwrite with save_ssd_pretrained.
        shutil.copytree(live_dir, snap_dir)

    EngramAdapter.fit([[7, 8, 9]], vocab_size=16).save_ssd_pretrained(snap_dir)
    assert not (snap_dir / "engramer.sqlite3-wal").exists()
    with SSDMemory.from_pretrained(snap_dir) as overwritten:
        assert set(overwritten.lookup([7, 8])) == {9}
        assert overwritten.lookup([1, 2]) == {}

    static_dir = tmp_path / "static"
    EngramAdapter.fit([[1, 2, 3]], vocab_size=10).save_ssd_pretrained(static_dir)
    with pytest.raises(ValueError, match="OnlineMemory"):
        OnlineMemory.from_pretrained(static_dir)


def test_corrupt_ssd_blob_raises_value_error(tmp_path):
    static_dir = tmp_path / "corrupt"
    EngramAdapter.fit([[1, 2, 3]], vocab_size=10).save_ssd_pretrained(static_dir)
    db = sqlite3.connect(static_dir / "engramer.sqlite3")
    try:
        with db:
            db.execute("UPDATE memory SET tokens=X'0102'")
    finally:
        db.close()
    with (
        SSDMemory.from_pretrained(static_dir) as reader,
        pytest.raises(ValueError, match="invalid SSD"),
    ):
        reader.lookup([1, 2])
