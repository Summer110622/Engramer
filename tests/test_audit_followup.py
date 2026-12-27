"""Offline regressions for PR #18 follow-up; no downloaded model required."""
import hashlib
import importlib.util
import json
import os
import sqlite3
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path
from threading import Event

import numpy as np
import pytest
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast

import engramer
from engramer import EngramAdapter, OnlineMemory, SSDMemory
from engramer import _fit


@pytest.mark.parametrize("local", [False, True])
def test_capitals_benchmark_writes_json(tmp_path, monkeypatch, local):
    path = Path(__file__).resolve().parents[1] / "benchmarks" / "capitals003.py"
    spec = importlib.util.spec_from_file_location("capitals003", path)
    benchmark = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(benchmark)
    # Keep actual fit, routing, calibration and report code; replace only model
    # and tokenizer downloads with deterministic stand-ins. Not a quality test.
    monkeypatch.setattr(benchmark.MiniLMEncoder, "__init__", lambda self, **kw: None)
    monkeypatch.setattr(
        benchmark.MiniLMEncoder, "__call__",
        lambda self, texts: np.stack([
            np.random.default_rng(int.from_bytes(hashlib.sha256(t.encode()).digest()[:8], "little"))
            .normal(size=24).astype(np.float32) for t in texts
        ]),
    )
    backend = Tokenizer(models.WordLevel({"[UNK]": 0}, unk_token="[UNK]"))
    backend.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    tok = PreTrainedTokenizerFast(tokenizer_object=backend, unk_token="[UNK]")
    monkeypatch.setattr(benchmark.AutoTokenizer, "from_pretrained", lambda *a, **k: tok)
    monkeypatch.setattr(benchmark, "OUT", tmp_path)
    local_path = str(tmp_path / "local-encoder")
    monkeypatch.setattr(sys, "argv", [str(path)] + (["--encoder", local_path] if local else []))
    benchmark.main()
    summary = json.loads((tmp_path / "capitals.json").read_text())
    expected = (f"{local_path}@None" if local else
                f"{benchmark.MiniLMEncoder.name}@{benchmark.MiniLMEncoder.revision}")
    assert summary["encoder"] == expected
    assert len(summary["methods"]) == 2
    assert (tmp_path / "capitals_queries.csv").stat().st_size > 0


def test_independent_reader_during_spilled_update(tmp_path, monkeypatch):
    # A real update exceeds the 1 MiB page cache. Pause just before its last
    # fit so a read happens inside the open transaction, not by timing luck.
    count = 50_000
    docs = [[1, 2, 4]] + [[5, i, 6] for i in range(10, 10 + count)]
    reached, resume = Event(), Event()
    with OnlineMemory.create(
        tmp_path, vocab_size=65536, min_order=2, max_order=2, cache_mib=1
    ) as writer:
        writer.update([[1, 2, 3]])
        with SSDMemory.from_pretrained(tmp_path, cache_mib=1) as reader:
            old = reader.lookup([1, 2])
            reader._db.execute("PRAGMA busy_timeout=250")
            original = _fit.fit_logits
            calls = 0

            def pause_last(*args, **kwargs):
                nonlocal calls
                calls += 1
                if calls == len(docs):
                    reached.set()
                    if not resume.wait(25):
                        raise TimeoutError("test failed to release writer")
                return original(*args, **kwargs)

            monkeypatch.setattr(_fit, "fit_logits", pause_last)
            with ThreadPoolExecutor(1) as pool:
                job = pool.submit(writer.update, docs)
                try:
                    assert reached.wait(30), "writer never reached final fit"
                    assert reader.lookup([1, 2]) == old
                    assert reader.lookup([5, 10]) == {}
                    # An independent interpreter must also be able to open
                    # the live WAL and see only committed data.
                    process = subprocess.run(
                        [sys.executable, "-c",
                         "import json,sys; from engramer import SSDMemory; "
                         "m=SSDMemory.from_pretrained(sys.argv[1]); "
                         "print(json.dumps([m.lookup([1,2]),m.lookup([5,10])])); m.close()",
                         str(tmp_path)],
                        capture_output=True, text=True, check=True, timeout=15,
                        # The child interpreter does not inherit pytest's pythonpath.
                        env={**os.environ, "PYTHONPATH": os.pathsep.join(
                            [str(Path(engramer.__file__).resolve().parents[1]),
                             os.environ.get("PYTHONPATH", "")])},
                    )
                    assert json.loads(process.stdout) == [
                        {str(k): v for k, v in old.items()}, {}
                    ]
                finally:
                    resume.set()
                job.result(timeout=30)
            expected = EngramAdapter.fit([[1, 2, 3], *docs], vocab_size=65536,
                                         min_order=2, max_order=2)
            assert reader.lookup([1, 2]) == expected.lookup([1, 2])
            assert reader.lookup([5, 10]) == expected.lookup([5, 10])
            assert reader.lookup([5, 10 + count - 1]) == expected.lookup([5, 10 + count - 1])
        assert writer.num_contexts == expected.num_contexts
    with SSDMemory.from_pretrained(tmp_path) as reopened:
        assert reopened.num_contexts == expected.num_contexts
        assert reopened.lookup([1, 2]) == expected.lookup([1, 2])


def test_legacy_writer_migrates_preserving_counts(tmp_path):
    with OnlineMemory.create(tmp_path, vocab_size=10) as writer:
        writer.update([[1, 2, 3]])
        before = writer.lookup([1, 2])
    with closing(sqlite3.connect(tmp_path / "engramer.sqlite3")) as db:
        assert db.execute("PRAGMA journal_mode=DELETE").fetchone()[0] == "delete"
    with OnlineMemory.from_pretrained(tmp_path) as writer:
        assert writer._db.execute("PRAGMA journal_mode").fetchone()[0] == "wal"
        assert writer.lookup([1, 2]) == before
        writer.update([[1, 2, 4]])
        expected = EngramAdapter.fit([[1, 2, 3], [1, 2, 4]], vocab_size=10)
        assert writer.lookup([1, 2]) == expected.lookup([1, 2])


def test_static_export_cannot_replace_live_wal(tmp_path):
    with OnlineMemory.create(tmp_path, vocab_size=10) as writer:
        writer.update([[1, 2, 3]])
        before = writer.lookup([1, 2])
        with pytest.raises(FileExistsError):
            EngramAdapter.fit([[1, 2, 4]], vocab_size=10).save_ssd_pretrained(tmp_path)
        assert writer.lookup([1, 2]) == before
    with SSDMemory.from_pretrained(tmp_path) as reader:
        assert reader.lookup([1, 2]) == before


def test_static_export_duplicate_and_orphan_sidecar(tmp_path):
    adapter = EngramAdapter.fit([[1, 2, 3]], vocab_size=10)
    adapter.save_ssd_pretrained(tmp_path / "static")
    with pytest.raises(FileExistsError):
        adapter.save_ssd_pretrained(tmp_path / "static")
    with SSDMemory.from_pretrained(tmp_path / "static") as reader:
        assert reader.lookup([1, 2]) == adapter.lookup([1, 2])
    orphan = tmp_path / "orphan"
    orphan.mkdir()
    sidecar = orphan / "engramer.sqlite3-wal"
    sidecar.write_bytes(b"not associated with a new database")
    with pytest.raises(FileExistsError):
        adapter.save_ssd_pretrained(orphan)
    with pytest.raises(FileExistsError):
        OnlineMemory.create(orphan, vocab_size=10)
    assert sidecar.read_bytes() == b"not associated with a new database"
    assert not (orphan / "engramer.sqlite3").exists()


def test_wal_rollback_and_verified_failure_preserve_rows(tmp_path, monkeypatch):
    with OnlineMemory.create(tmp_path, vocab_size=10) as writer:
        writer.update([[1, 2, 3]])
        before = writer.lookup([1, 2])
        original = _fit.fit_logits
        calls = 0

        def fail_second(*args, **kwargs):
            nonlocal calls
            calls += 1
            if calls == 2:
                raise RuntimeError("injected failure")
            return original(*args, **kwargs)

        with SSDMemory.from_pretrained(tmp_path) as reader:
            monkeypatch.setattr(_fit, "fit_logits", fail_second)
            with pytest.raises(RuntimeError, match="injected failure"):
                writer.update([[1, 2, 4], [2, 3, 5]])
            assert reader.lookup([1, 2]) == before
            assert reader.lookup([2, 3]) == {}
            assert writer.num_contexts == 1
            monkeypatch.setattr(_fit, "fit_logits", original)

            def verify(doc):
                if doc[-1] == 5:
                    raise RuntimeError("verifier failure")
                return True

            with pytest.raises(RuntimeError, match="verifier failure"):
                writer.update_verified([[1, 2, 4], [2, 3, 5]], verifier=verify)
            assert reader.lookup([1, 2]) == before
            assert reader.lookup([2, 3]) == {}
            # SQLite's backup takes a consistent snapshot with WAL active.
            backup = tmp_path / "backup"
            backup.mkdir()
            with closing(sqlite3.connect(backup / "engramer.sqlite3")) as dst:
                writer._db.backup(dst)
                assert dst.execute("PRAGMA integrity_check").fetchone()[0] == "ok"
            with SSDMemory.from_pretrained(backup) as snapshot:
                assert snapshot.lookup([1, 2]) == before
                assert snapshot.num_contexts == 1
