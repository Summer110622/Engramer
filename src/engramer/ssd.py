"""Read-only on-disk suffix lookup with bounded SQLite page cache."""

from __future__ import annotations

import json
import os
import sqlite3
from dataclasses import asdict
from itertools import islice
from operator import index
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.parse import quote

import numpy as np

from .adapter import EngramAdapter, _Config, _vocab_hash

_FILE = "engramer.sqlite3"


def _key(ids):
    return np.asarray(ids, dtype="<i4").tobytes()


def _sqlite_uri(path: Path, mode: str) -> str:
    resolved = path.resolve()
    raw = str(resolved)
    if raw.startswith("\\\\?\\UNC\\"):
        posix = "//" + raw[8:].replace("\\", "/")
        return f"file:{quote(posix)}?mode={mode}"
    if raw.startswith("\\\\?\\"):
        raw = raw[4:]
        resolved = Path(raw)
    if raw.startswith("\\\\"):
        posix = "//" + raw[2:].replace("\\", "/")
        return f"file:{quote(posix)}?mode={mode}"
    return resolved.as_uri() + f"?mode={mode}"


def save_ssd(adapter, directory):
    path = Path(directory)
    path.mkdir(parents=True, exist_ok=True)
    dst = path / _FILE
    with NamedTemporaryFile(dir=path, delete=False) as temporary:
        tmp = temporary.name
    try:
        db = sqlite3.connect(tmp)
        try:
            with db:
                db.execute(
                    "CREATE TABLE memory (key BLOB PRIMARY KEY, tokens BLOB NOT NULL, weights BLOB NOT NULL) WITHOUT ROWID"
                )
                db.execute("CREATE TABLE metadata (config TEXT, contexts INTEGER, nnz INTEGER)")
                db.execute(
                    "INSERT INTO metadata VALUES (?, ?, ?)",
                    (json.dumps(asdict(adapter.config)), adapter.num_contexts, adapter.nnz),
                )

                def rows():
                    for key, row in adapter._index.items():
                        sl = slice(adapter._offsets[row], adapter._offsets[row + 1])
                        yield (
                            _key(key),
                            adapter._tokens[sl].astype("<i4").tobytes(),
                            adapter._weights[sl].astype("<f4").tobytes(),
                        )

                db.executemany("INSERT INTO memory VALUES (?, ?, ?)", rows())
        finally:
            db.close()
        os.replace(tmp, dst)
        for suffix in ("-journal", "-wal", "-shm"):
            stale = Path(str(dst) + suffix)
            if stale.exists():
                stale.unlink()
    finally:
        for suffix in ("", "-journal", "-wal", "-shm"):
            if os.path.exists(tmp + suffix):
                os.unlink(tmp + suffix)


class SSDMemory:
    """Local read-only memory; one connection per worker, close when finished."""

    def __init__(self, directory, *, tokenizer=None, cache_mib=8):
        if type(cache_mib) is not int or cache_mib < 1:
            raise ValueError("cache_mib must be a positive integer")
        target = Path(directory)
        path = target if target.is_file() else target / _FILE
        if not path.exists():
            raise FileNotFoundError(path)
        self._db = sqlite3.connect(_sqlite_uri(path, "ro"), uri=True)
        try:
            self._init_ro(path, cache_mib, tokenizer)
        except sqlite3.OperationalError:
            self.close()
            self._db = sqlite3.connect(_sqlite_uri(path, "ro") + "&immutable=1", uri=True)
            try:
                self._init_ro(path, cache_mib, tokenizer)
            except BaseException:
                self.close()
                raise
        except BaseException:
            self.close()
            raise

    def _init_ro(self, path, cache_mib, tokenizer):
        self._db.execute(f"PRAGMA cache_size={-1024 * cache_mib}")
        self._db.execute("PRAGMA mmap_size=0")
        self._db.execute("PRAGMA busy_timeout=5000")
        self._db.execute("PRAGMA trusted_schema=OFF")
        meta = self._db.execute("SELECT config, contexts, nnz FROM metadata").fetchone()
        if meta is None:
            raise ValueError("invalid SSD memory metadata")
        raw_cfg_str, self.num_contexts, self.nnz = meta
        if (
            not isinstance(raw_cfg_str, str)
            or type(self.num_contexts) is not int
            or type(self.nnz) is not int
            or self.num_contexts < 0
            or self.nnz < 0
        ):
            raise ValueError("invalid SSD memory metadata")
        raw_cfg = json.loads(raw_cfg_str)
        if not isinstance(raw_cfg, dict):
            raise TypeError("SSD config metadata must decode to an object")
        self.config = _Config(**raw_cfg)
        if tokenizer is not None:
            self._check_tokenizer(tokenizer)

    _check_tokenizer = EngramAdapter._check_tokenizer
    logits_processor = EngramAdapter.logits_processor

    @classmethod
    def from_pretrained(cls, directory, **kwargs):
        return cls(directory, **kwargs)

    def lookup(self, ids):
        tail = ids[-self.config.max_order :]
        if hasattr(tail, "tolist"):
            tail = tail.tolist()
        suffix = tuple(map(index, tail))
        for order in range(len(suffix), self.config.min_order - 1, -1):
            if any(t < 0 or t >= self.config.vocab_size for t in suffix[-order:]):
                continue
            row = self._db.execute(
                "SELECT tokens, weights FROM memory WHERE key=?", (_key(suffix[-order:]),)
            ).fetchone()
            if row is not None:
                if (
                    not isinstance(row[0], bytes)
                    or not isinstance(row[1], bytes)
                    or len(row[0]) % 4 != 0
                    or len(row[1]) % 4 != 0
                ):
                    raise ValueError("invalid SSD memory row")
                tokens = np.frombuffer(row[0], dtype="<i4")
                weights = np.frombuffer(row[1], dtype="<f4")
                if (
                    not len(tokens)
                    or len(tokens) != len(weights)
                    or not np.isfinite(weights).all()
                    or np.any(weights == 0)
                    or np.any(tokens < 0)
                    or np.any(tokens >= self.config.vocab_size)
                    or len(np.unique(tokens)) != len(tokens)
                ):
                    raise ValueError("invalid SSD memory row")
                return dict(zip(tokens.tolist(), weights.tolist()))
        return {}

    def close(self):
        self._db.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


class OnlineMemory(SSDMemory):
    """Incremental uniform-reference L1 fit on SQLite, with exact count accumulation.

    Each update consumes complete independent documents. Changes become visible
    atomically on commit. Use one writer per database and separate read connections.
    """

    @classmethod
    def create(
        cls,
        directory,
        *,
        vocab_size,
        min_order=2,
        max_order=5,
        l1=0.05,
        min_count=1,
        cache_mib=8,
        tokenizer=None,
    ):
        if type(cache_mib) is not int or cache_mib < 1:
            raise ValueError("cache_mib must be a positive integer")
        if isinstance(l1, bool) or not np.isfinite(l1) or not 1e-12 <= float(l1) < 1:
            raise ValueError("l1 must be between 1e-12 and 1")
        if tokenizer is not None and len(tokenizer) != vocab_size:
            raise ValueError("tokenizer vocabulary size mismatch")
        cfg = _Config(
            vocab_size,
            min_order,
            max_order,
            float(l1),
            min_count,
            None if tokenizer is None else _vocab_hash(tokenizer),
        )
        path = Path(directory)
        path.mkdir(parents=True, exist_ok=True)
        file = path / _FILE
        # Exclusive creation: never overwrite a previously trained memory.
        with file.open("xb"):
            pass
        try:
            db = sqlite3.connect(file)
            try:
                db.execute("PRAGMA journal_mode=WAL")
                with db:
                    db.execute(
                        "CREATE TABLE memory (key BLOB PRIMARY KEY, tokens BLOB NOT NULL, weights BLOB NOT NULL) WITHOUT ROWID"
                    )
                    db.execute(
                        "CREATE TABLE metadata (config TEXT, contexts INTEGER, nnz INTEGER)"
                    )
                    db.execute(
                        "INSERT INTO metadata VALUES (?,0,0)", (json.dumps(asdict(cfg)),)
                    )
                    db.execute(
                        "CREATE TABLE counts (key BLOB, token INTEGER, count INTEGER NOT NULL, PRIMARY KEY(key,token)) WITHOUT ROWID"
                    )
            finally:
                db.close()
            return cls(directory, tokenizer=tokenizer, cache_mib=cache_mib)
        except BaseException:
            for suffix in ("", "-journal", "-wal", "-shm"):
                sidecar = Path(str(file) + suffix)
                if sidecar.exists():
                    sidecar.unlink()
            raise

    def __init__(self, directory, *, tokenizer=None, cache_mib=8):
        self._online_ready = False
        super().__init__(directory, tokenizer=tokenizer, cache_mib=cache_mib)
        super().close()
        target = Path(directory)
        path = target if target.is_file() else target / _FILE
        self._db = sqlite3.connect(_sqlite_uri(path, "rw"), uri=True)
        try:
            self._db.execute("PRAGMA journal_mode=WAL")
            self._db.execute(f"PRAGMA cache_size={-1024 * cache_mib}")
            self._db.execute("PRAGMA mmap_size=0")
            self._db.execute("PRAGMA busy_timeout=5000")
            self._db.execute("PRAGMA trusted_schema=OFF")
            try:
                self._db.execute("SELECT count FROM counts LIMIT 1")
            except sqlite3.OperationalError as exc:
                raise ValueError("expected an OnlineMemory database with counts table") from exc
            self._online_ready = True
        except BaseException:
            super().close()
            raise

    def close(self):
        if getattr(self, "_online_ready", False):
            self._online_ready = False
            try:
                # Checkpoint and return to rollback mode when uncontested so a closed
                # directory can be mounted read-only without -wal/-shm sidecars.
                self._db.execute("PRAGMA journal_mode=DELETE")
            except sqlite3.Error:
                pass
        super().close()

    def update(self, sequences):
        """Accumulate counts and refit only affected suffixes; no replay corpus required."""
        from ._fit import count_transitions, fit_logits

        table = count_transitions(
            sequences, self.config.vocab_size, self.config.min_order, self.config.max_order
        )
        if not table:
            return self
        with self._db:
            self._db.execute("BEGIN IMMEDIATE")
            meta = self._db.execute("SELECT contexts, nnz FROM metadata").fetchone()
            if meta is None:
                raise ValueError("invalid SSD memory metadata")
            contexts, nnz = meta
            for key, counts in table.items():
                blob = _key(key)
                self._db.executemany(
                    "INSERT INTO counts VALUES (?,?,?) ON CONFLICT(key,token) DO UPDATE SET count=count+excluded.count",
                    [(blob, t, c) for t, c in counts.items()],
                )
                old = self._db.execute(
                    "SELECT length(tokens)/4 FROM memory WHERE key=?", (blob,)
                ).fetchone()
                if old:
                    contexts -= 1
                    nnz -= old[0]
                pairs = self._db.execute(
                    "SELECT token,count FROM counts WHERE key=? ORDER BY token", (blob,)
                ).fetchall()
                tokens, frequencies = np.array(pairs, dtype=np.int64).T
                if frequencies.sum() >= self.config.min_count:
                    weights = fit_logits(
                        frequencies,
                        np.array([0, len(tokens)]),
                        self.config.vocab_size,
                        self.config.l1,
                    )
                    keep = weights != 0
                    if keep.any():
                        self._db.execute(
                            "INSERT OR REPLACE INTO memory VALUES (?,?,?)",
                            (blob, _key(tokens[keep]), weights[keep].astype("<f4").tobytes()),
                        )
                        contexts += 1
                        nnz += int(keep.sum())
                        continue
                self._db.execute("DELETE FROM memory WHERE key=?", (blob,))
            self._db.execute("UPDATE metadata SET contexts=?,nnz=?", (contexts, nnz))
        self.num_contexts, self.nnz = contexts, nnz
        return self

    def update_texts(self, texts, tokenizer):
        if isinstance(texts, (str, bytes)):
            raise TypeError("pass a collection of documents")
        self._check_tokenizer(tokenizer)

        def documents():
            iterator = iter(texts)
            while batch := list(islice(iterator, 256)):
                yield from tokenizer(batch, add_special_tokens=False)["input_ids"]

        return self.update(documents())
