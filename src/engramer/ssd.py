"""Read-only on-disk suffix lookup with bounded SQLite page cache."""

from __future__ import annotations

import ctypes
import errno
import json
import os
import sqlite3
import sys
from dataclasses import asdict
from functools import wraps
from itertools import islice
from operator import index
from pathlib import Path
from tempfile import NamedTemporaryFile
from threading import RLock

import numpy as np

from .adapter import EngramAdapter, _Config, _vocab_hash

_FILE = "engramer.sqlite3"
_BUSY_TIMEOUT = 30
_NO_HARDLINK = {
    getattr(errno, name)
    for name in ("EPERM", "EOPNOTSUPP", "ENOTSUP", "EXDEV", "ENOSYS")
    if hasattr(errno, name)
}


def _rename_noreplace(src, target):
    """Publish a completed file only when the destination does not exist.

    POSIX os.rename/replace may overwrite a competing writer. Do not emulate
    exclusive rename by creating an empty destination and copying into it:
    readers (and crashes) could observe an incomplete database.
    """
    if os.name == "nt":
        # Windows os.rename fails if the destination exists.
        os.rename(src, target)
        return
    if sys.platform.startswith("linux"):
        libc = ctypes.CDLL(None, use_errno=True)
        rename = getattr(libc, "renameat2", None)
        if rename is not None:
            rename.argtypes = (
                ctypes.c_int,
                ctypes.c_char_p,
                ctypes.c_int,
                ctypes.c_char_p,
                ctypes.c_uint,
            )
            rename.restype = ctypes.c_int
            # AT_FDCWD = -100, RENAME_NOREPLACE = 1 (Linux).
            if rename(-100, os.fsencode(src), -100, os.fsencode(target), 1) == 0:
                return
            code = ctypes.get_errno()
            if code not in _NO_HARDLINK | {errno.EINVAL}:
                raise OSError(code, os.strerror(code), str(target))
    raise OSError(
        errno.ENOTSUP,
        "atomic no-replace SSD export unsupported; export to a local filesystem first",
        str(target),
    )


def _require_wal(db):
    """Enable WAL on a local writer; do not silently fall back to rollback journal."""
    mode = db.execute("PRAGMA journal_mode=WAL").fetchone()[0]
    if mode.lower() != "wal":
        raise sqlite3.OperationalError("OnlineMemory requires SQLite WAL mode")


def _reject_sidecars(file):
    # A stale WAL or journal may belong to an earlier database at this path.
    # Do not attach it to a newly created database.
    for suffix in ("-wal", "-shm", "-journal"):
        sidecar = Path(str(file) + suffix)
        if sidecar.exists() or sidecar.is_symlink():
            raise FileExistsError(f"existing SQLite sidecar: {sidecar}")


def _create_schema(file, cfg):
    db = sqlite3.connect(file, timeout=_BUSY_TIMEOUT)
    try:
        _require_wal(db)
        with db:
            db.execute(
                "CREATE TABLE memory (key BLOB PRIMARY KEY, tokens BLOB NOT NULL, weights BLOB NOT NULL) WITHOUT ROWID"
            )
            db.execute("CREATE TABLE metadata (config TEXT, contexts INTEGER, nnz INTEGER)")
            db.execute("INSERT INTO metadata VALUES (?,0,0)", (json.dumps(asdict(cfg)),))
            db.execute(
                "CREATE TABLE counts (key BLOB, token INTEGER, count INTEGER NOT NULL, PRIMARY KEY(key,token)) WITHOUT ROWID"
            )
    finally:
        db.close()


def _serialized(method):
    """Serialize use of this object's SQLite connection, including closing."""

    @wraps(method)
    def wrapped(self, *args, **kwargs):
        with self._lock:
            return method(self, *args, **kwargs)

    return wrapped


def _key(ids):
    return np.asarray(ids, dtype="<i4").tobytes()


def save_ssd(adapter, directory):
    path = Path(directory)
    path.mkdir(parents=True, exist_ok=True)
    target = path / _FILE
    if target.exists() or target.is_symlink():
        raise FileExistsError(f"SQLite memory already exists: {target}")
    _reject_sidecars(target)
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
        # Publish atomically without replacing a live database or its WAL.
        # Both names reside on the same local filesystem.
        try:
            os.link(tmp, target)
        except OSError as exc:
            if exc.errno not in _NO_HARDLINK:
                raise
            # Some filesystems lack hard links but support an atomic exclusive rename.
            # If neither primitive is available, fail without publishing a partial file.
            _rename_noreplace(tmp, target)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


class SSDMemory:
    """Local read-only memory with serialized access to a shared connection.

    Independent connections per worker remain preferable for parallel reads.
    Close only after workers finish.
    """

    def __init__(self, directory, *, tokenizer=None, cache_mib=8):
        if type(cache_mib) is not int or cache_mib < 1:
            raise ValueError("cache_mib must be a positive integer")
        path = (Path(directory) / _FILE).resolve()
        self._lock = RLock()
        self._db = sqlite3.connect(
            path.as_uri() + "?mode=ro", uri=True, check_same_thread=False, timeout=_BUSY_TIMEOUT
        )
        try:
            self._db.execute(f"PRAGMA cache_size={-1024 * cache_mib}")
            self._db.execute("PRAGMA mmap_size=0")
            self._db.execute("PRAGMA trusted_schema=OFF")
            config, self.num_contexts, self.nnz = self._db.execute(
                "SELECT config, contexts, nnz FROM metadata"
            ).fetchone()
            self.config = _Config(**json.loads(config))
            if tokenizer is not None:
                self._check_tokenizer(tokenizer)
        except BaseException:
            self.close()
            raise

    _check_tokenizer = EngramAdapter._check_tokenizer
    logits_processor = EngramAdapter.logits_processor

    @classmethod
    def from_pretrained(cls, directory, **kwargs):
        return cls(directory, **kwargs)

    @_serialized
    def lookup(self, ids):
        suffix = tuple(map(index, ids[-self.config.max_order :]))
        for order in range(len(suffix), self.config.min_order - 1, -1):
            if any(t < 0 or t >= self.config.vocab_size for t in suffix[-order:]):
                continue
            row = self._db.execute(
                "SELECT tokens, weights FROM memory WHERE key=?", (_key(suffix[-order:]),)
            ).fetchone()
            if row is not None:
                tokens = np.frombuffer(row[0], dtype="<i4")
                weights = np.frombuffer(row[1], dtype="<f4")
                if (
                    len(tokens) != len(weights)
                    or not np.isfinite(weights).all()
                    or np.any(tokens < 0)
                    or np.any(tokens >= self.config.vocab_size)
                ):
                    raise ValueError("invalid SSD memory row")
                return dict(zip(tokens.tolist(), weights.tolist()))
        return {}

    @_serialized
    def close(self):
        self._db.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


class OnlineMemory(SSDMemory):
    """Incremental uniform-reference L1 fit on SQLite, with exact count accumulation.

    Each update consumes complete independent documents. Changes become visible
    atomically on commit. Use one WAL-mode writer per local database and separate
    read connections. Do not open a database from another connection until
    create() has returned successfully. Open a legacy writer without other
    connections to migrate.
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
        if tokenizer is not None and len(tokenizer) != vocab_size:
            raise ValueError("tokenizer vocabulary size mismatch")
        # Validate before creating the file, so a bad argument leaves no database.
        if type(cache_mib) is not int or cache_mib < 1:
            raise ValueError("cache_mib must be a positive integer")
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
        _reject_sidecars(file)
        with file.open("xb") as created:
            identity = os.fstat(created.fileno())
        try:
            _create_schema(file, cfg)
            return cls(directory, cache_mib=cache_mib)
        except BaseException as failure:
            # Both schema creation and reopening the writer can fail. Their
            # connections are closed, so remove only the newly created database
            # and its sidecars. Refuse cleanup if the path identity has changed.
            try:
                if not os.path.samestat(identity, file.lstat()):
                    raise RuntimeError("database path changed during create; cleanup refused")
                for suffix in ("-wal", "-shm", "-journal", ""):
                    Path(str(file) + suffix).unlink(missing_ok=True)
            except (OSError, RuntimeError) as cleanup_error:
                # Preserve the initialization error, including on Python 3.10.
                raise failure from cleanup_error
            raise

    @classmethod
    def create_guarded(cls, directory, *, vocab_size, tokenizer=None, cache_mib=8, l1=0.05):
        """Opt-in conservative defaults for broad corpora, not a quality guarantee.

        Use guarded_logits_processor and verified updates for model-written data.
        Existing create() defaults are unchanged for compatibility.
        """
        return cls.create(
            directory,
            vocab_size=vocab_size,
            tokenizer=tokenizer,
            cache_mib=cache_mib,
            l1=l1,
            min_order=4,
            max_order=5,
            min_count=2,
        )

    def guarded_logits_processor(self, *, tokenizer=None, strength=0.3):
        """Conservative logit strength; does not validate facts or prevent feedback alone."""
        if not 0 <= strength <= 0.3:
            raise ValueError("guarded strength must be in [0, 0.3]")
        return self.logits_processor(strength=strength, tokenizer=tokenizer)

    def update_verified(self, sequences, *, verifier):
        """Apply only documents approved by a caller-provided independent verifier.

        The verifier receives a tuple of token IDs and must return bool or np.bool_.
        A failing verifier raises before any update; False documents are rejected.
        Returns (accepted, rejected). The verifier is not supplied by Engramer.
        """
        if not callable(verifier):
            raise TypeError("an independent verifier is required")
        approved, rejected = [], 0
        for sequence in sequences:
            document = tuple(sequence)
            decision = verifier(document)
            if not isinstance(decision, (bool, np.bool_)):
                raise TypeError("verifier must return a boolean")
            if decision:
                approved.append(document)
            else:
                rejected += 1
        if approved:
            self.update(approved)
        return len(approved), rejected

    def update_batched(self, sequences, *, batch_documents=256):
        """Bound temporary counting memory. Each chunk commits independently."""
        if type(batch_documents) is not int or batch_documents < 1:
            raise ValueError("batch_documents must be a positive integer")
        iterator = iter(sequences)
        while batch := list(islice(iterator, batch_documents)):
            self.update(batch)
        return self

    def __init__(self, directory, *, tokenizer=None, cache_mib=8):
        super().__init__(directory, tokenizer=tokenizer, cache_mib=cache_mib)
        self.close()
        self._db = sqlite3.connect(
            (Path(directory) / _FILE).resolve().as_uri() + "?mode=rw",
            uri=True,
            check_same_thread=False,
            timeout=_BUSY_TIMEOUT,
        )
        try:
            self._db.execute(f"PRAGMA cache_size={-1024 * cache_mib}")
            self._db.execute("PRAGMA trusted_schema=OFF")
            self._db.execute("SELECT count FROM counts LIMIT 1")
            _require_wal(self._db)
        except BaseException:
            self.close()
            raise

    @_serialized
    def update(self, sequences):
        """Accumulate counts and refit only affected suffixes; no replay corpus required."""
        from ._fit import count_transitions, fit_logits

        table = count_transitions(
            sequences, self.config.vocab_size, self.config.min_order, self.config.max_order
        )
        with self._db:
            self._db.execute("BEGIN IMMEDIATE")
            contexts, nnz = self._db.execute("SELECT contexts, nnz FROM metadata").fetchone()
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
        if isinstance(texts, str):
            raise TypeError("pass a collection of documents")
        self._check_tokenizer(tokenizer)
        return self.update(
            tokenizer(text, add_special_tokens=False)["input_ids"] for text in texts
        )
