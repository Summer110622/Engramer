# PR #18 follow-up: report serialization and SQLite concurrency

Baseline: `3c3af2c7557546a9e13cdfd34e8216670cc40bda` (the original PR head).
This is a correctness/compatibility follow-up, not a claim of improved LM accuracy or throughput.

## Reproduced defects and verification

| Check | Original PR head | Follow-up |
|---|---|---|
| Capitals benchmark report (offline deterministic stand-ins, default/local encoder, actual routing and calibration code) | 0/2, property not JSON serializable | 2/2, JSON and CSV written |
| 50,001 suffix updates, 1 MiB page cache, paused before last fit | Independent reader raised database is locked (250 ms test timeout) | Independent read-only connection and separate process read committed rows while writer is paused; expected new rows visible after commit; reopen matches batch fit |
| Reopen legacy DELETE journal database for online writing | Remains DELETE | WAL, previous counts preserved and next update matches batch fit |
| Publish static snapshot over live OnlineMemory | Existing file replaced | FileExistsError; original memory preserved |
| Duplicate static export, orphan WAL, and failed update / verifier / backup controls | Not run separately | 2/2 additional tests passed |

Five initial regression cases failed on the original head; the same five passed
after the correction. The final seven-case follow-up suite is part of the
**134 passed, 0 failed** full suite (127 previous + 7 new), 9.62 s wall-clock
pytest report. The cross-process reader was added to the final rerun.
The old lock failure was reproduced with the real Engramer update path;
a synchronization event guarantees the read starts during the transaction.
The shortened reader timeout is a test condition, not a measured service
latency. Real WAL readers are not guaranteed never to return SQLITE_BUSY.

Linux x86_64, Intel Xeon Platinum 8573C, Python 3.12.16, SQLite 3.55.0,
NumPy 2.5.5, PyTorch 2.16.0+cpu, Transformers 5.27.1, PEFT 0.22.0.
No new package dependency for Engramer.

```sh
python -m pip install -e '.[test]'
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 python -m pytest -q
python -m pytest -q tests/test_audit_followup.py
```

The full actual capitals benchmark also ran twice with the same pinned
multilingual MiniLM encoder at `e8f8c211226b894fcb81acc59f3b34ba3efd5f42`
and SmolLM2 tokenizer at `93efa2f097d58c2a74874c7e644dbc9b0cee75a2`:
the default Hub snapshot and its local cached snapshot. The first attempt
needed a proxy transport dependency installed in the isolated test environment;
the two completed runs wrote JSON and CSV successfully. The default report
records the actual Hub identity; the local report records its local path with
revision=None. Both methods' metrics and all **872 CSV rows** were byte-identical
between the two completed runs (CSV SHA-256
`e34adb70d59d02d898b2a49868c144b396e833b6e722104b73c291a4137c5603`).
Only the public-Hub report and identical CSV are included; no local paths from
the local invocation. These are retrieval-only measurements of existing
benchmark templates, not an independent generalization evaluation or a new
comparison of LMs.

```sh
# Use a disposable working copy to avoid replacing historical benchmark results.
PYTHONPATH=src python benchmarks/capitals003.py
PYTHONPATH=src python benchmarks/capitals003.py --encoder /path/to/pinned/minilm --model /path/to/pinned/smollm-tokenizer
```

## Migration and limitations

- WAL is enabled on new and reopened OnlineMemory writers. For a legacy
  database, stop all connections and obtain a consistent backup before
  opening the writer. Use one writer, separate read-only connections, and a
  patched SQLite on local storage; Google Drive/FUSE and older SQLite versions
  were not tested. Use SQLite's backup API, never an unsynchronized copy of
  changing WAL/SHM files. Read-only-media backups should be converted to
  DELETE mode while writable. The environment tested is newer than the
  [WAL-reset bug fix](https://sqlite.org/wal.html#the_wal_reset_bug).
- Static export now refuses existing databases and orphan sidecars; publish
  to a fresh directory. This intentional behavior change avoids replacing a
  file beneath live connections or attaching stale WAL state. Atomic publication
  uses a same-filesystem hard link; filesystems without hard-link support are
  not tested. The schema and numerical fitting defaults are unchanged.
- The default encoder identifier remains the same; custom subclasses using
  incorrect inherited identifiers must rebuild from verified sources, not
  waive the identity check. Local paths are not content hashes. Numbering
  feature changes may require gate recalibration. The all-or-nothing verifier
  API still holds approved documents in memory; it is not a bounded streaming
  transaction facility.
- The earlier Qwen language-quality panels were not rerun; the solver, model
  weights, and their historical results remain unchanged. No GPU/Windows
  concurrency, crash recovery under power loss, or multi-writer guarantee.

See [SQLite WAL](https://sqlite.org/wal.html) and
[SQLite Online Backup API](https://sqlite.org/backup.html) for deployment limits.
