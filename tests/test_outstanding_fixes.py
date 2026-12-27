"""Regressions found in the PR #18-#20 audits: FUSE export, create(), numero sign, heads."""

import errno
import math
import os
import sqlite3
import sys
from contextlib import closing
from zlib import crc32

import numpy as np
import pytest
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast

from engramer import (
    BytePredictor,
    EngramAdapter,
    LogisticHead,
    OnlineMemory,
    SemanticIndex,
    SSDMemory,
    heads,
)
from engramer.semantic import _negation_feature

NEGATION = 12  # SemanticGate.fields.index("negation")


@pytest.mark.skipif(
    os.name != "nt" and not sys.platform.startswith("linux"),
    reason="exclusive rename fallback is implemented for Linux and Windows",
)
def test_static_export_without_hard_links(tmp_path, monkeypatch):
    adapter = EngramAdapter.fit([[1, 2, 3]], vocab_size=10)

    def no_link(src, dst):
        raise OSError(errno.EOPNOTSUPP, "Operation not supported")

    monkeypatch.setattr(os, "link", no_link)
    adapter.save_ssd_pretrained(tmp_path)
    assert sorted(p.name for p in tmp_path.iterdir()) == ["engramer.sqlite3"]
    with SSDMemory.from_pretrained(tmp_path) as reader:
        assert reader.lookup([1, 2]) == adapter.lookup([1, 2])
    # The fallback still refuses to replace an existing database.
    with pytest.raises(FileExistsError):
        adapter.save_ssd_pretrained(tmp_path)


def test_unexpected_link_error_is_not_swallowed(tmp_path, monkeypatch):
    def broken(src, dst):
        raise OSError(errno.EIO, "I/O error")

    monkeypatch.setattr(os, "link", broken)
    with pytest.raises(OSError, match="I/O"):
        EngramAdapter.fit([[1, 2, 3]], vocab_size=10).save_ssd_pretrained(tmp_path)
    assert list(tmp_path.iterdir()) == []


def test_invalid_cache_size_leaves_no_database(tmp_path):
    with pytest.raises(ValueError, match="cache_mib"):
        OnlineMemory.create(tmp_path, vocab_size=10, cache_mib=0)
    assert not (tmp_path / "engramer.sqlite3").exists()
    OnlineMemory.create(tmp_path, vocab_size=10).close()


@pytest.mark.parametrize("text", ["room №42", "room № 42", "room Nº 42", "room No. 42"])
def test_numero_sign_is_numbering(text):
    assert _negation_feature(text) is False


@pytest.mark.parametrize("text", ["no badge for room 42", "No 42 badge", "room 42, not №7"])
def test_real_negation_is_kept(text):
    assert _negation_feature(text) is True


def test_candidates_use_numbering_aware_negation():
    # Pins the call site inside SemanticIndex.candidates, not only the helper.
    backend = Tokenizer(models.WordLevel({"[PAD]": 0, "[UNK]": 1}, unk_token="[UNK]"))
    backend.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    tok = PreTrainedTokenizerFast(
        tokenizer_object=backend, unk_token="[UNK]", pad_token="[PAD]"
    )
    index = SemanticIndex.fit(
        ["badge room 42 is"],
        tok,
        encoder=lambda t: np.tile([1.0, 0.0], (len(t), 1)),
        aliases={0: ["what is the badge for room 42"]},
        project=False,
    )
    queries = ["badge for room No. 42", "badge for room №42", "no badge room 42"]
    rows = index.candidates(queries)
    assert [f[NEGATION] for _, f in rows] == [0.0, 0.0, 1.0]


def test_byte_fit_passes_memory_offsets_to_training(monkeypatch):
    seen = []
    original = LogisticHead.step

    def record(self, x, y, lr, decay, offset=None):
        seen.append(offset)
        return original(self, x, y, lr, decay, offset)

    monkeypatch.setattr(heads.LogisticHead, "step", record)
    model = BytePredictor.fit([b"abcab", b"abd"], steps=3, dim=16, batch_size=8)
    assert len(seen) == 3 and all(o is not None and o.shape == (8, 256) for o in seen)
    assert any(np.any(o != 0) for o in seen)
    assert model.memory is not None


def test_byte_features_hash_suffixes_and_drop_padding():
    model = BytePredictor(LogisticHead(16, "l2", classes=256), order=3)
    indices, _ = model.encode([b"wxyz", b"z"])
    assert indices[0].tolist() == [crc32(s) % 16 for s in (b"z", b"yz", b"xyz")]
    assert indices[1].tolist() == [crc32(b"z") % 16, 16, 16]
    x = model.features(indices)
    assert x.shape == (2, 16)
    expected = np.zeros(16, dtype=np.float32)
    expected[crc32(b"z") % 16] = 1 / math.sqrt(3)
    np.testing.assert_array_equal(x[1], expected)


@pytest.mark.skipif(
    os.name != "nt" and not sys.platform.startswith("linux"),
    reason="exclusive rename fallback is implemented for Linux and Windows",
)
def test_fallback_never_replaces_a_file_created_meanwhile(tmp_path, monkeypatch):
    # Another process publishes the same name after the existence check.
    def racing_link(src, dst):
        with open(dst, "wb") as other:
            other.write(b"other writer")
        raise OSError(errno.EOPNOTSUPP, "Operation not supported")

    monkeypatch.setattr(os, "link", racing_link)
    with pytest.raises(FileExistsError):
        EngramAdapter.fit([[1, 2, 3]], vocab_size=10).save_ssd_pretrained(tmp_path)
    assert (tmp_path / "engramer.sqlite3").read_bytes() == b"other writer"
    assert sorted(p.name for p in tmp_path.iterdir()) == ["engramer.sqlite3"]


@pytest.mark.skipif(
    os.name != "nt" and not sys.platform.startswith("linux"),
    reason="exclusive rename fallback is implemented for Linux and Windows",
)
def test_fallback_does_not_publish_partial_file(tmp_path, monkeypatch):
    from engramer import ssd

    adapter = EngramAdapter.fit([[1, 2, 3]], vocab_size=10)
    original = ssd._rename_noreplace

    def no_link(src, dst):
        raise OSError(errno.EOPNOTSUPP, "Operation not supported")

    def inspect(src, target):
        assert not target.exists()
        # The staged file is already a complete database.
        with closing(sqlite3.connect(src)) as db:
            assert db.execute("PRAGMA integrity_check").fetchone() == ("ok",)
            assert db.execute("SELECT count(*) FROM metadata").fetchone() == (1,)
        original(src, target)

    monkeypatch.setattr(os, "link", no_link)
    monkeypatch.setattr(ssd, "_rename_noreplace", inspect)
    adapter.save_ssd_pretrained(tmp_path)
    with SSDMemory.from_pretrained(tmp_path) as reader:
        assert reader.lookup([1, 2]) == adapter.lookup([1, 2])


def test_unsupported_atomic_publish_leaves_no_partial_database(tmp_path, monkeypatch):
    from engramer import ssd

    def no_link(src, dst):
        raise OSError(errno.EOPNOTSUPP, "Operation not supported")

    def no_rename(src, dst):
        raise OSError(errno.ENOTSUP, "No exclusive rename")

    monkeypatch.setattr(os, "link", no_link)
    monkeypatch.setattr(ssd, "_rename_noreplace", no_rename)
    with pytest.raises(OSError, match="exclusive rename"):
        EngramAdapter.fit([[1, 2, 3]], vocab_size=10).save_ssd_pretrained(tmp_path)
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("text", ["room Ｎº42", "room ｎº ４２"])
def test_width_mixed_numero_is_numbering(text):
    assert _negation_feature(text) is False
    assert _negation_feature("not " + text) is True
