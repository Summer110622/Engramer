"""Regression tests for superscript separation, subscripts and projection conditioning."""

import numpy as np
import pytest
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast

from engramer import MiniLMEncoder, PromptIndex, SemanticProjection
from engramer.retrieval import _split, _vectors


def _make_tok():
    words = "[PAD] [UNK] what is 103 10 3 badge 007"
    backend = Tokenizer(
        models.WordLevel({w: i for i, w in enumerate(words.split())}, unk_token="[UNK]")
    )
    backend.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    return PreTrainedTokenizerFast(
        tokenizer_object=backend, pad_token="[PAD]", unk_token="[UNK]"
    )


def test_split_separates_adjacent_superscripts_without_shattering_subscripts():
    assert _split("What is 10³?") != _split("What is 103?")
    assert _split("Compute log₁₀(100)")[0] == ("10", "100")
    assert _split("badge ００７") == _split("badge 007")


def test_prompt_index_guards_and_dynamic_encoder_fingerprint():
    tok = _make_tok()
    enc = lambda texts: np.array([[1e-20, 0.0]] * len(texts), dtype=np.float64)
    vecs = _vectors(enc, ["badge 007"])
    np.testing.assert_allclose(vecs, [[1.0, 0.0]], atol=1e-6)

    idx = PromptIndex.fit(["badge 007"], tok, encoder=enc)
    with pytest.raises(TypeError):
        idx.match_many("badge 007")
    with pytest.raises(TypeError):
        idx.candidates("badge 007")
    with pytest.raises(TypeError):
        PromptIndex.fit(["badge 007"], tok, encoder=enc, aliases=["bad"])

    class LocalEncoder(MiniLMEncoder):
        name = "/local/encoder"
        revision = None

        def __init__(self):
            pass

    assert LocalEncoder().fingerprint == "/local/encoder"


def test_semantic_projection_preserves_ridge_at_extreme_scales():
    x = np.array([[1.0, 0.0], [1.0, 1e-6]], dtype=np.float64)
    y = np.array([[1.0, 0.0], [1.0, -1e-6]], dtype=np.float64)
    ridge = 2.0 * np.finfo(float).eps * 2 * float(np.sum(x * x))
    proj = SemanticProjection.fit(x, y, ridge=ridge)
    u, s, vt = np.linalg.svd(x, full_matrices=False)
    ref = np.eye(2) + (vt.T * (s / (s * s + ridge))) @ (u.T @ (y - x))
    np.testing.assert_allclose(proj.matrix, ref.astype(np.float32), atol=1e-6)

    # Ridge regularization must remain active even when singular values exceed 1e150.
    huge_r = SemanticProjection.fit([[1e151, 0.0]], [[2e151, 0.0]], ridge=1e306)
    assert float(huge_r.matrix[0, 0]) == pytest.approx(1.0001, rel=1e-3)

    max_f64 = SemanticProjection.fit(np.full((2, 2), 1e307), np.zeros((2, 2)), ridge=1.0)
    assert np.isfinite(max_f64.matrix).all()
    out = max_f64(np.array([[1e250, 0.0]], dtype=np.float64))
    assert np.isfinite(out).all()
