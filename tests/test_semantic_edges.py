"""Regression tests for asymmetric projection, reloaded digit Scope vetoes and contrast focus."""

import numpy as np
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast

from engramer import Scope, SemanticGate, SemanticIndex
from engramer.semantic import _NEGATION, _contains, _focus, _normalize


def _tok():
    words = "[PAD] [UNK] canon alpha beta host 6 2 standard enterprise policy what is 103"
    backend = Tokenizer(
        models.WordLevel({w: i for i, w in enumerate(words.split())}, unk_token="[UNK]")
    )
    backend.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    return PreTrainedTokenizerFast(
        tokenizer_object=backend, pad_token="[PAD]", unk_token="[UNK]"
    )


def test_asymmetric_projection_routes_both_paraphrases_and_verbatim_canonicals():
    emb = {
        "canon alpha": [1.0, 0.0],
        "canon beta": [0.0, 1.0],
        "query alpha": [0.0, 1.0],
        "query beta": [-1.0, 0.0],
    }
    idx = SemanticIndex.fit(
        ["canon alpha", "canon beta"],
        _tok(),
        encoder=lambda texts: np.array([emb[t] for t in texts], dtype=np.float32),
        projection_pairs=[("query alpha", 0), ("query beta", 1)],
        ridge=1e-4,
        preserve_canonical=True,
    )
    assert idx.match_many(["canon alpha", "canon beta"], threshold=0.55) == [0, 1]
    assert [w for w, _ in idx.candidates(["query alpha", "query beta"])] == [0, 1]


def test_digit_bearing_scope_survives_reload_and_handles_subscripts(tmp_path):
    tok = _tok()
    ones = lambda texts: np.ones((len(texts), 3), dtype=np.float32)
    ones.fingerprint = "ones-test"

    idx_digit = SemanticIndex.fit(
        ["host 6", "host 2"],
        tok,
        encoder=ones,
        scopes=[
            Scope(entity=("host",), exclude=("ipv6",), mismatch_penalty=np.float32(0.4)),
            Scope(entity=("host",), conflicts=("oauth2",), mismatch_penalty=np.float32(0.4)),
        ],
        project=False,
    )
    idx_digit.save_pretrained(tmp_path)
    reloaded = SemanticIndex.from_pretrained(tmp_path, tokenizer=tok, encoder=ones)
    assert reloaded.match("host 6") == 0
    assert reloaded.match("host ipv6") is None
    assert reloaded.match("host 2") == 1
    assert reloaded.match("host oauth2") is None
    _, feat_no2 = reloaded.candidates(["host NO2"])[0]
    assert feat_no2[SemanticGate.fields.index("negation")] == 0.0
    assert not _contains(_normalize("measure NO₂"), _NEGATION)
    assert _contains(_normalize("measure CO₂"), ("co2",))

    # Pre-argmax veto masking and per-owner mismatch_penalty in multi-schema bucket.
    emb = {
        "standard policy": [0.98, 0.20],
        "enterprise policy": [0.95, 0.31],
        "tell me enterprise policy": [0.97, 0.24],
    }
    idx_multi = SemanticIndex.fit(
        ["standard policy", "enterprise policy"],
        tok,
        encoder=lambda texts: np.array([emb[t] for t in texts], dtype=np.float32),
        scopes=[
            Scope(exclude=("enterprise",), mismatch_penalty=0.5),
            Scope(entity=("enterprise",), mismatch_penalty=0.5),
        ],
        project=False,
    )
    assert idx_multi.match_many(["tell me enterprise policy"], threshold=0.5, margin=0.01) == [
        1
    ]

    # Superscript '10³' must not spoof preserve_canonical=True on '103'.
    idx_canon = SemanticIndex.fit(
        ["what is 103"], tok, encoder=ones, project=False, preserve_canonical=True
    )
    strict_gate = SemanticGate([-100.0] + [0.0] * 13, threshold=0.99)
    assert idx_canon.match_many(["what is 10³"], gate=strict_gate) == [None]


def test_unicode_boundaries_and_bilingual_contrast_focus():
    assert not _contains("résumé", ("sum",))
    assert not _contains("wifiパスワードは？", ("パス",))
    assert not _contains("ケーブルをつないでください", _NEGATION)
    assert _contains("変更しないでください", _NEGATION)

    assert "ケース" in _focus("ケースの色は、バッジではなく何色ですか？")
    assert _focus("A、B、CではなくD") == "A、B D"
    assert _focus("パリ、ロンドンではなく") == "パリ"
    assert _focus("ロンドンを除いて") == ""
    assert _focus("not billing. check shipping, please") == "check shipping, please"
    assert "case" not in _focus("what color is the badge rather than the case")
    assert _focus("not st. louis, give me chicago") == "give me chicago"
