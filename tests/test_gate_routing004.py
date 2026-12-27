"""Offline routing and generation checks for the opt-in constrained gate."""

import numpy as np
import torch
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast

from engramer import EngramAdapter, SemanticGate, SemanticIndex


def encode(texts):
    vectors = []
    for text in texts:
        words = text.split()
        if "either" in words:
            vectors.append([1, 1])  # Exact tie between color and date.
        elif "date" in words:
            vectors.append([0, 1])
        else:
            vectors.append([1, 0])  # Also confuses unrelated and wrong-attribute queries.
    return np.asarray(vectors, dtype=np.float32)


def test_constrained_gate_routes_held_out_queries_and_skips_miss_correction():
    words = (
        "[PAD] [UNK] badge color date 007 008 is what tell show display estimate "
        "weather repair size cost weight age either amber blue dawn noon rainfall"
    )
    vocab = {word: i for i, word in enumerate(words.split())}
    backend = Tokenizer(models.WordLevel(vocab, unk_token="[UNK]"))
    backend.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    tok = PreTrainedTokenizerFast(
        tokenizer_object=backend, pad_token="[PAD]", unk_token="[UNK]", padding_side="left"
    )
    prompts = [
        "badge color 007 is",
        "badge date 007 is",
        "badge color 008 is",
        "badge date 008 is",
    ]
    # Correlate prototype count with correctness in fit only, without changing
    # dense similarity or owner gap between the two buckets.
    aliases = [f"{chr(97 + i // 26)}{chr(97 + i % 26)} badge color 008 is" for i in range(64)]
    index = SemanticIndex.fit(prompts, tok, encoder=encode, aliases={2: aliases}, project=False)
    train = [
        "what badge color 008 is",
        "tell badge color 008 is",
        "rainfall 007 is",
        "badge size 007 is",
        "badge cost 007 is",
    ]
    owners = [2, 2, None, None, None]
    legacy = SemanticGate.fit(index, train, owners)
    constrained = SemanticGate.fit_constrained(index, train, owners)

    positives = ["show badge color 007 is", "display badge color 008 is"]
    unrelated = ["estimate weather 008 is", "repair 008 is"]
    ties = ["either 007 is", "either 008 is"]
    wrong_attribute = ["badge age 008 is", "badge weight 008 is"]
    probes = positives + unrelated + ties + wrong_attribute
    assert set(train).isdisjoint(probes)
    assert [owner for owner, _ in index.candidates(probes)] == [0, 2, 2, 2, None, None, 2, 2]

    def counts(gate):
        routes = index.match_many(probes, gate=gate)
        return {
            "correct positives": sum(
                route == owner for route, owner in zip(routes[:2], [0, 2], strict=True)
            ),
            "unrelated accepts": sum(route is not None for route in routes[2:4]),
            "tie accepts": sum(route is not None for route in routes[4:6]),
            "wrong-attribute accepts": sum(route is not None for route in routes[6:]),
        }

    assert counts(legacy) == {
        "correct positives": 1,
        "unrelated accepts": 2,
        "tie accepts": 0,
        "wrong-attribute accepts": 2,
    }
    assert counts(constrained) == {
        "correct positives": 2,
        "unrelated accepts": 0,
        "tie accepts": 0,
        "wrong-attribute accepts": 0,
    }

    answers = [vocab[word] for word in ("amber", "dawn", "blue", "noon")]
    memory = EngramAdapter.fit(
        [ids + [answer] for ids, answer in zip(index.token_ids, answers, strict=True)],
        vocab_size=len(tok),
    )
    inputs = tok(probes, padding=True, return_tensors="pt").input_ids
    # These misses have memorized suffixes, so a fallback lookup would modify logits.
    assert all(memory.lookup(row.tolist()) for row in inputs[2:])
    base = torch.linspace(-0.01, 0.01, len(probes) * len(tok)).reshape(len(probes), -1)
    before = base.clone()
    processor = index.logits_processor(memory, inputs, tokenizer=tok, gate=constrained)
    corrected = processor(inputs, base)
    assert corrected[:2].argmax(dim=1).tolist() == [answers[0], answers[2]]
    torch.testing.assert_close(corrected[2:], before[2:], rtol=0, atol=0)
