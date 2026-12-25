"""Regression tests for wrong-owner calibration accounting, 1-ULP cutoffs and JSON guards."""

import json

import numpy as np
import pytest

from engramer import ConfidenceGate


class _StubIndex:
    def __init__(self, n_prompts, mapping):
        self.token_ids = [[i, i + 1] for i in range(n_prompts)]
        self._mapping = mapping

    def candidates(self, texts):
        return [self._mapping[t] for t in texts]


def test_calibrated_rejects_wrong_owner_routes_and_handles_one_ulp_gaps():
    mapping = {
        "pos_hi": (0, [1.0, 2.0, 0.0, 0.0, 0.0]),
        "pos_lo": (0, [1.0, -0.5, 0.0, 0.0, 0.0]),
        "wrong": (1, [1.0, 0.5, 0.0, 0.0, 0.0]),
        "neg": (0, [1.0, -2.0, 0.0, 0.0, 0.0]),
    }
    idx = _StubIndex(2, mapping)
    gate = ConfidenceGate([0.0, 1.0, 0.0, 0.0, 0.0], threshold=0.5)
    texts = ["pos_hi", "pos_lo"] + ["wrong"] * 30 + ["neg"] * 20
    owners = [np.int64(0), np.int64(0)] + [0] * 30 + [None] * 20

    strict = gate.calibrated(idx, texts, owners, max_fpr=0.05)
    balanced = gate.calibrated(idx, texts, owners, max_fpr=None)
    p_wrong = gate.probability(mapping["wrong"][1])
    assert strict.threshold > p_wrong
    assert balanced.threshold > p_wrong

    # 1-ULP separation near 1.0 must still find a valid cutoff.
    hi_z = 36.7
    lo_z = 36.0
    ulp_idx = _StubIndex(
        1, {"p": (0, [0.0, hi_z, 0.0, 0.0, 0.0]), "n": (0, [0.0, lo_z, 0.0, 0.0, 0.0])}
    )
    cal_ulp = gate.calibrated(ulp_idx, ["p", "n"], [0, None], max_fpr=0.0)
    assert gate.probability([0.0, hi_z, 0.0, 0.0, 0.0]) >= cal_ulp.threshold
    assert gate.probability([0.0, lo_z, 0.0, 0.0, 0.0]) < cal_ulp.threshold


def test_gate_fit_extreme_features_and_strict_checkpoint_validation(tmp_path):
    mapping = {
        "a": (0, [1.0, 1e160, 0.0, 0.0, 0.0]),
        "b": (0, [1.0, -1e160, 0.0, 0.0, 0.0]),
    }
    idx = _StubIndex(1, mapping)
    gate = ConfidenceGate.fit(idx, ["a", "b"], [np.int64(0), None])
    assert np.isfinite(gate.weights).all()
    assert gate.weights[1] > 0

    for bad_payload in (
        {"format": ConfidenceGate.format_name, "weights": [0.0] * 5},
        {"format": ConfidenceGate.format_name, "weights": [True] * 5, "threshold": 0.5},
        {"format": ConfidenceGate.format_name, "weights": [0.0] * 5, "threshold": "0.5"},
    ):
        (tmp_path / ConfidenceGate.filename).write_text(
            json.dumps(bad_payload), encoding="utf-8"
        )
        with pytest.raises(ValueError):
            ConfidenceGate.from_pretrained(tmp_path)
    with pytest.raises(ValueError):
        ConfidenceGate([True] * 5)
    with pytest.raises(ValueError):
        ConfidenceGate([0.0] * 5, threshold="0.5")
