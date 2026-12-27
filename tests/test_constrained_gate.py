"""Check the semantic fit against the optimality conditions, including active bounds."""

import numpy as np
import pytest

from engramer import SemanticGate

COUNT = SemanticGate.fields.index("log_prototypes")
DICE = SemanticGate.fields.index("lexical_dice")


class Candidates:
    token_ids = ((1,),)

    def candidates(self, rows):
        return [(0, row) for row in rows]


def test_archived_gate_keeps_signed_weights_and_score(tmp_path):
    # Frozen v003/office/semantic_gate.json, including both negative coefficients.
    (tmp_path / "semantic_gate.json").write_text(
        """{"format": "engramer-semantic-gate-1", "threshold": 0.8971189263262613,
        "weights": [-0.33225851070238716, 0.6924941144421528, 0.8757276841707858,
        0.733205210188898, -0.040711095746737806, 0.733205210188898,
        -0.9603506156547879, -0.7544625223540136, 0.00795618553694535,
        -0.33225851070238716, 1.796659340941824, 2.985015102895039,
        -1.0041909423868127, -0.33225851070241547]}""",
        encoding="utf-8",
    )
    gate = SemanticGate.from_pretrained(tmp_path)
    assert gate.weights[COUNT] < 0 and gate.weights[DICE] < 0
    row = [1, 0.8, 0.75, 0.3, -1, 1.8, np.log(4), 0.9, 0, 0.5, 0.5, 0.5, 0, 0]
    assert gate.probability(row) == pytest.approx(0.9354349058390088, abs=1e-12)
    calibrated = gate.calibrated(Candidates(), [row, np.zeros(14)], [0, None], max_fpr=0)
    calibrated.save_pretrained(tmp_path)
    loaded = SemanticGate.from_pretrained(tmp_path)
    np.testing.assert_array_equal(loaded.weights, gate.weights)
    assert loaded.probability(row) == gate.probability(row)


@pytest.mark.parametrize("positive_overlap", [False, True])
def test_constrained_optimum_and_count_invariance(positive_overlap, tmp_path):
    x = np.zeros((6, SemanticGate.size))
    x[:, 0] = 1
    x[:, 1] = [0.6, 0.9, 0.8, 0.7, 0.5, 0.4]
    x[:, COUNT] = np.log1p([2, 2, 3, 7, 8, 9])
    x[:, DICE] = [0.7, 0.8, 0.9, 0.3, 0.2, 0.1]
    if not positive_overlap:
        x[:, DICE] = 1 - x[:, DICE]
    labels = [0] * 3 + [None] * 3
    index = Candidates()
    ridge = 0.04
    old = SemanticGate.fit(index, x, labels, ridge=ridge)
    assert old.weights[COUNT] < 0
    original = x.copy()
    gate = SemanticGate.fit_constrained(index, x, labels, ridge=ridge)
    np.testing.assert_array_equal(x, original)
    w = gate.weights
    assert w[COUNT] == 0
    y = np.array([1, 1, 1, 0, 0, 0])
    p = np.array([gate.probability(row) for row in x])
    grad = x.T @ (p - y) / len(y) + ridge * w
    if positive_overlap:
        assert w[DICE] > 0
        assert abs(grad[DICE]) < 1e-8
    else:
        assert w[DICE] == 0 and grad[DICE] > 0
    np.testing.assert_allclose(np.delete(grad, [COUNT, DICE]), 0, atol=1e-8)

    changed = x.copy()
    changed[:, COUNT] = np.log1p(100)
    refit = SemanticGate.fit_constrained(index, changed, labels, ridge=ridge)
    np.testing.assert_array_equal(refit.weights, w)
    cal = x[[0, 5]].copy()
    cal[:, 1] = [0.95, 0.3]
    calibrated = gate.calibrated(index, cal, [0, None], max_fpr=0)
    calibrated.save_pretrained(tmp_path)
    loaded = SemanticGate.from_pretrained(tmp_path)
    assert loaded.threshold == calibrated.threshold
    np.testing.assert_array_equal(loaded.weights, w)
    assert [loaded.probability(row) for row in changed] == list(p)
    old.save_pretrained(tmp_path)
    np.testing.assert_array_equal(SemanticGate.from_pretrained(tmp_path).weights, old.weights)


def test_constrained_fit_rejects_invalid_training_data():
    fit = SemanticGate.fit_constrained
    index = Candidates()
    x = np.zeros((2, SemanticGate.size))
    with pytest.raises(ValueError, match="ridge"):
        fit(index, x, [0, None], ridge=0)
    with pytest.raises(ValueError, match="both correct and incorrect"):
        fit(index, x, [0, 0])
    with pytest.raises(ValueError, match="semantic gate features"):
        fit(index, x[:, :5], [0, None])
    x[0, COUNT] = np.nan
    with pytest.raises(ValueError, match="finite"):
        fit(index, x, [0, None])


def test_constrained_fit_rejects_nonstationary_solution(monkeypatch):
    x = np.zeros((4, SemanticGate.size))
    x[:, 0] = 1
    x[:2, DICE] = 1
    monkeypatch.setattr(
        SemanticGate, "_solve", staticmethod(lambda x, y, r: np.zeros(x.shape[1]))
    )
    with pytest.raises(ValueError, match="did not converge"):
        SemanticGate.fit_constrained(Candidates(), x, [0, 0, None, None])


def test_ill_conditioned_fit_has_actionable_error():
    x = np.ones((6, SemanticGate.size))
    x[3:, 1:] = 0
    with pytest.raises(ValueError, match="increase ridge"):
        SemanticGate.fit_constrained(Candidates(), x, [0] * 3 + [None] * 3, ridge=1e-20)
