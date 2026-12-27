"""Pin the refactored gate fits: ridge, threshold and first-order optimality."""

import numpy as np
import pytest

from engramer import ConfidenceGate, SemanticGate


class Rows:
    def __init__(self, rows, owners):
        self.rows, self.token_ids = rows, [[1]] * owners

    def candidates(self, texts):
        return [self.rows[t] for t in texts]


def data(size, seed=1):
    rng = np.random.default_rng(seed)
    rows, owners = {}, []
    for i in range(60):
        f = rng.normal(size=size)
        f[0] = 1.0
        rows[i] = (int(rng.integers(3)), f.tolist())
        owners.append(int(rng.integers(3)) if rng.random() < 0.6 else None)
    return Rows(rows, 3), list(range(60)), owners


def gradient(gate, index, texts, owners, ridge, zero=()):
    x, y = [], []
    for (winner, f), o in zip(index.candidates(texts), owners, strict=True):
        if winner is not None:
            x.append(f)
            y.append(float(o is not None and o == winner))
    x, y = np.array(x), np.array(y)
    x[:, list(zero)] = 0
    p = 1 / (1 + np.exp(-(x @ gate.weights)))
    return x.T @ (p - y) / len(y) + ridge * gate.weights


@pytest.mark.parametrize("cls", [ConfidenceGate, SemanticGate])
@pytest.mark.parametrize("ridge", [0.01, 0.5])
def test_fit_uses_ridge_and_threshold(cls, ridge):
    index, texts, owners = data(cls.size)
    gate = cls.fit(index, texts, owners, ridge=ridge, threshold=0.7)
    assert gate.threshold == 0.7
    np.testing.assert_allclose(gradient(gate, index, texts, owners, ridge), 0, atol=1e-8)
    other = cls.fit(index, texts, owners, ridge=ridge * 10)
    assert not np.allclose(other.weights, gate.weights)


def test_fit_constrained_uses_ridge_and_threshold():
    index, texts, owners = data(SemanticGate.size)
    gate = SemanticGate.fit_constrained(index, texts, owners, ridge=0.05, threshold=0.65)
    assert gate.threshold == 0.65
    count = SemanticGate.fields.index("log_prototypes")
    dice = SemanticGate.fields.index("lexical_dice")
    zero = [count] + ([dice] if gate.weights[dice] == 0 else [])
    grad = gradient(gate, index, texts, owners, 0.05, zero)
    np.testing.assert_allclose(np.delete(grad, zero), 0, atol=1e-8)
