"""Small supervised, L2-regularized logistic confidence gate."""

from __future__ import annotations

import json
from itertools import pairwise
from pathlib import Path

import numpy as np


def _sigmoid(z):
    return np.exp(-np.logaddexp(0, -z))


class ConfidenceGate:
    """Learn P(correct route | retrieval features) from labeled queries.

    Labels are canonical prompt indices or None for out-of-scope queries.
    Train on separate queries from those used to fit prototypes or evaluate.
    A missing bucket, negative winner, or tied winner is always rejected.
    """

    size = 5
    filename = "confidence_gate.json"
    format_name = "engramer-gate-1"

    def __init__(self, weights, *, threshold=0.5):
        self.weights = np.asarray(weights, dtype=np.float64)
        self.threshold = float(threshold)
        if (
            self.weights.shape != (self.size,)
            or not np.isfinite(self.weights).all()
            or not 0 < self.threshold < 1
        ):
            raise ValueError("invalid gate weights or threshold")

    @classmethod
    def fit(cls, index, texts, owners, *, ridge=0.01, threshold=0.5):
        x, y = cls._training_data(index, texts, owners, ridge)
        return cls(cls._solve(x, y, ridge), threshold=threshold)

    @staticmethod
    def _training_data(index, texts, owners, ridge):
        if not np.isfinite(ridge) or ridge <= 0:
            raise ValueError("ridge must be finite and positive")
        candidates = index.candidates(texts)
        owners = list(owners)
        if len(candidates) != len(owners) or any(
            o is not None and (type(o) is not int or not 0 <= o < len(index.token_ids))
            for o in owners
        ):
            raise ValueError("expected one canonical index or None per query")
        usable = [
            (f, int(o is not None and o == winner))
            for (winner, f), o in zip(candidates, owners)
            if winner is not None
        ]
        if not usable or len({y for _, y in usable}) < 2:
            raise ValueError("gate needs both correct and incorrect eligible routes")
        x = np.array([f for f, _ in usable], dtype=np.float64)
        y = np.array([y for _, y in usable], dtype=np.float64)
        return x, y

    @staticmethod
    def _solve(x, y, ridge):
        w = np.zeros(x.shape[1])

        # Damped Newton, convex objective including a small intercept penalty.
        def objective(v):
            z = x @ v
            return np.mean(np.logaddexp(0, z) - y * z) + ridge * (v @ v) / 2

        for _ in range(100):
            p = _sigmoid(x @ w)
            grad = x.T @ (p - y) / len(y) + ridge * w
            if np.linalg.norm(grad) < 1e-9:
                break
            h = (x.T * (p * (1 - p))) @ x / len(y) + ridge * np.eye(len(w))
            step = np.linalg.solve(h, grad)
            scale = 1.0
            old = objective(w)
            while scale > 1e-8 and objective(w - scale * step) > old:
                scale *= 0.5
            w -= scale * step
        return w

    def calibrated(self, index, texts, owners, *, max_fpr=0.05):
        """Return a copy with a threshold chosen on a separate calibration set.

        Maximize correct-owner recall subject to a budget on out-of-scope accepts.
        Set max_fpr=None to maximize balanced accuracy (correct recall minus FPR).
        Ties prefer fewer false routes and then the widest distance to nearby scores.
        Numeric misses and hard vetoes stay in the denominator.
        """
        if isinstance(texts, str):
            raise TypeError("pass a sequence of questions")
        texts = list(texts)
        pairs = index.candidates(texts)
        owners = list(owners)
        if (
            (max_fpr is not None and not 0 <= max_fpr <= 1)
            or len(pairs) != len(owners)
            or any(
                o is not None and (type(o) is not int or not 0 <= o < len(index.token_ids))
                for o in owners
            )
        ):
            raise ValueError("invalid calibration labels or max_fpr")
        n_neg = owners.count(None)
        if not 0 < n_neg < len(owners):
            raise ValueError("calibration needs positive and negative examples")
        # Group equal scores before computing cutoffs, never split tied examples.
        scores = {}
        trusted = getattr(index, "_trusted", None)
        for text, (winner, features), expected in zip(texts, pairs, owners, strict=True):
            if winner is None:
                continue
            score = 1.0 if trusted and trusted(text, winner) else self.probability(features)
            counts = scores.setdefault(score, [0, 0, 0])
            counts[0 if winner == expected else 1 if expected is None else 2] += 1
        boundaries = sorted({0.0, 1.0, *scores}, reverse=True)
        total = np.zeros(3, dtype=np.int64)
        best = None
        for upper, lower in pairwise(boundaries):
            total += scores.get(upper, [0, 0, 0])
            correct, fp, wrong = total
            if max_fpr is not None and fp > max_fpr * n_neg:
                break
            cutoff = (upper + lower) / 2
            if lower < cutoff < 1:
                utility = (
                    correct * n_neg - fp * (len(owners) - n_neg) if max_fpr is None else correct
                )
                candidate = (utility, -fp, -wrong, upper - lower, cutoff)
                if best is None or candidate > best:
                    best = candidate
        if best is None:
            raise ValueError("no feasible probability threshold")
        return type(self)(self.weights.copy(), threshold=best[-1])

    def probability(self, features):
        return float(_sigmoid(np.asarray(features) @ self.weights))

    def save_pretrained(self, directory):
        path = Path(directory)
        path.mkdir(parents=True, exist_ok=True)
        (path / self.filename).write_text(
            json.dumps(
                {
                    "format": self.format_name,
                    "weights": self.weights.tolist(),
                    "threshold": self.threshold,
                }
            ),
            encoding="utf-8",
        )

    @classmethod
    def from_pretrained(cls, directory):
        data = json.loads((Path(directory) / cls.filename).read_text(encoding="utf-8"))
        if data["format"] != cls.format_name:
            raise ValueError("unknown gate format")
        return cls(data["weights"], threshold=data["threshold"])
