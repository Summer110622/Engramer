"""Small supervised, L2-regularized logistic confidence gate."""

from __future__ import annotations

import json
from itertools import pairwise
from numbers import Integral, Real
from pathlib import Path

import numpy as np


def _sigmoid(z):
    return np.exp(-np.logaddexp(0, -z))


def _normalize_owners(owners, num_prompts):
    normalized = []
    for o in owners:
        if o is None:
            normalized.append(None)
        elif isinstance(o, Integral) and not isinstance(o, bool) and 0 <= int(o) < num_prompts:
            normalized.append(int(o))
        else:
            raise ValueError("expected one canonical index or None per query")
    return normalized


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
        if (
            isinstance(weights, (str, bytes))
            or isinstance(threshold, (bool, np.bool_))
            or not isinstance(threshold, Real)
        ):
            raise ValueError("invalid gate weights or threshold")  # noqa: TRY004
        raw = np.asarray(weights)
        if raw.dtype.kind not in "iuf":
            raise ValueError("invalid gate weights or threshold")
        self.weights = raw.astype(np.float64)
        self.threshold = float(threshold)
        if (
            self.weights.shape != (self.size,)
            or not np.isfinite(self.weights).all()
            or not 0 < self.threshold < 1
        ):
            raise ValueError("invalid gate weights or threshold")

    @classmethod
    def fit(cls, index, texts, owners, *, ridge=0.01, threshold=0.5):
        if isinstance(texts, str):
            raise TypeError("pass a sequence of questions")
        if (
            isinstance(ridge, (bool, np.bool_))
            or not isinstance(ridge, Real)
            or not np.isfinite(ridge)
            or float(ridge) <= 0
        ):
            raise ValueError("ridge must be finite and positive")
        if (
            isinstance(threshold, (bool, np.bool_))
            or not isinstance(threshold, Real)
            or not np.isfinite(threshold)
            or not 0 < float(threshold) < 1
        ):
            raise ValueError("threshold must lie strictly between 0 and 1")
        ridge = float(ridge)
        texts = list(texts)
        candidates = index.candidates(texts)
        owners = _normalize_owners(owners, len(index.token_ids))
        if len(candidates) != len(owners):
            raise ValueError("expected one canonical index or None per query")
        usable = [
            (f, int(o is not None and o == winner))
            for (winner, f), o in zip(candidates, owners, strict=True)
            if winner is not None
        ]
        if not usable or len({y for _, y in usable}) < 2:
            raise ValueError("gate needs both correct and incorrect eligible routes")
        x = np.array([f for f, _ in usable], dtype=np.float64)
        if x.ndim != 2 or x.shape[1] != cls.size or not np.isfinite(x).all():
            raise ValueError("invalid candidate feature matrix")
        y = np.array([y for _, y in usable], dtype=np.float64)
        w = np.zeros(x.shape[1], dtype=np.float64)

        # Damped Newton, convex objective with overflow-safe binary cross-entropy.
        def objective(v):
            with np.errstate(over="ignore", invalid="ignore"):
                z = x @ v
                if not np.isfinite(z).all():
                    return np.inf
                loss = np.where(y > 0.5, np.logaddexp(0.0, -z), np.logaddexp(0.0, z))
                val = float(np.mean(loss) + ridge * (v @ v) / 2)
            return val if np.isfinite(val) else np.inf

        for _ in range(100):
            with np.errstate(over="ignore", invalid="ignore"):
                p = _sigmoid(x @ w)
                diff = (p - y) / len(y)
                # Scale huge features if x.T @ diff would overflow float64.
                feat_scale = float(np.max(np.abs(x)))
                if feat_scale > 1e140:
                    xs = x / feat_scale
                    grad_dir = xs.T @ diff
                    norm_dir = float(np.linalg.norm(grad_dir))
                    if norm_dir == 0:
                        break
                    step = grad_dir / (norm_dir * feat_scale)
                else:
                    grad = x.T @ diff + ridge * w
                    if not np.isfinite(grad).all() or np.linalg.norm(grad) < 1e-9:
                        break
                    h = (x.T * (p * (1 - p))) @ x / len(y) + ridge * np.eye(len(w))
                    if not np.isfinite(h).all():
                        step = grad / max(float(np.linalg.norm(grad)), 1.0)
                    else:
                        try:
                            step = np.linalg.solve(h, grad)
                        except np.linalg.LinAlgError:
                            step = np.linalg.lstsq(h, grad, rcond=None)[0]
            scale = 1.0
            old = objective(w)
            while scale > 1e-16 and not (objective(w - scale * step) < old):
                scale *= 0.5
            if not (objective(w - scale * step) < old):
                break
            w -= scale * step
        return cls(w, threshold=threshold)

    def calibrated(self, index, texts, owners, *, max_fpr=0.05):
        """Return a copy with a threshold chosen on a separate calibration set.

        Maximize net correct-owner recall subject to false-accept budgets on both
        out-of-scope and wrong-owner routes. Set max_fpr=None to maximize balanced
        accuracy while penalizing wrong-owner routes. Ties prefer fewer false routes
        and then wider score margins. Numeric misses and hard vetoes stay in the
        denominator.
        """
        if isinstance(texts, str):
            raise TypeError("pass a sequence of questions")
        if isinstance(max_fpr, (bool, np.bool_)) or (
            max_fpr is not None
            and (not isinstance(max_fpr, Real) or not 0 <= float(max_fpr) <= 1)
        ):
            raise ValueError("invalid calibration labels or max_fpr")
        if max_fpr is not None:
            max_fpr = float(max_fpr)
        texts = list(texts)
        pairs = index.candidates(texts)
        try:
            owners = _normalize_owners(owners, len(index.token_ids))
        except ValueError as exc:
            raise ValueError("invalid calibration labels or max_fpr") from exc
        if len(pairs) != len(owners):
            raise ValueError("invalid calibration labels or max_fpr")
        n_neg = owners.count(None)
        n_pos = len(owners) - n_neg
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
            if max_fpr is not None and (fp > max_fpr * n_neg or wrong > max_fpr * n_pos):
                break
            cutoff = (upper + lower) / 2
            if not (lower < cutoff < 1) and lower < upper < 1:
                cutoff = upper
            elif cutoff >= 1.0 and lower < 1.0:
                prev = float(np.nextafter(1.0, 0.0))
                if lower < prev < 1.0:
                    cutoff = prev
            if lower < cutoff < 1:
                utility = (
                    (correct - wrong) * n_neg - fp * n_pos
                    if max_fpr is None
                    else correct - wrong
                )
                candidate = (utility, -fp, -wrong, upper - lower, cutoff)
                if best is None or candidate > best:
                    best = candidate
        if best is None:
            raise ValueError("no feasible probability threshold")
        return type(self)(self.weights.copy(), threshold=best[-1])

    def probability(self, features):
        arr = np.asarray(features, dtype=np.float64)
        if arr.shape != (self.size,) or not np.isfinite(arr).all():
            raise ValueError("invalid gate feature vector")
        return float(_sigmoid(arr @ self.weights))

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
        if (
            not isinstance(data, dict)
            or data.get("format") != cls.format_name
            or not isinstance(data.get("weights"), list)
            or any(type(v) not in (int, float) for v in data["weights"])
            or "threshold" not in data
            or type(data["threshold"]) not in (int, float)
        ):
            raise ValueError("unknown gate format")
        return cls(data["weights"], threshold=data["threshold"])
