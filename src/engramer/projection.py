"""Identity-regularized semantic alignment and cosine hard-negative mining."""

from __future__ import annotations

from numbers import Real
from pathlib import Path

import numpy as np
from safetensors import SafetensorError, safe_open
from safetensors.numpy import save_file

_FILE = "semantic_projection.safetensors"
_FORMAT = "engramer-semantic-projection-v1"


def _matrix(values, *, allow_empty=False):
    a = np.asarray(values)
    if a.ndim != 2 or a.dtype.kind not in "iuf" or not a.shape[1]:
        raise ValueError("expected a real matrix with positive width")
    if not allow_empty and not len(a):
        raise ValueError("expected at least one row")
    if not np.isfinite(a).all():
        raise ValueError("matrix must contain only finite values")
    return a


def _normalize(rows, *, require_nonzero=False):
    # Rescale first to keep norms of very small and very large vectors representable.
    scale = np.max(np.abs(rows), axis=1, keepdims=True)
    if require_nonzero and np.any(scale == 0):
        raise ValueError("cosine similarity requires nonzero vectors")
    scaled = rows / np.where(scale == 0, 1, scale)
    lengths = np.linalg.norm(scaled, axis=1, keepdims=True)
    return scaled / np.where(lengths == 0, 1, lengths)


class SemanticProjection:
    """Map row embeddings to canonical embeddings and normalize for cosine retrieval.

    Use the same encoder and preprocessing at training time and inference time.
    Pass unit vectors to fit() if each example should have equal directional weight.
    """

    def __init__(self, matrix):
        w = _matrix(matrix)
        if w.shape[0] != w.shape[1] or np.max(np.abs(w)) > np.finfo(np.float32).max:
            raise ValueError("projection must be a square matrix representable in float32")
        self.matrix = np.array(w, dtype=np.float32, order="C", copy=True)

    @classmethod
    def fit(cls, X, Y, *, ridge=0.1):
        """Minimize ||X W - Y||²_F + ridge ||W - I||²_F on aligned embedding pairs."""
        x = _matrix(X).astype(np.float64, copy=False)
        y = _matrix(Y).astype(np.float64, copy=False)
        if x.shape != y.shape:
            raise ValueError("X and Y must have identical shapes")
        if isinstance(ridge, bool) or not isinstance(ridge, Real):
            raise ValueError("ridge must be a positive real scalar")  # noqa: TRY004
        ridge = float(ridge)
        if not np.isfinite(ridge) or ridge <= 0:
            raise ValueError("ridge must be finite and positive")

        # Scale (X, Y, sqrt(ridge)) jointly when entries exceed 1e140 so y - x,
        # SVD and ridge weighting stay exact without float64 overflow.
        n, d = x.shape
        peak = max(float(np.max(np.abs(x))), float(np.max(np.abs(y))))
        sqrt_ridge = float(np.sqrt(ridge))
        if peak > 1e140 or sqrt_ridge > 1e140:
            scale = max(peak, sqrt_ridge)
            xs = x / scale
            ys = y / scale
            sr = sqrt_ridge / scale
            u, s, vt = np.linalg.svd(xs, full_matrices=False)
            m = np.maximum(s, sr)
            inv = np.where(
                m == 0,
                0.0,
                (s / np.where(m == 0, 1.0, m))
                / (
                    np.where(m == 0, 1.0, m)
                    * (
                        (s / np.where(m == 0, 1.0, m)) ** 2
                        + (sr / np.where(m == 0, 1.0, m)) ** 2
                    )
                ),
            )
            delta = (vt.T * inv) @ (u.T @ (ys - xs))
            return cls(np.eye(d) + delta)

        residual = y - x
        norm_sq = float(np.sum(x * x))
        if norm_sq > 0 and ridge <= np.sqrt(np.finfo(float).eps) * max(n, d) * norm_sq:
            u, s, vt = np.linalg.svd(x, full_matrices=False)
            m = np.maximum(s, sqrt_ridge)
            s_m = s / m
            r_m = sqrt_ridge / m
            inv = (s_m / m) / (s_m * s_m + r_m * r_m)
            delta = (vt.T * inv) @ (u.T @ residual)
        elif n < d:
            delta = x.T @ np.linalg.solve(x @ x.T + ridge * np.eye(n), residual)
        else:
            delta = np.linalg.solve(x.T @ x + ridge * np.eye(d), x.T @ residual)
        return cls(np.eye(d) + delta)

    def __call__(self, X):
        """Return normalized float32 rows. A zero result stays zero."""
        x = _matrix(X, allow_empty=True).astype(np.float64, copy=False)
        if x.shape[1] != self.matrix.shape[0]:
            raise ValueError("input width differs from projection width")
        if not len(x):
            return np.empty_like(x, dtype=np.float32)
        scale = np.max(np.abs(x), axis=1, keepdims=True)
        scaled = x / np.where(scale == 0, 1.0, scale)
        projected = scaled @ self.matrix.astype(np.float64)
        return _normalize(_matrix(projected, allow_empty=True)).astype(np.float32)

    def save_pretrained(self, directory):
        path = Path(directory)
        path.mkdir(parents=True, exist_ok=True)
        save_file({"matrix": self.matrix}, path / _FILE, metadata={"format": _FORMAT})

    @classmethod
    def from_pretrained(cls, directory):
        try:
            with safe_open(Path(directory) / _FILE, framework="numpy") as f:
                if (f.metadata() or {}).get("format") != _FORMAT or list(f.keys()) != [
                    "matrix"
                ]:
                    raise ValueError("unrecognized semantic projection")
                w = f.get_tensor("matrix")
        except SafetensorError as exc:
            raise ValueError("invalid semantic projection file") from exc
        if w.dtype != np.float32:
            raise ValueError("expected a float32 projection")
        return cls(w)


def mine_hard_negatives(positives, negatives, *, k=8):
    """Select up to k distinct negative row indices by maximum cosine to any positive.

    Equal scores preserve input order. Supply examples from the eligible entity/ID
    bucket and keep evaluation queries out of both matrices.
    """
    if isinstance(k, bool) or not isinstance(k, (int, np.integer)) or k < 0:
        raise ValueError("k must be a nonnegative integer")
    p = _matrix(positives)
    n = _matrix(negatives, allow_empty=True)
    if p.shape[1] != n.shape[1]:
        raise ValueError("positive and negative widths must match")
    p = _normalize(p.astype(np.float64, copy=False), require_nonzero=True)
    # Keep the cosine workspace bounded even for a large pool or many positives.
    scores = np.full(len(n), -np.inf)
    for i in range(0, len(n), 1024):
        block = n[i : i + 1024].astype(np.float64, copy=False)
        block = _normalize(block, require_nonzero=True)
        best = scores[i : i + len(block)]
        for j in range(0, len(p), 512):
            cos = block @ p[j : j + 512].T
            np.maximum(best, cos.max(axis=1), out=best)
    return np.argsort(-scores.clip(-1, 1), kind="stable")[: int(k)].astype(np.int64)
