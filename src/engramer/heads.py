"""Gradient-trained binary and multiclass heads. NumPy is the default backend."""

from __future__ import annotations

import math
from collections.abc import Iterable
from zlib import crc32

import numpy as np

from .adapter import EngramAdapter


def _positive_int(value, name):
    if type(value) is not int or value < 1:
        raise ValueError(f"{name} must be a positive integer")


class LogisticHead:
    """Binary regression without an intercept, or multiclass regression with a bias.

    Use NumPy arrays by default. Supplying a PyTorch device selects tensors.
    Each step uses the mean data gradient over its entire input. The penalty is
    lambda/2 times squared parameter norm, or lambda times L1 for the proximal
    baseline. Biases and fixed logit offsets are never regularized.
    """

    def __init__(
        self, dim, kind="quadratic", *, classes=1, alpha=2.0, noise=0.25, seed=0, device=None
    ):
        if kind not in ("quadratic", "l1", "l2"):
            raise ValueError("kind must be quadratic, l1 or l2")
        _positive_int(dim, "dim")
        _positive_int(classes, "classes")
        if not (0 < alpha < math.inf and 0 <= noise < math.inf):
            raise ValueError("invalid initialization scale or noise")
        self.kind = kind
        self.dim = dim
        self.device = device
        shape = (dim,) if classes == 1 else (classes, dim)
        if device is None:
            rng = np.random.default_rng(seed)
            self.bias = None if classes == 1 else np.zeros(classes, dtype=np.float32)
            if kind == "quadratic":
                self.u, self.v = (
                    (alpha * np.exp(noise * rng.standard_normal(shape))).astype(np.float32)
                    for _ in range(2)
                )
            else:
                self.w = np.zeros(shape, dtype=np.float32)
        else:
            import torch

            self.bias = None if classes == 1 else torch.zeros(classes, device=device)
            if kind == "quadratic":
                generator = torch.Generator().manual_seed(seed)
                # Seed the two independent draws on CPU for identical starts on CUDA.
                self.u, self.v = (
                    (alpha * torch.exp(noise * torch.randn(shape, generator=generator))).to(
                        device
                    )
                    for _ in range(2)
                )
            else:
                self.w = torch.zeros(shape, device=device)

    @property
    def weight(self):
        if self.kind == "quadratic":
            return self.u * self.u - self.v * self.v
        return self.w

    def logits(self, x, offset=None):
        if self.device is None:
            if self.bias is None:
                scores = x @ self.weight
            else:
                # Small batches of sparse rows do not benefit from a threaded GEMM.
                scores = np.einsum("...d,cd->...c", x, self.weight) + self.bias
        else:
            from torch.nn.functional import linear

            scores = linear(x, self.weight, self.bias)
        if offset is None:
            return scores
        if offset.shape != scores.shape:
            raise ValueError("offset must match logits shape")
        return scores + offset

    def step(self, x, y, lr, decay, offset=None):
        """Update in place. Targets are ±1 for binary or class indices for softmax."""
        if not (0 < lr < math.inf and 0 <= decay < math.inf):
            raise ValueError("expected a positive learning rate and non-negative decay")
        if y.ndim != 1 or not len(y) or x.shape != (len(y), self.dim):
            raise ValueError("expected a nonempty batch and one label per row")
        if self.bias is None:
            # Convert before comparing with -1 or negating unsigned labels.
            if self.device is None:
                if y.dtype.kind not in "iufb":
                    raise ValueError("binary targets must be real numbers")
                y = y.astype(np.float32, copy=False)
            else:
                if y.is_complex():
                    raise ValueError("binary targets must be real numbers")
                y = y.float()
            if not ((y == -1) | (y == 1)).all():
                raise ValueError("binary targets must be -1 or +1")
        elif not ((y >= 0) & (y < len(self.bias))).all():
            raise ValueError("class index out of range")

        if self.device is None:
            scores = self.logits(x, offset)
            if self.bias is None:
                error = -y * np.exp(-np.logaddexp(0, y * scores))
            else:
                if y.dtype.kind not in "iu":
                    raise ValueError("expected integer class indices")
                error = np.exp(scores - scores.max(axis=1, keepdims=True))
                error /= error.sum(axis=1, keepdims=True)
                error[np.arange(len(y)), y] -= 1
            self._update(x, error, lr, decay)
        else:
            import torch

            with torch.no_grad():
                scores = self.logits(x, offset)
                if self.bias is None:
                    error = -y * torch.sigmoid(-y * scores)
                else:
                    if y.dtype != torch.long:
                        raise ValueError("expected int64 class indices")
                    error = scores.softmax(dim=1)
                    error.scatter_add_(1, y[:, None], -torch.ones_like(scores[:, :1]))
                self._update(x, error, lr, decay)

    def _update(self, x, error, lr, decay):
        if self.bias is None:
            g = (x.T @ error) / len(error)
        else:
            if self.device is None:
                g = np.einsum("nc,nd->cd", error, x) / len(error)
                self.bias -= lr * error.mean(axis=0)
            else:
                g = (error.T @ x) / len(error)
                self.bias.add_(error.mean(dim=0), alpha=-lr)
        if self.kind == "quadratic":
            # Both branches use the same pre-update gradient.
            self.u *= 1 - lr * decay - (2 * lr) * g
            self.v *= 1 - lr * decay + (2 * lr) * g
        elif self.kind == "l2":
            self.w *= 1 - lr * decay
            if self.device is None:
                self.w -= lr * g
            else:
                self.w.add_(g, alpha=-lr)
        elif self.device is None:
            w = self.w - lr * g
            self.w = np.sign(w) * np.maximum(np.abs(w) - lr * decay, 0)
        else:
            from torch.nn.functional import softshrink

            self.w = softshrink(self.w - lr * g, lambd=lr * decay)

    def effective_features(self):
        """Participation ratio across coefficients. An all-zero head counts as zero."""
        w = self.weight.astype(np.float64) if self.device is None else self.weight.double()
        norm2 = (w * w).sum().item()
        return abs(w).sum().item() ** 2 / norm2 if norm2 else 0.0


class BytePredictor:
    """Causal next-byte prediction from hashed suffixes and Engramer memory."""

    def __init__(self, head: LogisticHead, order: int = 3, memory: EngramAdapter | None = None):
        _positive_int(order, "order")
        if head.bias is None or len(head.bias) != 256:
            raise ValueError("expected 256 output classes")
        if memory is not None and (
            memory.config.vocab_size != 256 or memory.config.max_order > order
        ):
            raise ValueError("memory must use bytes and fit within the suffix order")
        self.head = head
        self.order = order
        self.memory = memory

    @classmethod
    def fit(
        cls,
        documents: Iterable[bytes | str],
        *,
        dim: int = 512,
        order: int = 3,
        steps: int = 200,
        batch_size: int = 64,
        lr: float = 0.025,
        decay: float = 0.001,
        alpha: float = 2.0,
        noise: float = 0.0,
        seed: int = 0,
        device=None,
    ) -> BytePredictor:
        """Fit a quadratic head on top of a frozen EngramAdapter.

        Strings use UTF-8. Each minibatch samples uniformly over transitions,
        never across documents. Equal starting factors give zero initial head
        logits so the memory supplies the initial prediction.
        """
        _positive_int(steps, "steps")
        _positive_int(batch_size, "batch_size")
        _positive_int(order, "order")
        if isinstance(documents, (str, bytes, bytearray)):
            raise TypeError("pass a collection of documents")
        docs = []
        for doc in documents:
            if isinstance(doc, str):
                doc = doc.encode()
            if not isinstance(doc, bytes):
                raise TypeError("expected bytes or text documents")
            if len(doc) > 1:
                docs.append(doc)
        if not docs:
            raise ValueError("need at least one document with two or more bytes")
        head = LogisticHead(
            dim, classes=256, alpha=alpha, noise=noise, seed=seed, device=device
        )
        memory = EngramAdapter.fit(docs, vocab_size=256, min_order=1, max_order=order)
        model = cls(head, order, memory)
        rng = np.random.default_rng(seed)
        ends = np.cumsum([len(doc) - 1 for doc in docs])
        starts = np.r_[0, ends[:-1]]
        for _ in range(steps):
            ids = rng.integers(ends[-1], size=batch_size)
            owners = np.searchsorted(ends, ids, side="right")
            positions = ids - starts[owners] + 1
            prefixes, labels = [], []
            for owner, i in zip(owners, positions):
                prefixes.append(docs[owner][max(0, i - order) : i])
                labels.append(docs[owner][i])
            indices, offset = model.encode(prefixes)
            y = np.asarray(labels) if device is None else indices.new_tensor(labels)
            head.step(model.features(indices), y, lr, decay, offset)
        if not math.isfinite(head.effective_features()):
            raise FloatingPointError(
                "non-finite fit, reduce learning rate or initialization scale"
            )
        return model

    def encode(self, prefixes):
        """Cache compact n-gram indices and optional offsets for distinct contexts."""
        indices, offsets = [], []
        for prefix in prefixes:
            if not isinstance(prefix, (bytes, bytearray)) or not prefix:
                raise ValueError("a byte prefix must be nonempty")
            row = [
                crc32(prefix[-n:]) % self.head.dim
                for n in range(1, min(len(prefix), self.order) + 1)
            ]
            indices.append(row + [self.head.dim] * (self.order - len(row)))
            if self.memory is not None:
                values = [0.0] * 256
                for token, delta in self.memory.lookup(prefix).items():
                    values[token] = delta
                offsets.append(values)
        if self.head.device is None:
            return np.asarray(indices), np.asarray(
                offsets, dtype=np.float32
            ) if offsets else None
        import torch

        device = self.head.device
        return torch.tensor(indices, device=device), (
            torch.tensor(offsets, device=device) if offsets else None
        )

    def features(self, indices):
        """Sum hashed suffix indicators, discarding the padding bin."""
        shape = (len(indices), self.head.dim + 1)
        if self.head.device is None:
            x = np.zeros(shape, dtype=np.float32)
            np.add.at(x, (np.arange(len(x))[:, None], indices), 1)
        else:
            x = self.head.bias.new_zeros(shape)
            x.scatter_add_(1, indices, x.new_ones(indices.shape))
        return x[:, :-1] / math.sqrt(self.order)

    def next_logits(self, prefix: bytes):
        indices, offset = self.encode([prefix])
        return self.head.logits(self.features(indices), offset)[0]

    def predict_proba(self, prefix: bytes):
        """Return the normalized distribution over all 256 possible next bytes."""
        logits = self.next_logits(prefix)
        if self.head.device is None:
            p = np.exp(logits - logits.max())
            return p / p.sum()
        return logits.softmax(dim=0)

    def generate(self, prefix: bytes, length: int) -> bytes:
        """Return only the greedy continuation. No context persists between calls."""
        if not isinstance(prefix, bytes) or not prefix or type(length) is not int or length < 0:
            raise ValueError("expected a nonempty byte prefix and non-negative integer length")
        result = bytearray(prefix)
        for _ in range(length):
            result.append(self.next_logits(result[-self.order :]).argmax().item())
        return bytes(result[len(prefix) :])
