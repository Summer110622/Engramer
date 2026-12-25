"""Causal byte batches, context-grouped evaluation and free-running diagnostics."""

import math
from itertools import pairwise
from time import perf_counter

import torch
import torch.nn.functional as F

from engramer import EngramAdapter
from engramer.heads import BytePredictor


class ByteRows:
    """One target per non-initial byte. Index exact suffixes before hashing."""

    def __init__(self, docs, order, device, seen=None):
        self.contexts = {}
        rows, targets, unseen = [], [], []
        for doc in docs:
            for i in range(1, len(doc)):
                prefix = doc[max(0, i - order) : i]
                rows.append(self.contexts.setdefault(prefix, len(self.contexts)))
                targets.append(doc[i])
                if seen is not None:
                    unseen.append((prefix, doc[i]) not in seen)
        self.rows = torch.tensor(rows, device=device)
        self.y = torch.tensor(targets, device=device)
        self.unseen = torch.tensor(unseen, device=device) if unseen else None
        self.n_unseen = sum(unseen)
        self.encoded = None

    def encode(self, predictor):
        if self.encoded is None:
            self.encoded = predictor.encode(self.contexts)
        return self.encoded


class ByteTask:
    classes = 256

    def __init__(self, splits, args):
        self.args = args
        self.dim = args.dim
        self.batch_size = args.batch_size
        self.train = splits["train"]
        self.memory = None
        self.data = {}
        train_rows = ByteRows(self.train, args.order, args.device)
        self.data["train"] = train_rows
        # A short prefix at a document start may have occurred inside a longer
        # training context. Count all suffix orders used by the features/memory.
        seen = {
            (doc[max(0, i - size) : i], doc[i])
            for doc in self.train
            for i in range(1, len(doc))
            for size in range(1, min(i, args.order) + 1)
        }
        self.references = [doc for doc in splits["test"] if len(doc) >= 16][:16]
        for part in ("validation", "test"):
            self.data[part] = ByteRows(splits[part], args.order, args.device, seen)
        self.info = {
            name: {
                "targets": len(data.y),
                "contexts": len(data.contexts),
                "unseen": data.n_unseen,
            }
            for name, data in self.data.items()
        }

    def use_memory(self, enabled):
        if enabled == (self.memory is not None):
            return
        self.memory = None
        for part in self.data.values():
            part.encoded = None
        if enabled:
            start = perf_counter()
            self.memory = EngramAdapter.fit(
                self.train, vocab_size=256, min_order=1, max_order=self.args.order
            )
            self.info["memory"] = {
                "fit_seconds": perf_counter() - start,
                "nnz": self.memory.nnz,
                "contexts": self.memory.num_contexts,
                "l1": self.memory.config.l1,
            }

    def update(self, head, lr, decay, generator):
        data = self.data["train"]
        predictor = BytePredictor(head, self.args.order, self.memory)
        indices, offsets = data.encode(predictor)
        ids = torch.randint(
            len(data.y), (self.batch_size,), generator=generator, device=data.y.device
        )
        rows = data.rows[ids]
        x = predictor.features(indices[rows])
        head.step(x, data.y[ids], lr, decay, None if offsets is None else offsets[rows])

    def evaluate(self, head, part):
        data = self.data[part]
        predictor = BytePredictor(head, self.args.order, self.memory)
        indices, offsets = data.encode(predictor)
        # Score unique contexts once, then count every occurrence, including repeats.
        weight = head.weight
        logits = torch.cat(
            [
                F.linear(predictor.features(batch), weight, head.bias)
                for batch in indices.split(2048)
            ]
        )
        if offsets is not None:
            logits += offsets
        nll = -logits.log_softmax(dim=1)[data.rows, data.y]
        correct = logits.argmax(dim=1)[data.rows] == data.y
        loss = nll.double().mean().item()
        metrics = {
            "loss": loss,
            "bpb": loss / math.log(2),
            "accuracy": correct.sum().item() / len(data.y),
        }
        if part != "train":
            metrics["unseen_bpb"] = metrics["unseen_accuracy"] = None
            if data.n_unseen:
                metrics["unseen_bpb"] = nll[data.unseen].double().mean().item() / math.log(2)
                metrics["unseen_accuracy"] = correct[data.unseen].sum().item() / data.n_unseen
        return metrics

    def generation(self, head):
        predictor = BytePredictor(head, self.args.order, self.memory)
        start = perf_counter()
        sample = predictor.generate(self.args.prompt.encode(), self.args.generate)
        elapsed = perf_counter() - start
        pairs = list(pairwise(sample))
        # Compare an eight-byte rollout from a fixed prefix without teacher forcing.
        hits = [
            sum(a == b for a, b in zip(predictor.generate(doc[:8], 8), doc[8:16]))
            for doc in self.references
        ]
        return {
            "rollouts": len(hits),
            "rollout_accuracy": sum(hits) / (8 * len(hits)) if hits else None,
            "hex": sample.hex(),
            "text": sample.decode(errors="replace"),
            "valid_utf8": sample.decode(errors="ignore").encode() == sample,
            "distinct_bigrams": len(set(pairs)) / len(pairs) if pairs else None,
            "bytes_per_second": len(sample) / elapsed,
        }
