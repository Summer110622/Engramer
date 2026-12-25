"""Bounded FineWeb-Edu stream, document-level splits and training-only vocabulary."""

import hashlib
import json
import math
import re
from collections import Counter
from itertools import islice

import numpy as np
import torch

DATASET = "HuggingFaceFW/fineweb-edu"
CONFIG = "sample-10BT"
REVISION = "87f09149ef4734204d70ed1d046ddc9ca3f2b8f9"
RULE = ("has", "they", "when")


def source(args):
    if args.input:
        with open(args.input, encoding="utf-8") as file:
            for line in file:
                yield json.loads(line)
    elif args.smoke:
        for i in range(128):
            words = " ".join(word for j, word in enumerate(RULE) if i & (1 << j))
            yield {"text": f"Item {i} in the book {words}.", "score": 2.8 + (i % 2)}
    else:
        from datasets import load_dataset
        from pyarrow.dataset import ParquetFragmentScanOptions

        yield from load_dataset(
            DATASET,
            CONFIG,
            revision=args.revision,
            split="train",
            streaming=True,
            columns=["text", "score"] if args.task == "education" else ["text"],
            fragment_scan_options=ParquetFragmentScanOptions(pre_buffer=False),
        )


def load_pool(args):
    """Deduplicate the actual truncated inputs before drawing any split."""
    documents, seen = [], set()
    digest = hashlib.sha256()
    for count, row in enumerate(source(args), 1):
        text = row["text"]
        if not isinstance(text, str):
            raise TypeError("expected a text string")
        if args.task == "byte":
            # Preserve punctuation, case and whitespace within each raw byte prefix.
            words = list(islice(re.finditer(r"\S+", text), args.max_words + 1))
            if len(words) > args.max_words:
                text = text[: words[-1].start()]
            key = text.encode("utf-8")[: args.byte_limit]
            if len(key) < 2:
                continue
            document = key
        else:
            words = tuple(
                match[0]
                for match in islice(re.finditer(r"\w+", text.casefold()), args.max_words)
            )
            if not words:
                continue
            key = " ".join(words).encode()
            present = frozenset(words)
            if args.task == "education":
                score = row.get("score")
                if type(score) not in (int, float) or not math.isfinite(score):
                    raise ValueError("education requires a finite numeric score in each row")
                positive = score >= args.score_threshold
            else:
                positive = sum(word in present for word in RULE) >= 2
            document = present, 1 if positive else -1
            digest_label = bytes([positive])
        if key in seen:
            continue
        seen.add(key)
        digest.update(len(key).to_bytes(8, "big"))
        digest.update(key)
        if args.task != "byte":
            digest.update(digest_label)
        documents.append(document)
        if len(documents) == args.documents:
            return documents, {"rows_read": count, "sha256": digest.hexdigest()}
    raise ValueError(f"needed {args.documents} distinct documents, found {len(documents)}")


def split(pool, args, seed):
    indices = np.random.default_rng(seed).permutation(len(pool))
    a, b = args.train, args.train + args.validation
    if b + args.test > len(pool):
        raise ValueError("not enough documents for disjoint splits")
    return {
        name: [pool[i] for i in rows]
        for name, rows in (
            ("train", indices[:a]),
            ("validation", indices[a:b]),
            ("test", indices[b : b + args.test]),
        )
    }


def binary_data(splits, args):
    frequency = Counter(word for words, _ in splits["train"] for word in words)
    # The three rule words are fixed in advance. Reserve slots even if one
    # never occurs in training. Education uses no rule or held-out vocabulary.
    fixed = list(RULE) if args.task == "rule" else []
    ranked = sorted(frequency, key=lambda word: (-frequency[word], word))
    vocab = (fixed + [w for w in ranked if w not in fixed])[: args.dim]
    index = {word: i for i, word in enumerate(vocab)}
    dim = len(vocab)
    data = {}
    info = {"features": dim}
    for name, rows in splits.items():
        x = np.zeros((len(rows), dim), dtype=np.float32)
        for i, (words, _) in enumerate(rows):
            x[i, [index[w] for w in words if w in index]] = 1
        y = np.array([label for _, label in rows], dtype=np.float32)
        info[name] = {
            "positive_fraction": float(np.mean(y > 0)),
            "mean_active": float(x.sum(axis=1).mean()),
            "rule_rates": {w: float(x[:, index[w]].mean()) for w in fixed},
        }
        x *= 2
        x -= 1
        x /= math.sqrt(dim)
        data[name] = (torch.from_numpy(x).to(args.device), torch.from_numpy(y).to(args.device))
    return data, info
