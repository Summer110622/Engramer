"""Route a paraphrased prompt to its original suffix without changing the LM input."""

from __future__ import annotations

import json
import re
import unicodedata
from collections import defaultdict
from collections.abc import Mapping
from pathlib import Path

import numpy as np
from safetensors import SafetensorError, safe_open
from safetensors.numpy import save_file

from .adapter import _vocab_hash
from .projection import _normalize as _normalize_rows

_NUMBERS = re.compile(r"\d+(?:[.,]\d+)*")
_DIGIT_BEFORE_COMPAT_NO = re.compile(
    r"(?<=\d)(?=[\u00b2\u00b3\u00b9\u2070-\u209f\u00bc-\u00be\u2150-\u215e])"
)
_FILE = "prompt_index.safetensors"


def _separate_compat_numbers(text: str) -> str:
    if text.isascii():
        return text
    return _DIGIT_BEFORE_COMPAT_NO.sub(" ", text)


def _split(text):
    """Keep leading zeros and number order. Compare the remaining words separately."""
    normalized = unicodedata.normalize("NFKC", _separate_compat_numbers(text)).casefold()
    return tuple(_NUMBERS.findall(normalized)), " ".join(_NUMBERS.sub(" ", normalized).split())


def _vectors(encoder, texts):
    vectors = np.asarray(encoder(texts), dtype=np.float64)
    if vectors.ndim != 2 or len(vectors) != len(texts) or not vectors.shape[1]:
        raise ValueError("encoder must return a matrix with one row per text")
    if not np.isfinite(vectors).all():
        raise ValueError("non-finite embeddings")
    return _normalize_rows(vectors).astype(np.float32)


class MiniLMEncoder:
    """Frozen multilingual sentence encoder. Loading is explicit and outside fit()."""

    name = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
    revision: str | None = "e8f8c211226b894fcb81acc59f3b34ba3efd5f42"

    @property
    def fingerprint(self) -> str:
        return f"{self.name}@{self.revision}" if self.revision is not None else str(self.name)

    def __init__(self, device="cpu", *, local_files_only=False):
        from transformers import AutoModel, AutoTokenizer

        opts = {"local_files_only": local_files_only}
        if self.revision is not None:
            opts["revision"] = self.revision
        self.tokenizer = AutoTokenizer.from_pretrained(self.name, **opts)
        self.model = AutoModel.from_pretrained(self.name, use_safetensors=True, **opts)
        self.model.to(device).eval()

    def __call__(self, texts):
        import torch

        if isinstance(texts, str):
            raise TypeError("pass a sequence of strings")
        texts = list(texts)
        if not texts:
            return np.empty((0, self.model.config.hidden_size), dtype=np.float32)
        pooled = []
        with torch.inference_mode():
            for start in range(0, len(texts), 32):
                inputs = self.tokenizer(
                    texts[start : start + 32], padding=True, return_tensors="pt"
                )
                if inputs.input_ids.size(1) > 128:
                    raise ValueError("use standalone questions up to 128 encoder tokens")
                inputs = inputs.to(self.model.device)
                hidden = self.model(**inputs).last_hidden_state.float()
                mask = inputs.attention_mask.unsqueeze(-1).float()
                denom = mask.sum(1).clamp(min=1.0)
                pooled.append(((hidden * mask).sum(1) / denom).cpu().numpy())
        return np.concatenate(pooled)


class PromptIndex:
    """Query-only sidecar. One accepted match selects one existing memory row."""

    def __init__(self, token_ids, keys, owners, vectors, vocab_hash, encoder):
        self.token_ids = token_ids
        self.vectors = vectors
        self.keys = keys
        self.owners = owners
        self.vocab_hash = vocab_hash
        self.encoder = encoder
        self._buckets = defaultdict(list)
        for row, key in enumerate(keys):
            self._buckets[key].append(row)

    @classmethod
    def fit(cls, prompts, tokenizer, *, encoder, aliases=None, negatives=()):
        """Index canonical prompts without answers.

        Aliases map a canonical row ID to other wordings. Negative queries
        compete with positives in the same numeric bucket but never fire.
        """
        if isinstance(prompts, str):
            raise TypeError("expected a sequence of prompts")
        prompts = list(prompts)
        if aliases is None:
            aliases = {}
        elif not isinstance(aliases, Mapping):
            raise TypeError("aliases must map canonical prompt indices to string sequences")
        if not prompts or any(
            type(i) is not int or i not in range(len(prompts)) for i in aliases
        ):
            raise ValueError("supply prompts and valid alias indices")
        token_ids = tokenizer(prompts, add_special_tokens=False)["input_ids"]
        vocab_size = len(tokenizer)
        if any(
            not row or any(type(t) is not int or not 0 <= t < vocab_size for t in row)
            for row in token_ids
        ):
            raise ValueError("each canonical prompt must tokenize to nonempty valid token IDs")
        keys, owners, forms = [], [], []
        for i, prompt in enumerate(prompts):
            key, _ = _split(prompt)
            extra = aliases.get(i, ())
            if isinstance(extra, str):
                raise TypeError("each alias group must be a sequence of strings")
            for variant in (prompt, *extra):
                numbers, words = _split(variant)
                if numbers != key or not words:
                    raise ValueError(
                        "each prompt needs words and aliases must preserve numbers"
                    )
                keys.append(key)
                owners.append(i)
                forms.append(words)
        if isinstance(negatives, str):
            raise TypeError("negatives must be a sequence of queries")
        for negative in negatives:
            numbers, words = _split(negative)
            if not words:
                raise ValueError("each negative example needs words")
            keys.append(numbers)
            owners.append(-1)
            forms.append(words)
        unique = list(dict.fromkeys(forms))
        pos = {form: i for i, form in enumerate(unique)}
        vectors = _vectors(encoder, unique)[[pos[f] for f in forms]]
        return cls(
            token_ids,
            keys,
            np.array(owners, dtype=np.int64),
            vectors,
            _vocab_hash(tokenizer),
            encoder,
        )

    def match_many(self, texts, *, threshold=0.73, margin=0.05, gate=None):
        """Return a canonical prompt index or None for each query."""
        if isinstance(texts, str):
            raise TypeError("pass a sequence of questions")
        if not 0 <= threshold <= 1 or not 0 <= margin <= 2:
            raise ValueError("expected threshold in [0,1] and margin in [0,2]")
        texts = list(texts)
        if gate is not None:
            return [
                winner if winner is not None and gate.probability(f) >= gate.threshold else None
                for winner, f in self.candidates(texts)
            ]
        queries = [_split(text) for text in texts]
        unique = list(dict.fromkeys(w for k, w in queries if k in self._buckets and w))
        if not unique:
            return [None] * len(queries)
        encoded = dict(zip(unique, _vectors(self.encoder, unique)))
        matches = []
        for key, words in queries:
            rows = self._buckets.get(key)
            if not rows or not words:
                matches.append(None)
                continue
            scores = self.vectors[rows] @ encoded[words]
            owners = self.owners[rows]
            best = int(scores.argmax())
            top = min(float(scores[best]), 1.0)
            winner = int(owners[best])
            other = scores[owners != winner]
            ambiguous = other.size and top - float(other.max()) <= margin
            matches.append(
                winner
                if winner >= 0 and top >= threshold and top > 0 and not ambiguous
                else None
            )
        return matches

    def candidates(self, texts):
        """Return eligible owner and [bias, similarity, gap, competitor, log-count]."""
        if isinstance(texts, str):
            raise TypeError("pass a sequence of questions")
        texts = list(texts)
        queries = [_split(text) for text in texts]
        unique = list(dict.fromkeys(w for k, w in queries if k in self._buckets and w))
        encoded = dict(zip(unique, _vectors(self.encoder, unique))) if unique else {}
        results = []
        for key, words in queries:
            rows = self._buckets.get(key)
            if not rows or not words:
                results.append((None, None))
                continue
            scores = np.clip(self.vectors[rows] @ encoded[words], -1, 1)
            owners = self.owners[rows]
            best = int(scores.argmax())
            winner, top = int(owners[best]), float(scores[best])
            other = scores[owners != winner]
            competitor = float(other.max()) if other.size else -1.0
            gap = top - competitor
            if winner < 0 or top <= 0 or gap <= 1e-7:
                results.append((None, None))
            else:
                results.append(
                    (winner, [1.0, top, gap, competitor, float(np.log1p(len(rows)))])
                )
        return results

    def match(self, text, **kwargs):
        return self.match_many([text], **kwargs)[0]

    def _check(self, tokenizer):
        if _vocab_hash(tokenizer) != self.vocab_hash:
            raise ValueError("tokenizer vocabulary differs from the prompt index")

    def logits_processor(
        self,
        adapter,
        input_ids,
        *,
        tokenizer,
        texts=None,
        strength=1.0,
        threshold=0.73,
        margin=0.05,
        gate=None,
        answer_ids=None,
    ):
        """Bind to one input batch, correcting only the first token by default.

        For multi-token answers, supply one nonempty, unpadded sequence of
        continuation IDs per canonical prompt in registration order. The IDs
        must be the exact suffixes used when fitting the memory, including any
        leading-space tokenization. Never supply test labels ordered by query.
        Only positive, memory-supported steps on a matching path are biased.
        Divergence, a missing step or the end of the path stops correction.
        Rebind after updates to the memory, index or answer paths.
        """
        from .generation import ContinuationLogitsProcessor, PromptLogitsProcessor

        self._check(tokenizer)
        if adapter.config.vocab_size != len(tokenizer) or (
            adapter.config.vocab_hash is not None
            and adapter.config.vocab_hash != self.vocab_hash
        ):
            raise ValueError("adapter and index vocabularies differ")
        if input_ids.ndim != 2 or not input_ids.numel():
            raise ValueError("expected a nonempty [batch, length] input_ids tensor")
        if texts is None:
            texts = tokenizer.batch_decode(input_ids, skip_special_tokens=True)
        if isinstance(texts, str) or len(texts) != len(input_ids):
            raise ValueError("supply one query text per prompt")
        matches = self.match_many(texts, threshold=threshold, margin=margin, gate=gate)
        if answer_ids is not None:
            return ContinuationLogitsProcessor(
                adapter, strength, input_ids, matches, self.token_ids, answer_ids
            )
        updates = {}
        for prompt, match in zip(input_ids.tolist(), matches):
            key = tuple(prompt)
            delta = {} if match is None else adapter.lookup(self.token_ids[match])
            if key in updates and updates[key] != delta:
                raise ValueError("identical model inputs must route to the same correction")
            updates[key] = delta
        return PromptLogitsProcessor(adapter, strength, input_ids.size(1), updates)

    def save_pretrained(self, directory):
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        meta = {
            "format": "engramer-prompts-v1",
            "tokens": json.dumps(self.token_ids),
            "keys": json.dumps(self.keys),
            "vocab_hash": self.vocab_hash,
            "encoder": getattr(self.encoder, "fingerprint", "custom"),
        }
        save_file(
            {"owners": self.owners, "vectors": self.vectors}, directory / _FILE, metadata=meta
        )

    @classmethod
    def from_pretrained(cls, directory, *, tokenizer, encoder):
        """Reload locally without fetching or executing a model named by the checkpoint."""
        try:
            with safe_open(Path(directory) / _FILE, framework="numpy") as f:
                meta = f.metadata() or {}
                if meta.get("format") != "engramer-prompts-v1":
                    raise ValueError("unrecognized prompt index")
                if meta.get("encoder") != getattr(encoder, "fingerprint", "custom"):
                    raise ValueError("index requires the same encoder")
                owners, vectors = f.get_tensor("owners"), f.get_tensor("vectors")
        except SafetensorError as exc:
            raise ValueError("invalid prompt index") from exc
        raw_keys = json.loads(meta.get("keys", "null"))
        ids = json.loads(meta.get("tokens", "null"))
        if not isinstance(raw_keys, list) or not isinstance(ids, list) or not ids:
            raise ValueError("invalid prompt index")
        keys = [tuple(key) for key in raw_keys if isinstance(key, list)]
        vocab_size = len(tokenizer)
        if (
            not keys
            or len(keys) != len(raw_keys)
            or any(not isinstance(k, str) for key in keys for k in key)
            or owners.dtype != np.int64
            or owners.shape != (len(keys),)
            or vectors.ndim != 2
            or len(vectors) != len(keys)
            or not vectors.shape[1]
            or vectors.dtype != np.float32
            or not np.isfinite(vectors).all()
            or owners.min() < -1
            or owners.max() >= len(ids)
            or any(
                not isinstance(tokens, list)
                or not tokens
                or any(type(i) is not int or not 0 <= i < vocab_size for i in tokens)
                for tokens in ids
            )
        ):
            raise ValueError("invalid prompt index")
        result = cls(ids, keys, owners, vectors, meta["vocab_hash"], encoder)
        result._check(tokenizer)
        return result
