"""Transformers integration, imported only when requested."""

import math
from numbers import Integral

import torch
from transformers import LogitsProcessor

from .adapter import EngramAdapter


class EngramLogitsProcessor(LogitsProcessor):
    def __init__(self, adapter: EngramAdapter, strength: float):
        if not math.isfinite(strength) or strength < 0:
            raise ValueError("strength must be finite and non-negative")
        self.adapter = adapter
        self.strength = strength

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor) -> torch.Tensor:
        if scores.size(-1) < self.adapter.config.vocab_size:
            raise ValueError("model output vocabulary is smaller than the adapter vocabulary")
        if self.strength == 0:
            return scores
        # Only copy the short suffix. Recompute from input_ids so reordered beams
        # and independent batch items never share mutable generation state.
        suffixes = input_ids[:, -self.adapter.config.max_order :].tolist()
        return self._apply(map(self.adapter.lookup, suffixes), scores)

    def _apply(self, corrections, scores):
        if self.strength == 0:
            return scores
        width = scores.size(-1)
        rows, tokens, deltas = [], [], []
        for row, updates in enumerate(corrections):
            if any(
                not isinstance(t, Integral) or isinstance(t, bool) or not 0 <= t < width
                for t in updates
            ):
                raise ValueError("correction token IDs must lie within the score vocabulary")
            rows.extend([row] * len(updates))
            tokens.extend(int(t) for t in updates)
            deltas.extend(updates.values())
        if not rows:
            return scores

        result = scores.clone()
        base = scores[rows, tokens]
        acc_dtype = torch.float64 if scores.dtype == torch.float64 else torch.float32
        scaled = torch.tensor(deltas, device=scores.device, dtype=acc_dtype) * float(
            self.strength
        )
        adjusted = (base.to(acc_dtype) + scaled).to(scores.dtype)
        # Stay additive even when a very large residual overflows fp16. Never
        # turn an existing -inf mask into a NaN, introduce an infinite score, or
        # drop only the strongest update in a row while keeping weaker updates.
        row_tensor = torch.tensor(rows, device=scores.device, dtype=torch.long)
        new_overflow = torch.isfinite(base) & ~torch.isfinite(adjusted)
        if bool(new_overflow.any()):
            bad_rows = torch.zeros(scores.size(0), device=scores.device, dtype=torch.bool)
            bad_rows[row_tensor[new_overflow]] = True
            keep = torch.isfinite(adjusted) & ~bad_rows[row_tensor]
        else:
            keep = torch.isfinite(adjusted)
        result[rows, tokens] = torch.where(keep, adjusted, base)
        return result


class PromptLogitsProcessor(EngramLogitsProcessor):
    """Exactly one routed correction. A rejected prompt always keeps the base scores."""

    def __init__(self, adapter, strength, width, updates):
        super().__init__(adapter, strength)
        self.width = width
        self.updates = updates

    def __call__(self, input_ids, scores):
        if input_ids.size(1) != self.width or not self.strength:
            return scores
        if scores.size(-1) < self.adapter.config.vocab_size:
            raise ValueError("model vocabulary is smaller than the memory vocabulary")
        return self._apply((self.updates.get(tuple(p), {}) for p in input_ids.tolist()), scores)


def _answers(answer_ids, count, vocab_size):
    """Freeze the ragged, owner-indexed paths. Never interpret a string as token IDs."""
    try:
        answers = []
        for row in answer_ids:
            if isinstance(row, torch.Tensor):
                row = row.tolist()
            if isinstance(row, (str, bytes)):
                raise TypeError
            ids = tuple(row)
            if not ids or any(
                not isinstance(t, Integral) or isinstance(t, bool) or not 0 <= t < vocab_size
                for t in ids
            ):
                raise ValueError("answer_ids must contain nonempty rows of valid token IDs")
            answers.append(tuple(map(int, ids)))
    except TypeError as exc:
        raise ValueError("answer_ids must be a sequence of token ID sequences") from exc
    if len(answers) != count:
        raise ValueError("answer_ids needs one row per canonical prompt")
    return answers


class ContinuationLogitsProcessor(EngramLogitsProcessor):
    """Bind a sparse path to each accepted prompt without mutating per-beam state."""

    def __init__(self, adapter, strength, input_ids, matches, canonical_ids, answer_ids):
        super().__init__(adapter, strength)
        if input_ids.ndim != 2:
            raise ValueError("expected a 2D [batch, length] input_ids tensor")
        answers = _answers(answer_ids, len(canonical_ids), adapter.config.vocab_size)
        self.width = input_ids.size(1)
        self.paths = {}
        owners_by_key = {}
        by_owner = {None: ((), ())}
        for prompt, owner in zip(input_ids.tolist(), matches, strict=True):
            if owner is not None:
                if (
                    not isinstance(owner, Integral)
                    or isinstance(owner, bool)
                    or not 0 <= int(owner) < len(canonical_ids)
                ):
                    raise ValueError("matches must contain canonical prompt indices or None")
                owner = int(owner)
            if owner not in by_owner:
                # Snapshot only coefficients supported by the fitted memory. At a
                # suffix collision, alternative continuations belong to other facts.
                context = list(canonical_ids[owner])
                weights = []
                for token in answers[owner]:
                    weight = adapter.lookup(context).get(token, 0.0)
                    if weight <= 0 or not math.isfinite(weight):
                        break
                    weights.append(weight)
                    context.append(token)
                by_owner[owner] = (answers[owner][: len(weights)], tuple(weights))
            key = tuple(prompt)
            path = by_owner[owner]
            if owners_by_key.setdefault(key, owner) != owner and self.paths.get(key) != path:
                raise ValueError("identical model inputs must route to the same correction")
            self.paths.setdefault(key, path)
        self.max_steps = max((len(tokens) for tokens, _ in self.paths.values()), default=0)

    def _correction(self, row, step):
        tokens, weights = self.paths.get(tuple(row[: self.width]), ((), ()))
        if step >= len(tokens) or tuple(row[self.width :]) != tokens[:step]:
            return {}
        return {tokens[step]: weights[step]}

    def __call__(self, input_ids, scores):
        step = input_ids.size(1) - self.width
        if not self.strength or not 0 <= step < self.max_steps:
            return scores
        if scores.size(-1) < self.adapter.config.vocab_size:
            raise ValueError("model vocabulary is smaller than the memory vocabulary")
        # Check the entire generated prefix so a divergent beam cannot reactivate
        # merely because its last few tokens collide with a stored suffix.
        return self._apply((self._correction(row, step) for row in input_ids.tolist()), scores)
