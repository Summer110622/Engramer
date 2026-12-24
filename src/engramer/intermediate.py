"""Experimental retrieval-conditioned hidden-state injection without backprop."""

from __future__ import annotations

import math
from contextlib import contextmanager


@contextmanager
def intermediate_memory(model, memory, layer, *, strength=1.0, ridge=0.1):
    """Apply sparse memory through a selected decoder block's output.

    For each matched suffix, solve a small ridge problem against the base
    output-head rows: h = E_S.T (E_S E_S.T + rho I)^-1 w.
    This is a heuristic proxy at intermediate layers, NOT an exact logit fit.
    Use unpadded input_ids with use_cache=False; no concurrent forwards.
    The caller supplies the actual decoder block (not a name).
    """
    import torch

    if not math.isfinite(strength) or strength < 0 or not math.isfinite(ridge) or ridge <= 0:
        raise ValueError("strength must be nonnegative and ridge positive")
    if layer is model or not any(m is layer for m in model.modules()):
        raise ValueError("layer must be a decoder block belonging to model")
    head = model.get_output_embeddings()
    if not isinstance(head, torch.nn.Linear):
        raise TypeError("requires a linear output head")
    if head.out_features < memory.config.vocab_size:
        raise ValueError("model output vocabulary is smaller than memory vocabulary")
    current = None

    def pre(module, args, kwargs):
        nonlocal current
        ids = kwargs.get("input_ids", args[0] if args else None)
        if (
            ids is None
            or ids.ndim != 2
            or (kwargs["use_cache"] if "use_cache" in kwargs else
                getattr(model.config, "use_cache",
                        getattr(getattr(model.config, "text_config", None), "use_cache", None))) is not False
            or kwargs.get("past_key_values") is not None
        ):
            raise ValueError(
                "intermediate memory requires input_ids and use_cache=False without past_key_values"
            )
        mask = kwargs.get("attention_mask")
        if mask is not None and not bool(mask.eq(1).all()):
            raise ValueError("intermediate memory requires unpadded input IDs")
        current = ids.tolist()

    @torch.no_grad()
    def inject(module, args, output):
        if current is None:
            raise RuntimeError("decoder block invoked outside model forward")
        hidden = output[0] if isinstance(output, tuple) else output
        if (
            not isinstance(hidden, torch.Tensor)
            or hidden.ndim != 3
            or hidden.shape[-1] != head.in_features
            or hidden.shape[:2] != (len(current), len(current[0]))
        ):
            raise ValueError("expected decoder block output [batch, length, hidden_size]")
        if strength == 0:
            return output
        result = hidden.clone()
        for i, ids in enumerate(current):
            for j in range(memory.config.min_order - 1, len(ids)):
                updates = memory.lookup(ids[max(0, j + 1 - memory.config.max_order) : j + 1])
                if not updates:
                    continue
                e = head.weight[list(updates)].detach().float()
                w = e.new_tensor(list(updates.values()))
                gram = e @ e.T
                penalty = ridge * gram.diag().mean().clamp_min(1e-12)
                delta = e.T @ torch.linalg.solve(
                    gram + penalty * torch.eye(len(e), device=e.device), w
                )
                result[i, j] += delta.to(result) * strength
        return (result, *output[1:]) if isinstance(output, tuple) else result

    before = model.register_forward_pre_hook(pre, with_kwargs=True)
    after = layer.register_forward_hook(inject)
    try:
        yield model
    finally:
        before.remove()
        after.remove()
