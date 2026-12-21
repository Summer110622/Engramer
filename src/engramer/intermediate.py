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
        use_cache = kwargs.get("use_cache", getattr(model.config, "use_cache", False))
        if (
            ids is None
            or ids.ndim != 2
            or use_cache is not False
            or kwargs.get("past_key_values") is not None
        ):
            raise ValueError(
                "intermediate memory requires input_ids and use_cache=False without past_key_values"
            )
        mask = kwargs.get("attention_mask")
        if mask is not None and not bool(mask.eq(1).all()):
            raise ValueError("intermediate memory requires unpadded input IDs")
        current = ids.tolist()

    def clear(module, args, output):
        nonlocal current
        current = None

    @torch.no_grad()
    def inject(module, args, output):
        nonlocal current
        if current is None:
            raise RuntimeError("decoder block invoked outside model forward")
        batch_ids = current
        current = None
        hidden = output[0] if isinstance(output, tuple) else output
        expected_shape = (
            (len(batch_ids), len(batch_ids[0])) if batch_ids else (0, hidden.shape[1])
        )
        if (
            not isinstance(hidden, torch.Tensor)
            or hidden.ndim != 3
            or hidden.shape[-1] != head.in_features
            or hidden.shape[:2] != expected_shape
        ):
            raise ValueError("expected decoder block output [batch, length, hidden_size]")
        if strength == 0 or not batch_ids:
            return output
        result = hidden.clone()
        acc_dtype = torch.float64 if result.dtype == torch.float64 else torch.float32
        for i, ids in enumerate(batch_ids):
            for j in range(memory.config.min_order - 1, len(ids)):
                updates = memory.lookup(ids[max(0, j + 1 - memory.config.max_order) : j + 1])
                if not updates:
                    continue
                e = head.weight[list(updates)].detach().to(acc_dtype)
                w = e.new_tensor(list(updates.values()))
                gram = e @ e.T
                penalty = ridge * gram.diag().mean().clamp_min(1e-12)
                delta = e.T @ torch.linalg.solve(
                    gram + penalty * torch.eye(len(e), device=e.device, dtype=acc_dtype), w
                )
                scaled = (delta * float(strength)).to(device=result.device, dtype=acc_dtype)
                updated = (result[i, j].to(acc_dtype) + scaled).to(result.dtype)
                if bool(torch.isfinite(updated).all()):
                    result[i, j] = updated
        return (result, *output[1:]) if isinstance(output, tuple) else result

    before = model.register_forward_pre_hook(pre, with_kwargs=True)
    after = layer.register_forward_hook(inject)
    after_model = model.register_forward_hook(clear)
    try:
        yield model
    finally:
        current = None
        before.remove()
        after.remove()
        after_model.remove()
