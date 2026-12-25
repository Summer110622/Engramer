"""Distill a sparse memory into an ordinary PEFT output-head LoRA."""

from __future__ import annotations

import math
import random
import re
import warnings
from collections.abc import Sequence
from dataclasses import dataclass
from inspect import signature
from itertools import groupby
from operator import index
from pathlib import Path
from typing import TYPE_CHECKING

import torch
from safetensors.torch import save_file

if TYPE_CHECKING:
    from transformers import PreTrainedModel

    from .adapter import EngramAdapter


@dataclass(frozen=True)
class LoraExport:
    rank: int
    contexts: int
    relative_error: float
    protection_contexts: int = 0
    protection_rms: float = 0.0


def _prompts(adapter, calibration_ids, limit):
    if isinstance(calibration_ids, (str, bytes)):
        raise TypeError("calibration_ids must be a sequence of token ID sequences")
    prompts = adapter._index if calibration_ids is None else list(calibration_ids)
    if len(prompts) > limit:
        warnings.warn(
            f"Sampling {limit} of {len(prompts)} calibration contexts (seed 0). "
            "Increase max_contexts for more coverage.",
            stacklevel=3,
        )
        selected = set(random.Random(0).sample(range(len(prompts)), limit))
        prompts = (p for i, p in enumerate(prompts) if i in selected)
    rows = []
    for p in prompts:
        if isinstance(p, (str, bytes)):
            raise TypeError("each prompt must be a sequence of integer token IDs")
        rows.append(tuple(map(index, p)))
    if not rows or any(
        not p or min(p) < 0 or max(p) >= adapter.config.vocab_size for p in rows
    ):
        raise ValueError("expected non-empty calibration prompts with in-vocabulary token IDs")
    return sorted(rows, key=len)


@torch.no_grad()
def _features(model, head, prompts, batch_size):
    """Capture the actual input to the output projection, without retaining all layers."""
    device = model.get_input_embeddings().weight.device
    states = []
    kwargs = {"use_cache": False}
    if "logits_to_keep" in signature(model.forward).parameters:
        kwargs["logits_to_keep"] = 1

    def capture(module, args):
        hidden = args[0]
        if hidden.ndim != 3:
            raise ValueError("expected output projection inputs shaped [batch, length, hidden]")
        states.append(hidden[:, -1].to(device="cpu", dtype=torch.float64))

    training = [(m, m.training) for m in model.modules()]
    handle = head.register_forward_pre_hook(capture)
    try:
        model.eval()
        # Exact-length batches avoid padding-dependent positions and attention masks.
        for _, group in groupby(prompts, key=len):
            rows = list(group)
            for start in range(0, len(rows), batch_size):
                ids = torch.tensor(rows[start : start + batch_size], device=device)
                model(input_ids=ids, **kwargs)
    finally:
        handle.remove()
        for module, flag in training:
            module.training = flag
    if sum(len(s) for s in states) != len(prompts):
        raise ValueError("the model must call its linear output head once per forward pass")
    return torch.cat(states)


def _solve(x, y, rank, ridge, x0=None, beta=1.0):
    """Reduced-rank ridge regression of logit deltas Y on frozen activations X.

    For X = U diag(s) Vᵀ, project diag(s / sqrt(s² + λ)) Uᵀ Y onto
    its top left singular subspace via thin SVD, balance factor norms before
    float32 narrowing, and report error on the saved float32 factors.
    """
    original_x, original_y = x, y
    penalty = ridge * x.square().sum() / x.size(0)
    if not torch.isfinite(penalty) or penalty <= 0 or not torch.isfinite(y).all():
        raise ValueError("expected finite, nonzero output-head activations")
    if x0 is not None and len(x0) > 0 and beta > 0:
        if not torch.isfinite(x0).all():
            raise ValueError("expected finite protection activations")
        scaled_x0 = math.sqrt(beta) * x0
        if not torch.isfinite(scaled_x0).all() or not torch.isfinite(scaled_x0.square().sum()):
            raise ValueError("protection activations overflowed float64")
        x = torch.cat((x, scaled_x0))
        y = torch.cat((y, y.new_zeros(len(x0), y.size(1))))
    u, s, vh = torch.linalg.svd(x, full_matrices=False)
    denom = s.square() + penalty
    if not torch.isfinite(denom).all():
        raise ValueError("activations overflowed SVD ridge scaling")
    scale = denom.rsqrt()
    t = (s * scale)[:, None] * (u.T @ y)
    if not torch.isfinite(t).all():
        raise ValueError("could not fit a finite LoRA target projection")
    ut, st, _ = torch.linalg.svd(t, full_matrices=False)
    tol = float(st[0]) * max(t.shape) * torch.finfo(t.dtype).eps if st.numel() else 0.0
    nonzero = int((st > tol).sum().item())
    eff_rank = min(rank, nonzero)
    if eff_rank < 1:
        raise ValueError("could not fit a finite, nonzero LoRA on these calibration prompts")
    q = ut[:, :eff_rank]
    a_raw = (q.T * scale) @ vh
    b_raw = t.T @ q
    a_norm = torch.linalg.vector_norm(a_raw, dim=1).clamp_min(1e-300)
    b_norm = torch.linalg.vector_norm(b_raw, dim=0).clamp_min(1e-300)
    balance = (b_norm / a_norm).sqrt()
    a = (a_raw * balance[:, None]).float().contiguous()
    b = (b_raw / balance[None, :]).float()
    alive = (a.abs().amax(dim=1) > 0) & (b.abs().amax(dim=0) > 0)
    a = a[alive].contiguous()
    b = b[:, alive]
    if not a.size(0) or not torch.isfinite(a).all() or not torch.isfinite(b).all():
        raise ValueError("could not fit a finite, nonzero float32 LoRA on these prompts")
    approx = (original_x @ a.double().T) @ b.double().T
    error = torch.linalg.vector_norm(approx - original_y) / torch.linalg.vector_norm(original_y)
    if not torch.isfinite(error):
        raise ValueError("could not fit a finite, nonzero LoRA on these calibration prompts")
    return a, b, float(error)


def export_lora(
    adapter: EngramAdapter,
    directory: Path,
    model: PreTrainedModel,
    calibration_ids: Sequence[Sequence[int]] | None,
    rank: int,
    strength: float,
    ridge: float,
    max_contexts: int,
    batch_size: int,
    protection_ids=None,
    protection_weight: float = 1.0,
) -> LoraExport:
    try:
        from peft import LoraConfig
    except ImportError as exc:
        raise ImportError(
            "LoRA export requires compatible PEFT and Transformers. Install engramer[peft]."
        ) from exc

    if any(type(v) is not int or v < 1 for v in (rank, max_contexts, batch_size)):
        raise ValueError("rank, max_contexts and batch_size must be positive integers")
    if any(isinstance(v, bool) or not math.isfinite(v) or v <= 0 for v in (strength, ridge)):
        raise ValueError("strength and ridge must be finite and positive")
    if getattr(model, "peft_config", None) or getattr(
        model.config, "is_encoder_decoder", False
    ):
        raise ValueError("export requires an unadapted decoder-only causal LM")
    head = model.get_output_embeddings()
    if not isinstance(head, torch.nn.Linear):
        raise TypeError("export requires a linear output head")
    if (
        min(head.out_features, model.get_input_embeddings().num_embeddings)
        < adapter.config.vocab_size
    ):
        raise ValueError("base model vocabulary is smaller than the memory vocabulary")
    name = next((n for n, module in model.named_modules() if module is head), None)
    if not name:
        raise ValueError("output head must be a named submodule of model")

    if (
        isinstance(protection_weight, bool)
        or not math.isfinite(protection_weight)
        or protection_weight < 0
    ):
        raise ValueError("protection_weight must be finite and non-negative")
    prompts = _prompts(adapter, calibration_ids, max_contexts)
    updates = [adapter.lookup(p) for p in prompts]
    tokens = sorted({token for update in updates for token in update})
    if not tokens:
        raise ValueError("no nonzero memory matches in the calibration prompts")
    # Restrict the regression to observed output columns. Unmatched prompts
    # remain zero-target examples and can help constrain unwanted changes.
    columns = {token: i for i, token in enumerate(tokens)}
    y = torch.zeros(len(prompts), len(tokens), device="cpu", dtype=torch.float64)
    for row, update in enumerate(updates):
        for token, delta in update.items():
            y[row, columns[token]] = strength * delta
    x = _features(model, head, prompts, batch_size)
    x0 = None
    if protection_ids is not None:
        if isinstance(protection_ids, (str, bytes)):
            raise TypeError("protection_ids must be a sequence of token ID sequences")
        raw_controls = list(protection_ids)
        if raw_controls:
            controls = _prompts(adapter, raw_controls, len(raw_controls))
            if set(controls) & set(prompts):
                raise ValueError("protection and calibration prompts must be disjoint")
            x0 = _features(model, head, controls, batch_size)
    a, b, error = _solve(x, y, rank, ridge, x0, protection_weight)
    rms = (
        0.0
        if x0 is None
        else float(
            ((x0 @ a.double().T) @ b.double().T).square().sum() / (len(x0) * head.out_features)
        )
        ** 0.5
    )
    rank = a.size(0)
    full_b = torch.zeros(head.out_features, rank, device="cpu", dtype=torch.float32)
    full_b[tokens] = b

    # PEFT's on-disk keys omit the adapter name. Anchor as an exact regex only
    # when another submodule shares the same leaf suffix.
    suffix_collision = any(
        n != name and n.endswith(f".{name}") for n, _ in model.named_modules()
    )
    target_modules = f"^{re.escape(name)}$" if suffix_collision else [name]
    config = LoraConfig(
        base_model_name_or_path=getattr(model, "name_or_path", None) or None,
        task_type="CAUSAL_LM",
        inference_mode=True,
        target_modules=target_modules,
        r=rank,
        lora_alpha=rank,
        bias="none",
    )
    config.save_pretrained(directory)
    prefix = f"base_model.model.{name}"
    save_file(
        {f"{prefix}.lora_A.weight": a, f"{prefix}.lora_B.weight": full_b},
        directory / "adapter_model.safetensors",
        metadata={"format": "pt"},
    )
    return LoraExport(
        rank=rank,
        contexts=len(prompts),
        relative_error=error,
        protection_contexts=0 if x0 is None else len(x0),
        protection_rms=rms,
    )
