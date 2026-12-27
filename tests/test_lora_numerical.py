"""Regression tests for LoRA SVD rank truncation, factor balancing and leaf collisions."""

import pytest
import torch
from torch import nn
from transformers import GPT2Config, GPT2LMHeadModel

from engramer import EngramAdapter
from engramer.lora import _solve

peft = pytest.importorskip("peft")


def test_solve_truncates_zero_and_dead_float32_slices_and_guards_x0_overflow():
    torch.manual_seed(0)
    x = torch.randn(16, 24, dtype=torch.float64)
    y = torch.zeros(16, 8, dtype=torch.float64)
    y[0, 0] = 5.0
    a, b, err = _solve(x, y, rank=8, ridge=1e-3)
    assert a.size(0) == 1
    assert b.size(1) == 1
    assert err < 1.0

    # Extreme activation norm must balance across A and B instead of underflowing A to 0.
    scale_x = 1e46 * torch.eye(2, dtype=torch.float64)
    target_y = torch.eye(2, dtype=torch.float64)
    a_bal, b_bal, err_bal = _solve(scale_x, target_y, rank=2, ridge=1e-3)
    assert a_bal.abs().amax(dim=1).min().item() > 0
    assert b_bal.abs().amax(dim=0).min().item() > 0
    approx = scale_x @ a_bal.double().T @ b_bal.double().T
    actual_err = float(torch.linalg.vector_norm(approx - target_y) / (2**0.5))
    assert err_bal == pytest.approx(actual_err, rel=1e-5)

    # Per-channel float32 underflow prunes dead slice instead of reporting inflated rank.
    a_prune, b_prune, _ = _solve(
        1e40 * torch.eye(2, dtype=torch.float64),
        torch.diag(torch.tensor([1.0, 1e-60], dtype=torch.float64)),
        rank=2,
        ridge=1e-3,
    )
    assert a_prune.size(0) == 1
    assert b_prune.size(1) == 1

    # Overflowing protection activations raise ValueError cleanly.
    with pytest.raises(ValueError):
        _solve(
            torch.eye(2, dtype=torch.float64),
            torch.eye(2, dtype=torch.float64),
            rank=2,
            ridge=1e-3,
            x0=1e150 * torch.eye(2, dtype=torch.float64),
            beta=1e20,
        )


def test_export_lora_empty_protection_ids_and_colliding_leaf_module_name(tmp_path):
    model = GPT2LMHeadModel(
        GPT2Config(
            vocab_size=16,
            n_positions=8,
            n_embd=12,
            n_head=2,
            n_layer=1,
            tie_word_embeddings=False,
        )
    ).eval()
    model.transformer.lm_head = nn.Linear(12, 12, bias=False)
    memory = EngramAdapter.fit([[1, 2, 7]], vocab_size=16)
    report = memory.save_lora_pretrained(
        tmp_path, model, calibration_ids=iter([[1, 2]]), protection_ids=[], rank=4
    )
    assert report.rank == 1
    assert report.protection_contexts == 0
    wrapped = peft.PeftModel.from_pretrained(model, str(tmp_path)).eval()
    assert not hasattr(wrapped.base_model.model.transformer.lm_head, "lora_A")
    assert hasattr(wrapped.base_model.model.lm_head, "lora_A")
    with pytest.raises(ValueError):
        memory.save_lora_pretrained(tmp_path / "bool", model, strength=True)
