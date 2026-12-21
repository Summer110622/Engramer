"""Regression tests for FP16/FP64 scaling, multi-candidate overflow, owner bounds and hook reset."""

import pytest
import torch
from torch import nn

from engramer import EngramAdapter, intermediate_memory
from engramer.generation import ContinuationLogitsProcessor, EngramLogitsProcessor


def test_fp16_prescale_fp64_precision_and_no_argmax_inversion_on_row_overflow():
    adapter = EngramAdapter.fit([[1, 2, 10]], vocab_size=32)

    # Large delta * small strength fits in FP16 when accumulated in FP32 first.
    scaled_proc = EngramLogitsProcessor(adapter, strength=0.5)
    scores = torch.zeros((1, 32), dtype=torch.float16)
    out = scaled_proc._apply([{10: 70000.0}], scores)
    assert float(out[0, 10]) == pytest.approx(35000.0, rel=1e-3)

    # FP64 scores must retain full 53-bit precision and exact zero-strength identity.
    scores64 = torch.tensor([[0.0, 0.0, 16777217.0, 16777216.75]], dtype=torch.float64)
    zero_proc = EngramLogitsProcessor(adapter, strength=0.0)
    assert torch.equal(zero_proc._apply([{2: 1.0}], scores64), scores64)
    boost64 = EngramLogitsProcessor(adapter, strength=0.25)._apply([{2: 1.0}], scores64)
    assert float(boost64[0, 2]) == 16777217.25
    assert int(boost64.argmax().item()) == 2

    # When the top update in a row overflows FP16, weaker updates must not invert argmax.
    overflow_proc = EngramLogitsProcessor(adapter, strength=2.0)
    scores2 = torch.zeros((1, 32), dtype=torch.float16)
    scores2[0, 10] = 5.0
    scores2[0, 11] = -5.0
    out2 = overflow_proc._apply([{10: 40000.0, 11: 30000.0}], scores2)
    assert int(out2.argmax().item()) == 10

    with pytest.raises(ValueError):
        scaled_proc._apply([{-1: 5.0}], scores)


def test_continuation_rejects_negative_or_boolean_owners_and_empty_batches():
    adapter = EngramAdapter.fit([[1, 2, 5]], vocab_size=12)
    for bad in ([-1], [2], [True], [False]):
        with pytest.raises(ValueError, match="matches"):
            ContinuationLogitsProcessor(
                adapter, 1.0, torch.tensor([[3, 4]]), bad, [[1, 2]], [[5]]
            )
    empty = ContinuationLogitsProcessor(
        adapter, 1.0, torch.empty((0, 2), dtype=torch.long), [], [[1, 2]], [[5]]
    )
    assert empty.max_steps == 0


def test_intermediate_memory_fp16_injection_and_reset_after_forward_exception():
    class TinyDecoderLM(nn.Module):
        def __init__(self):
            super().__init__()
            self.config = type("Cfg", (), {})()
            self.fail_after_block = False
            self.embed = nn.Embedding(16, 4)
            self.block = nn.Linear(4, 4, bias=False)
            self.head = nn.Linear(4, 16, bias=False)
            with torch.no_grad():
                self.embed.weight.fill_(0.01)
                self.block.weight.copy_(torch.eye(4))
                self.head.weight.fill_(1e-5)
                self.head.weight[3].fill_(2e-5)

        def get_output_embeddings(self):
            return self.head

        def forward(self, input_ids, use_cache=False):
            h = self.block(self.embed(input_ids))
            if self.fail_after_block:
                raise RuntimeError("downstream failure")
            return self.head(h)

    model = TinyDecoderLM().half().eval()
    ids = torch.tensor([[1, 2]])
    with torch.no_grad():
        base_logits = model(input_ids=ids, use_cache=False).clone()
    memory = EngramAdapter.fit([[1, 2, 3]], vocab_size=16, min_order=2, max_order=2, l1=1e-6)
    with intermediate_memory(model, memory, model.block, strength=0.001, ridge=0.1):
        logits = model(input_ids=ids, use_cache=False)
        assert torch.isfinite(logits).all()
        assert not torch.allclose(logits, base_logits)
        model.fail_after_block = True
        with pytest.raises(RuntimeError, match="downstream failure"):
            model(input_ids=ids, use_cache=False)
        with pytest.raises(RuntimeError, match="outside model forward"):
            model.block(torch.zeros((1, 1, 4), dtype=torch.float16))
