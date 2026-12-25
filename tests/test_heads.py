"""Independent gradient and causal prediction checks for the prediction heads."""

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from engramer import BytePredictor, EngramAdapter, LogisticHead


@pytest.mark.parametrize("kind", ["quadratic", "l1", "l2"])
@pytest.mark.parametrize("classes", [1, 3])
def test_update_matches_autograd(kind, classes):
    head = LogisticHead(2, kind, classes=classes, seed=13, device="cpu")
    x = torch.tensor([[2.0, 0.1], [0.1, -1.0], [-0.5, 1.0]])
    y = torch.tensor([-1.0, 1.0, -1.0]) if classes == 1 else torch.tensor([0, 2, 1])
    lr, decay = 0.03, 0.1
    if kind == "quadratic":
        params = [head.u, head.v]
    else:
        head.w.fill_(0.01)
        params = [head.w]
    before = [p.clone().requires_grad_() for p in params]
    w = before[0] ** 2 - before[1] ** 2 if kind == "quadratic" else before[0]
    if classes == 1:
        offset = None
        loss = F.softplus(-y * (x @ w)).mean()
    else:
        offset = torch.eye(3)
        bias = head.bias.clone().requires_grad_()
        loss = F.cross_entropy(x @ w.T + bias + offset, y)
    if kind != "l1":
        loss = loss + decay / 2 * sum(p.square().sum() for p in before)
    loss.backward()
    head.step(x, y, lr, decay, offset)
    for i, p in enumerate(before):
        expected = p - lr * p.grad
        if kind == "l1":
            expected = expected.sign() * (expected.abs() - lr * decay).clamp(min=0)
        actual = (head.u, head.v)[i] if kind == "quadratic" else head.w
        torch.testing.assert_close(actual, expected)
    if classes > 1:
        torch.testing.assert_close(head.bias, bias - lr * bias.grad)


def test_invalid_batch_fails_before_mutation():
    head = LogisticHead(2, device="cpu")
    before = head.weight
    for n, y in [(0, []), (2, [1]), (2, [0, 1])]:
        with pytest.raises(ValueError):
            head.step(torch.zeros(n, 2), torch.tensor(y), 0.1, 0.0)
    with pytest.raises(ValueError, match="offset"):
        head.step(torch.zeros(2, 2), torch.ones(2), 0.1, 0.0, torch.ones(2, 1))
    torch.testing.assert_close(head.weight, before)


def test_effective_features_and_initialization():
    head = LogisticHead(3, "l1")
    assert head.effective_features() == 0
    head.w[:] = [1.0, 0.0, -1.0]
    assert head.effective_features() == 2
    assert LogisticHead(3, noise=0).effective_features() == 0
    torch.testing.assert_close(LogisticHead(4, seed=13).weight, LogisticHead(4, seed=13).weight)


def test_frozen_suffix_offsets_and_stateless_generation():
    memory = EngramAdapter.fit([b"a\x00b"], vocab_size=256, min_order=1, max_order=2)
    head = LogisticHead(7, "l2", classes=256)
    base = BytePredictor(head, 2)
    hybrid = BytePredictor(head, 2, memory)
    assert np.array_equal(base.next_logits(b"x"), hybrid.next_logits(b"x"))
    assert hybrid.generate(b"a", 2) == b"\x00b"
    assert hybrid.generate(b"othera", 2) == b"\x00b"
    assert np.array_equal(hybrid.next_logits(b"ax\x00"), hybrid.next_logits(b"x\x00"))
    assert base.generate(b"a", 2) == b"\x00\x00"
    with pytest.raises(ValueError):
        base.generate(b"", 2)
    with pytest.raises(ValueError):
        BytePredictor(head, order=1, memory=memory)


@pytest.mark.parametrize("kind", ["quadratic", "l1", "l2"])
@pytest.mark.parametrize("classes", [1, 3])
def test_numpy_and_tensor_updates_agree(kind, classes):
    native = LogisticHead(4, kind, classes=classes, noise=0)
    tensor = LogisticHead(4, kind, classes=classes, noise=0, device="cpu")
    rng = np.random.default_rng(20)
    x = rng.standard_normal((5, 4)).astype(np.float32)
    y = np.array([-1, 1, 1, -1, 1] if classes == 1 else [1, 2, 0, 0, 1])
    for _ in range(4):
        native.step(x, y, 0.05, 0.001)
        tensor.step(torch.from_numpy(x), torch.from_numpy(y), 0.05, 0.001)
    np.testing.assert_allclose(
        native.logits(x), tensor.logits(torch.from_numpy(x)).numpy(), rtol=1e-5, atol=3e-6
    )


def test_fit_bytes_uses_memory_by_default_and_keeps_documents_separate():
    docs = ["猫です", b"a\x00b"]
    kwargs = {"steps": 3, "dim": 16, "batch_size": 8}
    model = BytePredictor.fit(iter(docs), **kwargs)
    assert model.head.kind == "quadratic"
    assert model.memory.lookup(b"b") == {}
    assert model.memory.lookup("す".encode()) == {}
    assert model.generate(b"a", 2) == b"\x00b"
    assert model.generate("猫".encode(), 6) == "です".encode()
    p = model.predict_proba(b"a")
    assert p.shape == (256,) and np.all(p > 0) and p.sum() == pytest.approx(1)
    tensor = BytePredictor.fit(docs, device="cpu", **kwargs)
    np.testing.assert_allclose(p, tensor.predict_proba(b"a").numpy(), atol=1e-6)
    with pytest.raises(TypeError):
        BytePredictor.fit("single")
    with pytest.raises(ValueError):
        BytePredictor.fit([b"", b"x"])


@pytest.mark.parametrize("device", [None, "cpu"])
def test_unsigned_targets_are_converted_before_negation(device):
    head = LogisticHead(1, "l2", device=device)
    x = np.ones((1, 1), dtype=np.float32)
    y = np.ones(1, dtype=np.uint8)
    if device:
        x, y = torch.from_numpy(x), torch.from_numpy(y)
    head.step(x, y, 0.1, 0)
    assert head.weight.item() == pytest.approx(0.05)
    with pytest.raises(ValueError, match="binary"):
        head.step(x, y * 255, 0.1, 0)
