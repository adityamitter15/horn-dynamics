"""A two-step training run on synthetic sequential MNIST, to catch breakage in the training path."""

import pytest
import torch
import torch.nn.functional as F

from horndyn.model import MATCHED_SIZES, build_model
from horndyn.tasks import synthetic_smnist, to_sequence


@pytest.mark.parametrize("kind, ensemble", [("horn", 2), ("gru", 1), ("lstm", 1)])
def test_two_training_steps_on_synthetic_smnist(kind, ensemble):
    torch.manual_seed(0)
    images, labels = synthetic_smnist(32, seed=0)
    u = to_sequence(images)  # [784, 32, 1]
    extra = {"ensemble": ensemble, "seed": 0} if kind == "horn" else {}
    model = build_model(kind, 1, MATCHED_SIZES["2.5k"][kind], 10, **extra)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-2)
    before = [p.detach().clone() for p in model.parameters()]

    for _ in range(2):
        logits = model(u)  # [K, B, 10]
        loss = sum(F.cross_entropy(logits[k], labels) for k in range(logits.shape[0]))
        opt.zero_grad()
        loss.backward()
        assert torch.isfinite(loss)
        for p in model.parameters():
            assert torch.isfinite(p.grad).all()
            assert p.grad.abs().sum() > 0
        opt.step()

    assert logits.shape == (ensemble, 32, 10)
    for old, new in zip(before, model.parameters()):
        assert not torch.equal(old, new)
