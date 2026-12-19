"""The hand-written backward pass against automatic differentiation."""

import pytest
import torch

from horndyn import dynamics as D
from horndyn.model import HORN
from horndyn.scan import horn_scan
from horndyn.training import load_horn, save_horn


def small_horn(readout, learn=(), dtype=torch.float64):
    k, n = 2, 5
    gen = torch.Generator().manual_seed(3)
    return HORN(2, n, 3, ensemble=k, seed=1, readout=readout, learn=learn, alpha=0.3, h=0.9,
                omega=0.1 + 0.4 * torch.rand(k, n, generator=gen),
                gamma=0.01 + 0.05 * torch.rand(k, n, generator=gen)).to(dtype)


@pytest.mark.parametrize("readout", ["last", "all"])
@pytest.mark.parametrize("learn", [(), ("omega",), ("alpha", "gamma", "omega")])
def test_scan_matches_autograd(readout, learn):
    torch.manual_seed(0)
    u = torch.randn(60, 4, 2, dtype=torch.float64, requires_grad=True)
    results = []
    for use_scan in (True, False):
        model = small_horn(readout, learn)
        model.use_scan = use_scan
        out = model(u)
        weight = torch.randn(out.shape, dtype=torch.float64, generator=torch.Generator().manual_seed(5))
        grads = torch.autograd.grad((out * weight).sum() + out.square().sum(), [*model.parameters(), u])
        results.append([out.detach(), *grads])
    assert len(results[0]) == 1 + 6 + len(learn) + 1
    for ours, autograd in zip(*results):
        assert torch.allclose(ours, autograd, rtol=1e-10, atol=1e-12)


@pytest.mark.parametrize("keep_all", [True, False])
def test_scan_passes_gradcheck(keep_all):
    gen = torch.Generator().manual_seed(0)
    r = lambda *shape: torch.rand(*shape, dtype=torch.float64, generator=gen).requires_grad_()
    inputs = (r(6, 2, 3, 4), r(2, 4, 4), r(2, 1, 4), r(2, 1, 4), r(2, 1, 4), 0.8, keep_all)
    assert torch.autograd.gradcheck(horn_scan, inputs)


def test_learned_oscillators_start_at_their_settings_and_survive_saving(tmp_path):
    fixed, learned = small_horn("last"), small_horn("last", ("omega", "gamma"))
    u = torch.randn(30, 4, 2, dtype=torch.float64)
    assert torch.equal(fixed(u), learned(u))
    with torch.no_grad():
        learned.omega_shift += 0.5
    assert torch.allclose(learned.oscillators()[1], learned.omega * torch.e ** 0.5)
    assert not torch.allclose(fixed(u), learned(u))
    # the analysis and the saved file use the learned values, not the starting ones
    assert torch.allclose(D.extract(learned, 1).omega, learned.omega[1] * torch.e ** 0.5)
    save_horn(tmp_path / "m.pt", learned, learned.state_dict())
    again, _ = load_horn(tmp_path / "m.pt")
    assert torch.allclose(again(u.float()), learned(u).float(), atol=1e-5)
