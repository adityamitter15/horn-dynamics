"""Optional parity check against the reference HORN implementation.

The reference code (github.com/exilef/horn) is not part of this repository and
none of it is copied here. To run this test, clone it next to this repo and pass
the path to its model.py (write it as one word, --ref=PATH, or pytest reads the
path as a test location):

    git clone https://github.com/exilef/horn ../horn_ref
    pytest --ref=../horn_ref/model.py

Without --ref the test is skipped.
"""

import importlib.util
import math
from pathlib import Path

import pytest
import torch

from horndyn.model import HORN

# our parameter name -> the matching parameter in the reference model
PAIRS = [("w_ih", "i2h.weight"), ("b_ih", "i2h.bias"), ("w_hh", "h2h.weight"),
         ("b_hh", "h2h.bias"), ("w_ho", "h2o.weight"), ("b_ho", "h2o.bias")]


@pytest.fixture
def reference(request):
    path = request.config.getoption("--ref")
    if path is None:
        pytest.skip("reference not given (pass --ref=path/to/model.py)")
    if not Path(path).is_file():
        pytest.skip(f"reference not found at {path}")
    spec = importlib.util.spec_from_file_location("horn_reference", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_matches_reference_forward_and_gradients(reference, float64_default):
    n_in, n, n_out, T, B = 1, 43, 10, 784, 8
    ours = HORN(n_in, n, n_out, seed=3)
    theirs = reference.HORN(n_in, n, n_out, 1.0, 0.04, 2 * math.pi / 28, 0.01, "cpu")
    with torch.no_grad():
        for ours_name, ref_name in PAIRS:
            theirs.get_parameter(ref_name).copy_(getattr(ours, ours_name)[0])
    u = torch.rand(T, B, n_in, generator=torch.Generator().manual_seed(0))

    out_ours = ours(u)[0]
    out_theirs = theirs(u)["output"]
    assert out_ours.dtype == out_theirs.dtype == torch.float64
    assert torch.allclose(out_ours, out_theirs, rtol=0, atol=1e-12)

    out_ours.sum().backward()
    out_theirs.sum().backward()
    for ours_name, ref_name in PAIRS:
        grad_ours = getattr(ours, ours_name).grad[0]
        grad_theirs = theirs.get_parameter(ref_name).grad
        assert torch.allclose(grad_ours, grad_theirs, rtol=0, atol=1e-12), ours_name
