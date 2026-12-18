import pytest
import torch


def pytest_addoption(parser):
    parser.addoption("--ref", default=None,
                     help="path to model.py of the reference HORN code (exilef/horn), "
                          "cloned outside this repo; enables the parity test")


@pytest.fixture
def float64_default():
    """Run a test with float64 as the default dtype, then restore the old default."""
    old = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    yield
    torch.set_default_dtype(old)
