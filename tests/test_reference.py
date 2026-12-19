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
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "check_reference.py"
spec = importlib.util.spec_from_file_location("check_reference", SCRIPT)
check_reference = importlib.util.module_from_spec(spec)
spec.loader.exec_module(check_reference)


def test_ensemble_matches_the_reference_outputs_and_gradients(request):
    path = request.config.getoption("--ref")
    if path is None:
        pytest.skip("reference not given (pass --ref=path/to/model.py)")
    if not Path(path).is_file():
        pytest.skip(f"reference not found at {path}")
    rows = check_reference.compare(check_reference.load_reference(path))
    assert len(rows) == 3
    for row in rows:
        assert row["output_diff"] < 1e-12
        assert row["grad_diff"] < 1e-11 * max(1.0, row["grad_size"])
