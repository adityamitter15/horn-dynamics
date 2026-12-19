"""Check our HORN against the reference implementation, number by number.

The reference code (github.com/exilef/horn) has its own licence and is not part of
this repository. Clone it next to this one and pass the path:

    git clone https://github.com/exilef/horn ../horn_ref
    python scripts/check_reference.py --ref ../horn_ref/model.py

An ensemble of three HORNs with different natural frequencies is compared with three
separate reference models that hold the same weights: the output after 784 steps and
the gradient of every parameter. Runs in float64 and float32 on the CPU, and on the
GPU if there is one. Writes results/parity.json.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import subprocess
import sys
from pathlib import Path

import torch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))  # so the script runs from a fresh clone without installing

from horndyn.model import HORN  # noqa: E402
from horndyn.training import git_commit  # noqa: E402

# our parameter name -> the matching parameter in the reference model
PAIRS = {"w_ih": "i2h.weight", "b_ih": "i2h.bias", "w_hh": "h2h.weight",
         "b_hh": "h2h.bias", "w_ho": "h2o.weight", "b_ho": "h2o.bias"}
OMEGAS = [2 * math.pi / period for period in (14, 28, 56)]  # 28 steps is the default
ALPHA, GAMMA, H = 0.04, 0.01, 1.0


def load_reference(path):
    spec = importlib.util.spec_from_file_location("horn_reference", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def compare(reference, nodes=43, steps=784, batch=8, dtype=torch.float64, device="cpu"):
    """Largest absolute differences in output and gradients, one row per ensemble member."""
    old_dtype = torch.get_default_dtype()
    torch.set_default_dtype(dtype)  # the reference creates its state in the default dtype
    try:
        ours = HORN(1, nodes, 10, ensemble=len(OMEGAS), h=H, alpha=ALPHA, omega=OMEGAS, gamma=GAMMA,
                    seed=3).to(device)
        u = torch.rand(steps, batch, 1, generator=torch.Generator().manual_seed(0)).to(device)
        out = ours(u)
        out.sum().backward()

        rows = []
        for k, omega in enumerate(OMEGAS):
            theirs = reference.HORN(1, nodes, 10, H, ALPHA, omega, GAMMA, device)
            with torch.no_grad():
                for ours_name, ref_name in PAIRS.items():
                    theirs.get_parameter(ref_name).copy_(getattr(ours, ours_name)[k])
            ref_out = theirs(u)["output"]
            ref_out.sum().backward()
            grads = [(getattr(ours, a).grad[k], theirs.get_parameter(b).grad) for a, b in PAIRS.items()]
            rows.append({
                "omega": omega,
                "output_diff": (out[k] - ref_out).abs().max().item(),
                "output_size": ref_out.abs().max().item(),
                "grad_diff": max((a - b).abs().max().item() for a, b in grads),
                "grad_size": max(b.abs().max().item() for _, b in grads),
            })
        return rows
    finally:
        torch.set_default_dtype(old_dtype)


def main(argv=None):
    p = argparse.ArgumentParser(description="Compare our HORN with the reference implementation.")
    p.add_argument("--ref", required=True, help="path to the reference model.py")
    p.add_argument("--out", default=str(REPO / "results" / "parity.json"))
    args = p.parse_args(argv)
    reference = load_reference(args.ref)
    ref_commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=Path(args.ref).resolve().parent,
                                capture_output=True, text=True).stdout.strip() or "unknown"

    cases = [("cpu", torch.float64), ("cpu", torch.float32)]
    if torch.cuda.is_available():
        cases += [("cuda", torch.float64), ("cuda", torch.float32)]
    results = []
    print(f"{'device':6s} {'dtype':8s} {'nodes':>5s} {'omega':>6s} {'output diff':>12s} {'gradient diff':>14s}")
    for device, dtype in cases:
        for nodes in (43, 94):
            for row in compare(reference, nodes=nodes, dtype=dtype, device=device):
                name = str(dtype).removeprefix("torch.")
                results.append({"device": device, "dtype": name, "nodes": nodes, **row})
                print(f"{device:6s} {name:8s} {nodes:5d} {row['omega']:6.3f} "
                      f"{row['output_diff']:12.1e} {row['grad_diff']:14.1e}")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({
        "git_commit": git_commit(), "reference_commit": ref_commit, "torch": torch.__version__,
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "steps": 784, "batch": 8, "results": results}, indent=2))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
