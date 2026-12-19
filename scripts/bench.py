"""Time one training step (forward and backward) on sequential MNIST shapes.

    python scripts/bench.py --out results/bench
    python scripts/bench.py --ref ../horn_ref/model.py --out results/bench

Compares, each with and without mixed precision:

    reference        one HORN, the reference implementation (only with --ref)
    ours             one HORN
    ours compiled    one HORN with a compiled step
    ours xK          K HORNs in one ensemble, reported per model
    ours xK compiled the same with a compiled step
    GRU              torch's built-in GRU (cuDNN on a GPU), for context

Every case gets warm-up steps that are not counted, then the median over the repeats.
The GPU is synchronised before each clock reading. Writes bench.csv, bench.md and
bench.json (settings) to --out.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import platform
import statistics
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
sys.path.insert(0, str(REPO))  # so the script runs from a fresh clone without installing

from check_reference import ALPHA, GAMMA, H, load_reference  # noqa: E402
from horndyn.model import HORN, MATCHED_SIZES, GatedRNN, count_params  # noqa: E402
from horndyn.training import git_commit  # noqa: E402

COLUMNS = ["case", "precision", "models", "params_per_model", "step_ms", "step_ms_min", "step_ms_max",
           "ms_per_model", "model_seqs_per_s", "peak_mem_mb"]


def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def time_case(model, forward, u, labels, device, amp, warmup, repeats):
    """Seconds of each counted forward and backward pass."""
    dtype = torch.float16 if device.type == "cuda" else torch.bfloat16
    times = []
    for i in range(warmup + repeats):
        model.zero_grad(set_to_none=True)
        sync(device)
        start = time.perf_counter()
        with torch.autocast(device.type, dtype=dtype, enabled=amp):
            logits = forward(model, u)  # [K, B, 10]
        k = logits.shape[0]
        # summed over members, averaged over the batch
        loss = F.cross_entropy(logits.flatten(0, 1).float(), labels.repeat(k)) * k
        loss.backward()
        sync(device)
        if i >= warmup:
            times.append(time.perf_counter() - start)
    return times


def build_cases(args, device):
    """(name, models, function that builds the model, function that runs it)."""
    omega = 2 * math.pi / 28
    nodes = MATCHED_SIZES[args.size]["horn"]
    horn = dict(h=H, alpha=ALPHA, omega=omega, gamma=GAMMA, seed=0)

    def ours(k, compiled, use_scan=True):
        def build():
            model = HORN(1, nodes, 10, ensemble=k, **horn)
            model.use_scan = use_scan
            if compiled:
                model.compile_step()
            return model
        return build

    def call(model, u):
        return model(u)

    cases = []
    if args.ref:
        reference = load_reference(args.ref)
        cases.append(("reference", 1,
                      lambda: reference.HORN(1, nodes, 10, H, ALPHA, omega, GAMMA, str(device)),
                      lambda model, u: model(u)["output"][None]))
    # Mixed precision and torch.compile always use the plain loop (see horndyn/model.py).
    cases.append(("ours", 1, ours(1, False), call))
    cases.append(("ours, plain loop", 1, ours(1, False, use_scan=False), call))
    cases.append(("ours compiled", 1, ours(1, True), call))
    for k in args.ensembles:
        cases.append((f"ours x{k}", k, ours(k, False), call))
        cases.append((f"ours x{k}, plain loop", k, ours(k, False, use_scan=False), call))
        cases.append((f"ours x{k} compiled", k, ours(k, True), call))
    cases.append(("GRU", 1, lambda: GatedRNN("gru", 1, MATCHED_SIZES[args.size]["gru"], 10), call))
    if args.no_compile:
        cases = [c for c in cases if "compiled" not in c[0]]
    return cases


def markdown(rows):
    lines = ["| Case | Precision | Step (ms) | Per model (ms) | Model sequences/s | Peak memory (MB) |",
             "|---|---|---:|---:|---:|---:|"]
    for r in rows:
        mem = "" if r["peak_mem_mb"] is None else f"{r['peak_mem_mb']:.0f}"
        lines.append(f"| {r['case']} | {r['precision']} | {r['step_ms']:.1f} | {r['ms_per_model']:.1f} | "
                     f"{r['model_seqs_per_s']:,.0f} | {mem} |")
    return "\n".join(lines) + "\n"


def main(argv=None):
    p = argparse.ArgumentParser(description="Time forward and backward passes on sMNIST shapes.")
    p.add_argument("--ref", help="path to the reference model.py (optional)")
    p.add_argument("--size", choices=sorted(MATCHED_SIZES), default="2.5k", help="parameters per model")
    p.add_argument("--ensembles", type=int, nargs="*", default=[8], help="ensemble sizes to time")
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--time-steps", type=int, default=784)
    p.add_argument("--warmup", type=int, default=3)
    p.add_argument("--repeats", type=int, default=10)
    p.add_argument("--no-compile", action="store_true", help="leave out the compiled cases")
    p.add_argument("--out", default=str(REPO / "results" / "bench"))
    args = p.parse_args(argv)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    name = torch.cuda.get_device_name(device) if device.type == "cuda" else platform.processor() or "cpu"
    u = torch.rand(args.time_steps, args.batch_size, 1, device=device)
    labels = torch.randint(0, 10, (args.batch_size,), device=device)
    print(f"{name}, batch {args.batch_size}, {args.time_steps} time steps, median of {args.repeats}", flush=True)

    rows = []
    for case, k, build, forward in build_cases(args, device):
        for amp in (False, True):
            torch.manual_seed(0)
            model = build().to(device)
            if device.type == "cuda":
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats(device)
            ms = [1000 * t for t in time_case(model, forward, u, labels, device, amp, args.warmup, args.repeats)]
            median = statistics.median(ms)
            full, half = "float32", "float16" if device.type == "cuda" else "bfloat16"
            rows.append({
                "case": case, "precision": f"{half} mixed" if amp else full, "models": k,
                "params_per_model": count_params(model), "step_ms": round(median, 3),
                "step_ms_min": round(min(ms), 3), "step_ms_max": round(max(ms), 3),
                "ms_per_model": round(median / k, 3),
                "model_seqs_per_s": round(1000 * k * args.batch_size / median, 1),
                "peak_mem_mb": round(torch.cuda.max_memory_allocated(device) / 2 ** 20, 1)
                if device.type == "cuda" else None})
            r = rows[-1]
            print(f"{case:18s} {r['precision']:14s} {median:9.1f} ms per step  {r['ms_per_model']:8.1f} ms per model",
                  flush=True)
            del model

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "bench.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    (out / "bench.md").write_text(markdown(rows))
    (out / "bench.json").write_text(json.dumps({
        "args": {**vars(args), "ref": bool(args.ref)}, "device": name, "torch": torch.__version__,
        "git_commit": git_commit()}, indent=2))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
