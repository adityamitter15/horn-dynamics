"""Turn the saved results into the tables used in the README.

    python scripts/make_tables.py

Reads results/, writes results/tables.md and copies the tables into the results section of
README.md (between its two marker comments). Tables whose results are missing are left out.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))

from make_figures import Missing, beat_runs, read_json, read_log, smnist_curves  # noqa: E402


def mean_sd(values, digits=3):
    sd = statistics.stdev(values) if len(values) > 1 else 0.0
    return f"{statistics.mean(values):.{digits}f} ± {sd:.{digits}f}"


def table(header, rows):
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    return "\n".join(lines + ["| " + " | ".join(str(c) for c in row) + " |" for row in rows])


def parity(results):
    # the run on Kaggle covers the GPU too; the one in results/ is from a CPU
    on_gpu = results / "e2" / "parity.json"
    data = read_json(on_gpu if on_gpu.is_file() else results / "parity.json")
    groups = {}
    for r in data["results"]:
        groups.setdefault((r["device"], r["dtype"]), []).append(r)
    rows = [[device, dtype, f"{max(r['output_diff'] for r in g):.1e}", f"{max(r['grad_diff'] for r in g):.1e}"]
            for (device, dtype), g in groups.items()]
    return "E1: largest absolute difference from the reference", table(
        ["Device", "Precision", "Output", "Gradients"], rows)


def step_times(results):
    path = results / "e2" / "bench" / "bench.md"
    if not path.is_file():
        raise Missing(path)
    bench = read_json(path.with_name("bench.json"))
    return (f"E2: one forward and backward pass, {bench['args']['time_steps']} time steps, "
            f"batch {bench['args']['batch_size']}, {bench['device']}"), path.read_text().strip()


def two_gpus(results):
    rows = []
    for one in sorted((results / "e2" / "ddp").glob("*_1gpu")):
        config = read_json(one / "config.json")
        speed = [read_log(folder)[-1]["seqs_per_s"] for folder in (one, one.with_name(one.name[:-4] + "2gpu"))]
        rows.append([config["ensemble"], config["args"]["batch_size"], f"{speed[0]:,.0f}", f"{speed[1]:,.0f}",
                     f"{speed[1] / speed[0]:.2f}x"])
    if not rows:
        raise Missing(results / "e2" / "ddp")
    rows.sort(key=lambda r: r[1])
    return "E2: training sequences per second on one and two GPUs", table(
        ["HORNs", "Global batch", "1 GPU", "2 GPUs", "Speed-up"], rows)


def smnist(results):
    curves = smnist_curves(results)
    folders = {"HORN": [results / "e3" / "horn43_k3_seed1"],
               **{m: sorted((results / "e3").glob(f"{m.lower()}_seed*")) for m in ("GRU", "LSTM")}}
    epochs = [e for e in (1, 2, 5, 10) if e <= curves["HORN"].shape[1]]
    rows = []
    for model, acc in curves.items():
        test = [m["test_acc"] for f in folders[model] for m in read_json(f / "summary.json")["members"]]
        config = read_json(folders[model][0] / "config.json")
        rows.append([f"{model}-{config['n_hidden']}", config["params_per_model"]]
                    + [mean_sd(acc[:, e - 1].tolist()) for e in epochs] + [mean_sd(test)])
    return f"E3: sequential MNIST, mean ± sd over {len(curves['HORN'])} seeds", table(
        ["Model", "Parameters"] + [f"Validation, epoch {e}" for e in epochs] + ["Test"], rows)


def beat_tempo(results):
    rows = []
    for label, tempos, _ in beat_runs(results):
        for name in ("train", "interpolation", "extrapolation"):
            found = [r for m in tempos["members"] for r in m["trained_window"] if r["set"] == name]
            errors = [abs(r["produced_hz"] - r["target_hz"]) for r in found if r["produced_hz"] is not None]
            rows.append([label.capitalize(), name, f"{len(errors)} of {len(found)}",
                         f"{statistics.mean(errors):.2f}" if errors else "", f"{max(errors):.2f}" if errors else ""])
    return "E5: tempo produced after the pulses stop, three networks per row", table(
        ["Training", "Tempos", "Beat found", "Mean error (Hz)", "Largest error (Hz)"], rows)


def beat_mechanism(results):
    rows = []
    for label, _, analysis in beat_runs(results):
        for m in analysis["members"]:
            fitted = [d["fitted_decay_s"] for d in m["decay"] if d["fitted_decay_s"] is not None]
            two_states = [r["cue"] for r in m["sweep"] if (r["late_size_after_beat"] > analysis["persists_above"])
                          != (r["late_size_from_fixed_point"] > analysis["persists_above"])]
            rows.append([label.capitalize(), m["member"] + 1, f"{m['max_radius_in_training_range']:.4f}",
                         f"{sum(d['persists'] for d in m['decay'])} of {len(m['decay'])}",
                         f"{min(fitted):.2f} to {max(fitted):.2f}" if fitted else "does not fade",
                         ", ".join(f"{c['cue']:.2f}" for c in m["crossings"]) or "none", len(two_states)])
    seconds = beat_runs(results)[0][2]["seconds_followed"]
    return f"E5: how the beat is kept, followed for {seconds:g} s", table(
        ["Training", "Network", "Largest spectral radius, training cues", "Training tempos that persist",
         "Fitted decay time (s)", "Cues where the radius passes 1", "Cues where the start decides"], rows)


def update_readme(readme, text):
    """Replace what is between the two marker comments with the tables."""
    start, end = "<!-- results:start -->", "<!-- results:end -->"
    old = readme.read_text()
    before, rest = old.split(start)
    readme.write_text(before + start + "\n\n" + text + "\n" + end + rest.split(end)[1])


TABLES = [parity, step_times, two_gpus, smnist, beat_tempo, beat_mechanism]


def main(argv=None):
    p = argparse.ArgumentParser(description="Write the README tables from saved results.")
    p.add_argument("--results", default=str(REPO / "results"))
    p.add_argument("--readme", help="README to update (default: this repository's, when reading its own results)")
    args = p.parse_args(argv)
    results, parts = Path(args.results), []
    for make in TABLES:
        try:
            title, body = make(results)
        except Missing as missing:
            print(f"skipped {make.__name__}: no {missing}")
            continue
        parts.append(f"### {title}\n\n{body}\n")
    if parts:
        (results / "tables.md").write_text("\n".join(parts))
        print("\n".join(parts))
        if args.readme or results.resolve() == REPO / "results":
            update_readme(Path(args.readme or REPO / "README.md"), "\n".join(parts))
    return len(parts)


if __name__ == "__main__":
    main()
