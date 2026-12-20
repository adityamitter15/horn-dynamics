"""Turn the saved results into the tables used in the README.

    python scripts/make_tables.py

Reads results/, writes results/tables.md and copies the tables into the results section of
README.md (between its two marker comments). Tables whose results are missing are left out.
"""

from __future__ import annotations

import argparse
import json
import math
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


def larger_networks(results):
    found = []
    for one in (results / "e6" / "ddp").glob("*_1gpu"):
        config = read_json(one / "config.json")
        logs = [read_log(folder)[-1] for folder in (one, one.with_name(one.name[:-4] + "2gpu"))]
        speed = [log["seqs_per_s"] for log in logs]
        found.append((config["n_hidden"], config["args"]["batch_size"], f"{speed[0]:,.0f}", f"{speed[1]:,.0f}",
                      f"{speed[1] / speed[0]:.2f}x"))
    if not found:
        raise Missing(results / "e6" / "ddp")
    return "E6: the same comparison for larger networks, one HORN", table(
        ["Nodes", "Global batch", "1 GPU", "2 GPUs", "Speed-up"], sorted(found))


def hand_derived(results):
    path = results / "e6" / "bench" / "bench.md"
    if not path.is_file():
        raise Missing(path)
    bench = read_json(path.with_name("bench.json"))
    return (f"E6: hand-derived backward pass against automatic differentiation (plain loop), "
            f"batch {bench['args']['batch_size']}, {bench['device']}"), path.read_text().strip()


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


def smnist_tuned(results):
    """GRU and LSTM by learning rate, with gradient clipping. The choice uses validation accuracy only."""
    runs = {}
    for folder in sorted((results / "e3_tuned").glob("*_seed*")):
        if (folder / "summary.json").is_file():
            args = read_json(folder / "config.json")["args"]
            best_val = max(row["val_acc"][0] for row in read_log(folder))
            test = read_json(folder / "summary.json")["members"][0]["test_acc"]
            runs.setdefault((args["model"], args["lr"]), []).append((best_val, test))
    if not runs:
        raise Missing(results / "e3_tuned")
    chosen = {model: max((key for key in runs if key[0] == model), key=lambda key: statistics.mean(v for v, _ in runs[key]))
              for model in sorted({model for model, _ in runs})}
    rows = [[model.upper(), f"{lr:g}", len(found), mean_sd([v for v, _ in found]), mean_sd([t for _, t in found]),
             "yes" if chosen[model] == (model, lr) else ""] for (model, lr), found in sorted(runs.items())]
    return "E3: GRU and LSTM with gradient clipping at norm 1, by learning rate, 10 epochs", table(
        ["Model", "Learning rate", "Seeds", "Best validation", "Test", "Chosen on validation"], rows)


def study_runs(results, stage):
    """Finished runs of one stage of study_smnist.py: [(model, settings, folder)]."""
    runs = []
    for model, name in (("HORN", "study"), ("GRU", "study_gru"), ("LSTM", "study_lstm")):
        for path in sorted((results / name / stage).glob("*/summary.json")):
            runs.append((model, read_json(path.with_name("settings.json")), path.parent))
    if not runs:
        raise Missing(results / "study" / stage)
    return runs


def best_val(folder):
    return max(row["val_acc"][0] for row in read_log(folder))


def study_screen(results):
    """What each change to the oscillators does, with the best learning rate and damping for each row."""
    groups = {}
    for model, s, folder in study_runs(results, "screen"):
        if model == "HORN":
            groups.setdefault((s["spread"], bool(s["learn"])), []).append((best_val(folder), s["lr"], s["gamma"]))
    rows = []
    for (spread, learned), found in sorted(groups.items()):
        acc, lr, gamma = max(found)
        periods = "all 28 steps" if spread == 1 else f"{28 / spread:g} to {28 * spread:g} steps"
        rows.append([periods, "learned" if learned else "fixed", len(found), f"{acc:.4f}", f"{lr:g}", f"{gamma:g}"])
    return "Study, stage 1: best validation accuracy by kind of oscillator, 94 nodes, 8 epochs, one seed", table(
        ["Periods at the start", "Period, damping, gain", "Settings tried", "Best validation", "Learning rate", "Damping"],
        rows)


def describe(model, s):
    if model == "HORN":
        return f"spread {s['spread']:g}, {'learned' if s['learn'] else 'fixed'}, damping {s['gamma']:g}, lr {s['lr']:g}"
    return f"{'long-memory' if s['long_memory'] else 'default'} start, lr {s['lr']:g}"


def study_confirm(results):
    groups = {}
    for model, s, folder in study_runs(results, "confirm"):
        groups.setdefault((model, describe(model, s), s["epochs"]), []).append(best_val(folder))
    order = sorted(groups.items(), key=lambda item: (("HORN", "GRU", "LSTM").index(item[0][0]), -statistics.mean(item[1])))
    return "Study, stage 2: the best settings again, about 10k parameters", table(
        ["Model", "Settings", "Epochs", "Seeds", "Best validation"],
        [[model, text, epochs, len(acc), mean_sd(acc, 4)] for (model, text, epochs), acc in order])


def study_final(results):
    groups, runs = {}, study_runs(results, "final")
    try:
        runs += study_runs(results, "bounded")
    except Missing:
        pass
    for model, s, folder in runs:
        config, member = read_json(folder / "config.json"), read_json(folder / "summary.json")["members"][0]
        log = read_log(folder)
        name = f"{model}-{s['nodes']}" + (f", periods of at least {s['min_period']:g} steps" if "min_period" in s else "")
        groups.setdefault((config["params_per_model"], name, s["epochs"]), []).append(
            ([row["val_acc"][0] for row in log], member["test_acc"],
             any(not math.isfinite(row["train_loss"][0]) for row in log)))
    rows = [[name, params, epochs, f"{sum(nan for *_, nan in found)} of {len(found)}",
             mean_sd([val[0] for val, *_ in found], 4), mean_sd([max(val) for val, *_ in found], 4),
             mean_sd([test for _, test, _ in found], 4)]
            for (params, name, epochs), found in sorted(groups.items())]
    return "Study, stage 3: the chosen settings with new seeds, on the test set", table(
        ["Model", "Parameters", "Epochs", "Runs with a NaN loss on the way", "Validation, epoch 1", "Best validation",
         "Test"], rows)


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


def span(values, digits=0):
    """Median and range, as 'median (lowest to highest)'."""
    return f"{statistics.median(values):.{digits}f} ({min(values):.{digits}f} to {max(values):.{digits}f})"


def beat_mechanism(results):
    runs, rows = beat_runs(results), []
    seconds = runs[0][2]["seconds_followed"]
    for label, _, analysis in runs:
        for m in analysis["members"]:
            trained = [b for b in m["beats"] if b["set"] == "train"]
            ends = sorted({round(b["late_hz"]) for b in trained if b["oscillates_at_end"]})
            kept = [analysis["seconds_followed"] if b["kept_s"] is None else b["kept_s"] for b in trained]
            rows.append([label.capitalize(), m["member"] + 1, f"{m['max_radius_in_training_range']:.4f}",
                         span(kept, 1), f"{sum(b['kept_s'] is None for b in trained)} of {len(trained)}",
                         ", ".join(f"{hz}" for hz in ends) or "silent",
                         ", ".join(f"{c['cue']:.2f}" for c in m["crossings"]) or "none"])
    return (f"E5: what becomes of the seven trained tempos, followed for {seconds:g} s", table(
        ["Training", "Network", "Largest spectral radius, training cues", "Tempo kept for (s), median and range",
         f"Tempos still right after {seconds:g} s", "Rhythms left at the end (Hz)",
         "Cues up to 3 where the radius passes 1"], rows))


def beat_modes(results):
    """Is there a weakly damped mode at each tempo? Radius of the least damped mode near it."""
    rows = []
    for label, _, analysis in beat_runs(results):
        for title, names in (("trained", ("train",)), ("new", ("interpolation", "extrapolation"))):
            beats = [b for m in analysis["members"] for b in m["beats"] if b["set"] in names]
            modes = [(abs(b["mode_at_tempo"][0] - b["tempo_hz"]), b["mode_at_tempo"][1])
                     for b in beats if b["mode_at_tempo"] is not None]
            rows.append([label.capitalize(), title, f"{len(modes)} of {len(beats)}",
                         f"{statistics.median(d for d, _ in modes):.3f}",
                         f"{statistics.median(r for _, r in modes):.4f}"])
    tolerance = beat_runs(results)[0][2]["tempo_tolerance_hz"]
    return f"E5: the least damped mode within {tolerance:g} Hz of each tempo, medians over three networks", table(
        ["Training", "Tempos", "Mode found", "Distance from the tempo (Hz)", "Radius"], rows)


def beat_conflict(results):
    rows = []
    for label, _, analysis in beat_runs(results):
        trials = [c for m in analysis["members"] for c in m["conflict"]]
        near = analysis["tempo_tolerance_hz"]
        pulses = sum(abs(c["hz"] - c["pulses_hz"]) <= near for c in trials)
        cue = sum(abs(c["hz"] - c["cue_hz"]) <= near for c in trials)
        rows.append([label.capitalize(), len(trials), pulses, cue, len(trials) - pulses - cue])
    seconds = beat_runs(results)[0][2]["tempo_window_s"]
    return (f"E5: pulses at one trained tempo, cue for another, rhythm in the first {seconds:g} s after the pulses",
            table(["Training", "Trials", "Follows the pulses", "Follows the cue", "Neither"], rows))


def update_readme(readme, text):
    """Replace what is between the two marker comments with the tables."""
    start, end = "<!-- results:start -->", "<!-- results:end -->"
    old = readme.read_text()
    before, rest = old.split(start)
    readme.write_text(before + start + "\n\n" + text + "\n" + end + rest.split(end)[1])


TABLES = [parity, step_times, two_gpus, larger_networks, hand_derived, smnist, smnist_tuned, study_screen, study_confirm, study_final,
          beat_tempo, beat_mechanism, beat_modes, beat_conflict]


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
