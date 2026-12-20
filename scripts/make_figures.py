"""Draw every figure from the saved results.

    python scripts/make_figures.py

Reads results/ and writes PNG files to figures/. A figure whose results are missing is
left out, and the script says so. Nothing is computed here beyond means and standard
deviations, so the figures show exactly what the result files hold.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

REPO = Path(__file__).resolve().parents[1]

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
BLUES = LinearSegmentedColormap.from_list("blues", ["#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"])
MODEL_COLOURS = {"HORN": BLUE, "GRU": ORANGE, "LSTM": AQUA}

plt.rcParams.update({
    "figure.facecolor": "white", "axes.facecolor": "white", "savefig.dpi": 200, "font.size": 9,
    "text.color": INK, "axes.labelcolor": MUTED, "axes.titlecolor": INK, "axes.titlesize": 10,
    "axes.titlelocation": "left", "xtick.color": MUTED, "ytick.color": MUTED, "axes.edgecolor": "#cccccc",
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.6, "axes.axisbelow": True, "lines.linewidth": 1.8, "lines.solid_capstyle": "round",
    "legend.frameon": False, "legend.labelcolor": INK, "figure.constrained_layout.use": True})


class Missing(Exception):
    """The results a figure needs are not there."""


def read_json(path):
    if not path.is_file():
        raise Missing(path)
    return json.loads(path.read_text())


def read_log(folder):
    if not (folder / "log.jsonl").is_file():
        raise Missing(folder / "log.jsonl")
    return [json.loads(line) for line in (folder / "log.jsonl").read_text().splitlines()]


def smnist_curves(results):
    """{model: [seeds, epochs] validation accuracy} from the E3 runs."""
    horn = np.array([row["val_acc"] for row in read_log(results / "e3" / "horn43_k3_seed1")]).T
    curves = {"HORN": horn}
    for name in ("gru", "lstm"):
        folders = sorted((results / "e3").glob(f"{name}_seed*"))
        if not folders:
            raise Missing(results / "e3" / f"{name}_seed*")
        curves[name.upper()] = np.array([[row["val_acc"][0] for row in read_log(f)] for f in folders])
    return curves


def beat_runs(results):
    """[(label, tempos.json, analysis.json)] for the two E5 training sets."""
    runs = []
    for folder in sorted((results / "beat").glob("*_cont*"), key=lambda p: int(p.name.split("_cont")[1])):
        if (folder / "analysis.json").is_file():
            seconds = int(folder.name.split("_cont")[1]) / 1000
            runs.append((f"trained to continue for {seconds:g} s",
                         read_json(folder / "tempos.json"), read_json(folder / "analysis.json")))
    if not runs:
        raise Missing(results / "beat" / "*/analysis.json")
    return runs


def reference_line(ax, value, text, axis="y", side="left"):
    draw = ax.axhline if axis == "y" else ax.axvline
    draw(value, color=MUTED, linewidth=1.2, linestyle=(0, (5, 3)), zorder=1)
    if axis == "y":
        ax.annotate(text, (0.01 if side == "left" else 0.98, value), xycoords=("axes fraction", "data"),
                    xytext=(0, 3), textcoords="offset points", ha=side, color=MUTED, fontsize=8)


# ---------------------------------------------------------------- figures


def fig_smnist(results):
    curves = smnist_curves(results)
    fig, ax = plt.subplots(figsize=(5.6, 3.4))
    for model, acc in curves.items():
        epochs = np.arange(1, acc.shape[1] + 1)
        mean, sd = acc.mean(0), acc.std(0, ddof=1) if len(acc) > 1 else 0 * acc[0]
        ax.fill_between(epochs, mean - sd, mean + sd, color=MODEL_COLOURS[model], alpha=0.15, linewidth=0)
        ax.plot(epochs, mean, color=MODEL_COLOURS[model], marker="o", markersize=5,
                markeredgecolor="white", markeredgewidth=0.8, label=model)
    ax.set(xlabel="Epoch", ylabel="Validation accuracy", title="Sequential MNIST, about 2.5k parameters")
    ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
    ax.legend(title=f"Mean and sd, {len(curves['HORN'])} seeds", title_fontsize=8, loc="center right")
    return fig


def fig_study(results):
    """Validation error during the last stage of study_smnist.py, one panel per network size. For HORN
    these are the runs with limited periods, in which the loss stays finite."""
    runs = {}
    for model, name in (("HORN", "study/bounded"), ("GRU", "study_gru/final"), ("LSTM", "study_lstm/final")):
        for path in sorted((results / name).glob("*/summary.json")):
            nodes = read_json(path.with_name("config.json"))["n_hidden"]
            runs.setdefault(model, {}).setdefault(nodes, []).append([r["val_acc"][0] for r in read_log(path.parent)])
        if model not in runs:
            raise Missing(results / name)
    n_sizes = len(runs["HORN"])
    fig, axes = plt.subplots(1, n_sizes, figsize=(3.7 * n_sizes, 3.4), sharey=True, squeeze=False)
    for i, ax in enumerate(axes[0]):
        for model, sizes in runs.items():
            nodes = sorted(sizes)[i]
            error = 100 * (1 - np.array(sizes[nodes]))
            epochs = np.arange(1, error.shape[1] + 1)
            ax.fill_between(epochs, error.min(0), error.max(0), color=MODEL_COLOURS[model], alpha=0.15, linewidth=0)
            ax.plot(epochs, np.median(error, 0), color=MODEL_COLOURS[model], label=f"{model}, {nodes} nodes")
        ax.set(xlabel="Epoch", yscale="log", title=("About 2.5k parameters", "About 10k parameters")[i])
        ax.yaxis.set_major_locator(matplotlib.ticker.FixedLocator([1, 2, 5, 10, 20, 50, 100]))
        ax.yaxis.set_major_formatter(matplotlib.ticker.FormatStrFormatter("%g"))
        ax.yaxis.set_minor_locator(matplotlib.ticker.NullLocator())
        ax.legend(title=f"Median and range, {len(error)} seeds", title_fontsize=8, loc="upper right")
    axes[0, 0].set_ylabel("Validation error (%)")
    return fig


def fig_throughput(results):
    path = results / "e2" / "bench" / "bench.csv"
    if not path.is_file():
        raise Missing(path)
    with open(path) as f:
        rows = list(csv.DictReader(f))
    device = read_json(path.with_name("bench.json"))["device"]
    cases = list(dict.fromkeys(r["case"] for r in rows))
    precisions = list(dict.fromkeys(r["precision"] for r in rows))
    fig, axes = plt.subplots(1, len(precisions), figsize=(7.4, 0.36 * len(cases) + 1.1), sharey=True, sharex=True)
    for ax, precision in zip(np.atleast_1d(axes), precisions):
        values = [next(float(r["ms_per_model"]) for r in rows if r["case"] == c and r["precision"] == precision)
                  for c in cases]
        ax.barh(range(len(cases)), values, height=0.55, color=BLUE)
        for i, v in enumerate(values):
            ax.annotate(f"{v:,.0f}" if v >= 10 else f"{v:.1f}", (v, i), xytext=(4, 0),
                        textcoords="offset points", va="center", fontsize=8)
        ax.set(title=precision, xlabel="ms per model and training step")
        ax.grid(axis="y", visible=False)
        ax.margins(x=0.14)
    axes = np.atleast_1d(axes)
    axes[0].set_yticks(range(len(cases)), cases)
    axes[0].invert_yaxis()
    fig.suptitle(f"Time for one training step, {device}", x=0.01, ha="left", fontsize=10)
    return fig


def fig_two_gpus(results):
    speed = {}
    for folder in (results / "e6" / "ddp").glob("*gpu"):
        config = read_json(folder / "config.json")
        speed[config["n_hidden"], config["world_size"]] = read_log(folder)[-1]["seqs_per_s"]
    if not speed:
        raise Missing(results / "e6" / "ddp")
    nodes = sorted({n for n, _ in speed})
    fig, ax = plt.subplots(figsize=(5.6, 3.4))
    for gpus, colour, label in ((1, BLUE, "1 GPU"), (2, ORANGE, "2 GPUs")):
        ax.plot(nodes, [speed[n, gpus] for n in nodes], color=colour, marker="o", markersize=5,
                markeredgecolor="white", markeredgewidth=0.8, label=label)
    for n in nodes:
        ax.annotate(f"{speed[n, 2] / speed[n, 1]:.2f}x", (n, max(speed[n, 1], speed[n, 2])), xytext=(0, 8),
                    textcoords="offset points", ha="center", fontsize=8)
    ax.set_xscale("log", base=2)
    ax.set_xticks(nodes, nodes)
    ax.minorticks_off()
    ax.set(xlabel="Nodes", ylabel="Training sequences per second", title="Two GPUs against one, same global batch")
    ax.set_ylim(0, 1.15 * max(speed.values()))
    ax.margins(x=0.08)
    ax.legend(title="Labels: speed-up from the second GPU", title_fontsize=8, loc="lower left")
    return fig


def fig_sweep(results):
    folder = results / "e4" / "grid4x4_seed1"
    summary = read_json(folder / "summary.json")
    omegas = sorted({m["omega"] for m in summary["members"]}, reverse=True)
    gammas = sorted({m["gamma"] for m in summary["members"]})
    grid = np.full((len(gammas), len(omegas)), np.nan)
    for m in summary["members"]:
        grid[gammas.index(m["gamma"]), omegas.index(m["omega"])] = m["test_acc"]
    fig, ax = plt.subplots(figsize=(4.8, 3.6))
    image = ax.imshow(grid, cmap=BLUES, aspect="auto")
    middle = (np.nanmin(grid) + np.nanmax(grid)) / 2
    for i in range(len(gammas)):
        for j in range(len(omegas)):
            ax.text(j, i, f"{grid[i, j]:.2f}", ha="center", va="center",
                    color="white" if grid[i, j] > middle else INK)
    ax.set_xticks(range(len(omegas)), [f"{2 * np.pi / w:.0f}" for w in omegas])
    ax.set_yticks(range(len(gammas)), [f"{g:g}" for g in gammas])
    ax.set(xlabel="Natural period (steps)", ylabel="Damping gamma",
           title=f"Test accuracy of {len(summary['members'])} HORNs from one ensemble run")
    ax.grid(False)
    ax.spines[:].set_visible(False)
    fig.colorbar(image, ax=ax, label="Test accuracy").outline.set_visible(False)
    return fig


def fig_beat_traces(results):
    runs = beat_runs(results)
    tempos = list(runs[0][2]["members"][0]["traces"])
    fig, axes = plt.subplots(len(tempos), len(runs), figsize=(3.9 * len(runs), 1.35 * len(tempos) + 0.5),
                             sharex=True, sharey=True, squeeze=False)
    for col, (label, _, analysis) in enumerate(runs):
        dt, sync = analysis["dt_ms"] / 1000, analysis["sync_ms"] / 1000
        for row, tempo in enumerate(tempos):
            ax = axes[row, col]
            trace = np.array(analysis["members"][0]["traces"][tempo])
            t = np.arange(len(trace)) * dt
            ax.axvspan(0, sync, color="#f2f2f2", linewidth=0, zorder=0)
            ax.plot(t, (np.cos(2 * np.pi * float(tempo) * t) + 1) / 2, color="#bbbbbb", linewidth=0.8, label="target")
            ax.plot(t, trace, color=BLUE, linewidth=1.2, label="HORN")
            ax.set_title(f"{tempo} Hz" if row else f"{label.capitalize()}\n{tempo} Hz")
            ax.margins(x=0)
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="outside lower center", ncols=2, fontsize=8)
    axes[0, 0].set_ylim(-0.2, 1.55)
    axes[0, 0].annotate("pulses on", (0.01, 0.97), xycoords="axes fraction", va="top", color=MUTED, fontsize=8)
    for ax in axes[-1]:
        ax.set_xlabel("Time (s)")
    for ax in axes[:, 0]:
        ax.set_ylabel("Output")
    return fig


def fig_beat_tempo(results):
    runs = beat_runs(results)
    fig, axes = plt.subplots(1, len(runs), figsize=(3.5 * len(runs), 3.4), sharex=True, sharey=True, squeeze=False)
    for ax, (label, tempos, _) in zip(axes[0], runs):
        ax.plot([1, 9.5], [1, 9.5], color=MUTED, linewidth=1.2, linestyle=(0, (5, 3)), zorder=1)
        for sets, colour, name in ((("train",), BLUE, "tempos used in training"),
                                   (("interpolation", "extrapolation"), ORANGE, "new tempos")):
            points = [(r["target_hz"], r["produced_hz"]) for m in tempos["members"] for r in m["trained_window"]
                      if r["set"] in sets and r["produced_hz"] is not None]
            if points:
                ax.scatter(*zip(*points), s=34, color=colour, edgecolor="white", linewidth=0.8, label=name, zorder=3)
        ax.set(title=label.capitalize(), xlabel="Tempo asked for (Hz)")
    axes[0, 0].set_ylabel("Tempo produced after the pulses (Hz)")
    axes[0, 0].legend(loc="upper left", fontsize=8)
    return fig


def fig_cue_sweep(results):
    runs = beat_runs(results)
    fig, axes = plt.subplots(2, len(runs), figsize=(3.9 * len(runs), 5.0), sharex=True, sharey="row", squeeze=False)
    for col, (label, _, analysis) in enumerate(runs):
        top, bottom = axes[:, col]
        for ax in (top, bottom):
            ax.axvspan(2, 8, color="#f2f2f2", linewidth=0, zorder=0)
        tempos = [r["tempo_hz"] for r in analysis["members"][0]["sweep"]]
        bottom.plot(tempos, tempos, color=MUTED, linewidth=1.2, linestyle=(0, (5, 3)), zorder=1, label="tempo asked for")
        left = 0
        for member, marker, size in zip(analysis["members"], "osD", (80, 26, 16)):  # networks can share a rhythm
            top.plot(tempos, [r["radius"] for r in member["sweep"]], color=BLUE, linewidth=1.2, marker=marker,
                     markersize=3.5, label=f"network {member['member'] + 1}")
            points = [(r["tempo_hz"], r["late_hz_after_beat"]) for r in member["sweep"]
                      if r["late_size_after_beat"] > analysis["persists_above"]]
            left += len(points)
            if points:
                bottom.scatter(*zip(*points), s=size, marker=marker, color=BLUE, edgecolor="white", linewidth=0.8, zorder=3)
        if not left:
            bottom.annotate("no oscillation left\nat any cue", (0.97, 0.06), xycoords="axes fraction", ha="right",
                            color=MUTED, fontsize=8)
        reference_line(top, 1.0, "above 1 the fixed point is unstable", side="right")
        top.set_title(label.capitalize())
        bottom.set_xlabel("Tempo asked for by the cue (Hz)")
    axes[0, 0].set_ylabel("Spectral radius at the fixed point")
    axes[1, 0].set_ylabel(f"Rhythm after {runs[0][2]['seconds_followed']:g} s (Hz)")
    axes[1, 0].annotate("tempos used\nin training", (5, 0.97), xycoords=("data", "axes fraction"), ha="center",
                        va="top", color=MUTED, fontsize=8)
    handles = [h for ax in (axes[0, 0], axes[1, 0]) for h in ax.get_legend_handles_labels()[0]]
    fig.legend(handles=handles, loc="outside lower center", ncols=4, fontsize=8)
    return fig


def fig_tempo_kept(results):
    """The strongest frequency over time after the pulses stop, one panel per network."""
    runs = beat_runs(results)
    n = len(runs[0][2]["members"])
    fig, axes = plt.subplots(len(runs), n, figsize=(2.7 * n, 2.5 * len(runs) + 0.3), sharex=True, sharey=True,
                             squeeze=False)
    for row, (label, _, analysis) in enumerate(runs):
        for ax, member in zip(axes[row], analysis["members"]):
            for beat in (b for b in member["beats"] if b["set"] == "train"):
                hz = np.array([np.nan if v is None else v for v in beat["hz"]])
                t = analysis["tempo_window_s"] / 2 + np.arange(len(hz)) * analysis["window_s"]
                ax.plot(t, hz, color=BLUE, linewidth=1.3, alpha=0.85)
                if beat["kept_s"] is not None:  # where the tempo is lost
                    ax.plot(beat["kept_s"], beat["tempo_hz"], "o", color=ORANGE, markersize=5,
                            markeredgecolor="white", markeredgewidth=0.8, zorder=3)
            ax.set_title(f"{label.capitalize()}\nnetwork {member['member'] + 1}" if ax is axes[row, 0]
                         else f"network {member['member'] + 1}")
            ax.set(xscale="log", ylim=(1, 9), yticks=range(2, 9), xlim=(0.9, analysis["seconds_followed"]))
            ax.set_xticks([1, 10, 100], ["1", "10", "100"])
        axes[row, 0].set_ylabel("Strongest rhythm (Hz)")
    for ax in axes[-1]:
        ax.set_xlabel("Seconds after the pulses stop")
    fig.legend(handles=[plt.Line2D([], [], color=BLUE, linewidth=1.3, label="one line per trained tempo, drawn while it sounds"),
                        plt.Line2D([], [], color=ORANGE, marker="o", linestyle="", markersize=5, label="tempo lost")],
               loc="outside lower center", ncols=2, fontsize=8)
    return fig


def fig_eigenvalues(results):
    runs = beat_runs(results)
    cues = list(runs[0][2]["members"][0]["eigenvalues"])
    fig, axes = plt.subplots(1, len(runs), figsize=(3.6 * len(runs), 3.7), sharex=True, sharey=True, squeeze=False)
    angle = np.linspace(0, np.pi, 400)
    for ax, (label, _, analysis) in zip(axes[0], runs):
        ax.plot(np.cos(angle), np.sin(angle), color=MUTED, linewidth=1.2, linestyle=(0, (5, 3)), zorder=1)
        for cue, colour in zip(cues, ("#84b9f3", "#257de0", "#0e3d7e")):
            lam = np.array(analysis["members"][0]["eigenvalues"][cue])
            lam = lam[lam[:, 1] >= 0]
            ax.scatter(lam[:, 0], lam[:, 1], s=16, color=colour, edgecolor="white", linewidth=0.4,
                       label=f"cue {cue}", zorder=3)
        ax.set(title=label.capitalize(), xlabel="Real part", xlim=(0.86, 1.03), ylim=(-0.01, 0.46))
    axes[0, 0].set_ylabel("Imaginary part")
    axes[0, 0].legend(loc="lower left", fontsize=8)
    axes[0, 0].annotate("unit circle", (0.955, 0.30), xytext=(10, 6), textcoords="offset points", color=MUTED, fontsize=8)
    return fig


FIGURES = {"smnist_curves": fig_smnist, "study": fig_study, "throughput": fig_throughput, "two_gpus": fig_two_gpus, "omega_gamma_sweep": fig_sweep,
           "beat_traces": fig_beat_traces, "beat_tempo": fig_beat_tempo, "tempo_kept": fig_tempo_kept,
           "cue_sweep": fig_cue_sweep,
           "eigenvalues": fig_eigenvalues}


def main(argv=None):
    p = argparse.ArgumentParser(description="Draw the figures from saved results.")
    p.add_argument("--results", default=str(REPO / "results"))
    p.add_argument("--out", default=str(REPO / "figures"))
    args = p.parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    drawn = []
    for name, draw in FIGURES.items():
        try:
            fig = draw(Path(args.results))
        except Missing as missing:
            print(f"skipped {name}: no {missing}")
            continue
        fig.savefig(out / f"{name}.png")
        plt.close(fig)
        drawn.append(name)
        print(f"drew {out / name}.png")
    return drawn


if __name__ == "__main__":
    main()
