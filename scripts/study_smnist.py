"""Which settings work best on sequential MNIST? A study in stages, on a CPU.

    python scripts/study_smnist.py screen     many settings, few epochs, one seed
    python scripts/study_smnist.py confirm    the best settings again, longer, three seeds
    python scripts/study_smnist.py final      the chosen setting at several sizes, with the test set
    python scripts/study_smnist.py bounded    HORN only: the final stage again, with a limit on the learned periods

With --model gru or --model lstm the same stages run for a GRU or LSTM: same training recipe,
same selection rule, same seeds, about the same number of parameters.

The bounded stage was added after the final one: in some of those runs an oscillator became so
fast that the update was unstable, and the loss was not a number for a few epochs. No other
setting differs.

Settings are chosen on 5,000 held-out training images. Only the last two stages look at the
test set. Runs that are already finished are skipped, so a stage can be stopped and
started again. Results go to results/study/<stage>/<run> for HORN and to
results/study_gru and results/study_lstm for the other two.
"""

from __future__ import annotations

import argparse
import itertools
import json
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))  # so the script runs from a fresh clone without installing

from horndyn.model import MATCHED_SIZES  # noqa: E402
from horndyn.training import fmt_time  # noqa: E402

ALL = "omega,gamma,alpha"
COMMON = ["--batch-size", "64", "--workers", "0", "--val-size", "5000", "--clip", "1", "--cosine"]
SEEDS = {"screen": (1,), "confirm": (1, 2, 3), "final": (11, 12, 13, 14, 15)}  # the final seeds are new
SEEDS["bounded"] = SEEDS["final"]
TEST_STAGES = ("final", "bounded")
MIN_PERIOD = 4  # steps; the update is unstable below a little over pi


def settings_name(s):
    if "long_memory" in s:  # GRU or LSTM
        start = "longmemory" if s["long_memory"] else "default"
        return f"n{s['nodes']}_{start}_lr{s['lr']:g}_ep{s['epochs']}"
    learn = "learned" if s["learn"] else "fixed"
    name = f"n{s['nodes']}_{learn}_spread{s['spread']:g}_gamma{s['gamma']:g}_lr{s['lr']:g}_ep{s['epochs']}"
    return name + (f"_minperiod{s['min_period']:g}" if "min_period" in s else "")


def screen_settings(model="horn"):
    if model != "horn":
        grid = list(itertools.product((0.03, 0.01, 0.003), (True, False)))
        # Added after the grid had run: for both models its best learning rate was the largest one in it.
        # The default start already fails to train at 0.03, so only the long-memory start goes higher.
        grid.append((0.06, True))
        return [dict(nodes=MATCHED_SIZES["10k"][model], long_memory=long_memory, lr=lr, epochs=8)
                for lr, long_memory in grid]
    grid = list(itertools.product((0.01, 0.003), (0.01, 0.003, 0.001), (1, 4), (ALL, "")))
    # Added after the grid had run: its best learning rate and spread were the largest ones in it.
    # A spread above 8.9 is not possible, the fastest nodes would pass omega h = 2 and be unstable.
    grid += [(lr, 0.003, spread, learn)
             for lr, spread in ((0.01, 8), (0.02, 8), (0.02, 4), (0.03, 4)) for learn in (ALL, "")]
    return [dict(nodes=94, learn=learn, spread=spread, gamma=gamma, lr=lr, epochs=8)
            for lr, gamma, spread, learn in grid]


def finished(folder):
    """[(mean best validation accuracy, settings, number of seeds)], best first."""
    runs = {}
    for path in folder.glob("*/summary.json"):
        s = json.loads((path.parent / "settings.json").read_text())
        runs.setdefault(json.dumps(s, sort_keys=True), []).append(json.loads(path.read_text())["best_val_acc_mean"])
    return sorted(((statistics.mean(acc), json.loads(s), len(acc)) for s, acc in runs.items()),
                  key=lambda r: r[0], reverse=True)


def is_plain(s):
    return not s["long_memory"] if "long_memory" in s else not s["learn"] and s["spread"] == 1


def confirm_settings(results, top=3, epochs=20):
    """The best few settings of the screen, and the best plain one: for HORN nothing learned and
    no spread of periods, for a GRU or LSTM the default start."""
    ranked = [s for _, s, _ in finished(results / "screen")]
    plain = next(s for s in ranked if is_plain(s))
    chosen = ranked[:top] + [plain] * (plain not in ranked[:top])
    return [{**s, "epochs": epochs} for s in chosen]


def final_settings(results, sizes, epochs):
    best = finished(results / "confirm")[0][1]
    return [{**best, "nodes": n, "epochs": epochs} for n in sizes]


def command(s, seed, stage, out, data, model="horn"):
    cmd = [sys.executable, str(REPO / "scripts" / "train_smnist.py"), "--model", model, *COMMON, "--nodes", s["nodes"],
           "--lr", s["lr"], "--epochs", s["epochs"], "--seed", seed, "--data", data, "--out", out]
    if model == "horn":
        cmd += ["--learn", s["learn"], "--omega-spread", s["spread"], "--gamma", s["gamma"]]
        cmd += ["--min-period", s["min_period"]] if "min_period" in s else []
    elif s["long_memory"]:
        cmd.append("--long-memory")
    return [str(c) for c in cmd + ([] if stage in TEST_STAGES else ["--skip-test"])]


def run_all(jobs, n_parallel):
    """jobs: [(name, command, log file)]. Keeps n_parallel of them going, one thread each."""
    env = dict(os.environ, OMP_NUM_THREADS="1")
    waiting, running, done, failed, start = list(jobs), [], 0, [], time.time()
    while waiting or running:
        while waiting and len(running) < n_parallel:
            name, cmd, log = waiting.pop(0)
            log.parent.mkdir(parents=True, exist_ok=True)
            running.append((name, subprocess.Popen(cmd, env=env, stdout=open(log, "w"), stderr=subprocess.STDOUT), log))
        time.sleep(1)
        for item in [r for r in running if r[1].poll() is not None]:
            running.remove(item)
            name, process, log = item
            done += 1
            if process.returncode:
                failed.append(name)
            result = next((line for line in reversed(log.read_text().splitlines()) if "accuracy" in line), "no result")
            elapsed = time.time() - start
            print(f"[{done}/{len(jobs)}] {100 * done / len(jobs):3.0f}%  {name}: "
                  f"{'FAILED, see ' + str(log) if process.returncode else result}  "
                  f"eta {fmt_time(elapsed / done * (len(jobs) - done))}", flush=True)
    return failed


def main(argv=None):
    p = argparse.ArgumentParser(description="Study of settings on sequential MNIST.")
    p.add_argument("stage", choices=list(SEEDS))
    p.add_argument("--model", choices=["horn", "gru", "lstm"], default="horn")
    p.add_argument("--jobs", type=int, default=8, help="runs at the same time, one thread each")
    p.add_argument("--results", help="default: results/study, or results/study_<model> for a GRU or LSTM")
    p.add_argument("--data", default=str(REPO / "data"))
    p.add_argument("--sizes", default="2.5k,10k", help="parameter budgets in the last two stages")
    p.add_argument("--final-epochs", type=int, default=30)
    args = p.parse_args(argv)
    if args.stage == "bounded" and args.model != "horn":
        p.error("only HORN has periods to limit")

    results = Path(args.results or REPO / "results" / ("study" if args.model == "horn" else f"study_{args.model}"))
    sizes = [MATCHED_SIZES[size][args.model] for size in args.sizes.split(",")]
    settings = (screen_settings(args.model) if args.stage == "screen" else confirm_settings(results) if args.stage == "confirm"
                else final_settings(results, sizes, args.final_epochs))
    if args.stage == "bounded":
        settings = [{**s, "min_period": MIN_PERIOD} for s in settings]
    jobs = []
    for seed, s in itertools.product(SEEDS[args.stage], settings):
        out = results / args.stage / f"{settings_name(s)}_seed{seed}"
        if (out / "summary.json").is_file():
            continue
        out.mkdir(parents=True, exist_ok=True)
        (out / "settings.json").write_text(json.dumps(s))
        jobs.append((out.name, command(s, seed, args.stage, out, args.data, args.model), out / "log.txt"))
    print(f"{args.model} {args.stage}: {len(jobs)} runs, {args.jobs} at a time", flush=True)
    failed = run_all(jobs, args.jobs)
    for acc, s, seeds in finished(results / args.stage):
        print(f"{acc:.4f}  {settings_name(s)}  ({seeds} seed{'s' * (seeds > 1)})")
    if failed:
        raise SystemExit(f"{len(failed)} runs failed: {', '.join(failed)}")


if __name__ == "__main__":
    main()
