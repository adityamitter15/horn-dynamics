"""Which changes make a HORN better at sequential MNIST? A study in stages, on a CPU.

    python scripts/study_smnist.py screen     many settings, few epochs, one seed
    python scripts/study_smnist.py confirm    the best settings again, longer, three seeds
    python scripts/study_smnist.py final      the chosen setting at several sizes, with the test set

Settings are chosen on 5,000 held-out training images. Only the final stage looks at the
test set. Runs that are already finished are skipped, so a stage can be stopped and
started again. Results go to results/study/<stage>/<run>.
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

from horndyn.training import fmt_time  # noqa: E402

ALL = "omega,gamma,alpha"
COMMON = ["--model", "horn", "--batch-size", "64", "--workers", "0", "--val-size", "5000", "--clip", "1", "--cosine"]
SEEDS = {"screen": (1,), "confirm": (1, 2, 3), "final": (11, 12, 13, 14, 15)}  # the final seeds are new


def settings_name(s):
    learn = "learned" if s["learn"] else "fixed"
    return f"n{s['nodes']}_{learn}_spread{s['spread']:g}_gamma{s['gamma']:g}_lr{s['lr']:g}_ep{s['epochs']}"


def screen_settings():
    return [dict(nodes=94, learn=learn, spread=spread, gamma=gamma, lr=lr, epochs=8)
            for lr, gamma, spread, learn in itertools.product((0.01, 0.003), (0.01, 0.003, 0.001), (1, 4), (ALL, ""))]


def finished(folder):
    """[(mean best validation accuracy, settings, number of seeds)], best first."""
    runs = {}
    for path in folder.glob("*/summary.json"):
        s = json.loads((path.parent / "settings.json").read_text())
        runs.setdefault(json.dumps(s, sort_keys=True), []).append(json.loads(path.read_text())["best_val_acc_mean"])
    return sorted(((statistics.mean(acc), json.loads(s), len(acc)) for s, acc in runs.items()),
                  key=lambda r: r[0], reverse=True)


def confirm_settings(results, top=3, epochs=20):
    """The best few settings of the screen, and the best one with nothing learned and no spread."""
    ranked = [s for _, s, _ in finished(results / "screen")]
    plain = next(s for s in ranked if not s["learn"] and s["spread"] == 1)
    chosen = ranked[:top] + [plain] * (plain not in ranked[:top])
    return [{**s, "epochs": epochs} for s in chosen]


def final_settings(results, sizes, epochs):
    best = finished(results / "confirm")[0][1]
    return [{**best, "nodes": n, "epochs": epochs} for n in sizes]


def command(s, seed, stage, out, data):
    cmd = [sys.executable, str(REPO / "scripts" / "train_smnist.py"), *COMMON, "--nodes", s["nodes"], "--learn", s["learn"],
           "--omega-spread", s["spread"], "--gamma", s["gamma"], "--lr", s["lr"], "--epochs", s["epochs"],
           "--seed", seed, "--data", data, "--out", out]
    return [str(c) for c in cmd + ([] if stage == "final" else ["--skip-test"])]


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
    p = argparse.ArgumentParser(description="Study of HORN settings on sequential MNIST.")
    p.add_argument("stage", choices=list(SEEDS))
    p.add_argument("--jobs", type=int, default=8, help="runs at the same time, one thread each")
    p.add_argument("--results", default=str(REPO / "results" / "study"))
    p.add_argument("--data", default=str(REPO / "data"))
    p.add_argument("--sizes", default="43,94", help="nodes per network in the final stage")
    p.add_argument("--final-epochs", type=int, default=30)
    args = p.parse_args(argv)

    results = Path(args.results)
    settings = (screen_settings() if args.stage == "screen" else confirm_settings(results) if args.stage == "confirm"
                else final_settings(results, [int(n) for n in args.sizes.split(",")], args.final_epochs))
    jobs = []
    for seed, s in itertools.product(SEEDS[args.stage], settings):
        out = results / args.stage / f"{settings_name(s)}_seed{seed}"
        if (out / "summary.json").is_file():
            continue
        out.mkdir(parents=True, exist_ok=True)
        (out / "settings.json").write_text(json.dumps(s))
        jobs.append((out.name, command(s, seed, args.stage, out, args.data), out / "log.txt"))
    print(f"{args.stage}: {len(jobs)} runs, {args.jobs} at a time", flush=True)
    failed = run_all(jobs, args.jobs)
    for acc, s, seeds in finished(results / args.stage):
        print(f"{acc:.4f}  {settings_name(s)}  ({seeds} seed{'s' * (seeds > 1)})")
    if failed:
        raise SystemExit(f"{len(failed)} runs failed: {', '.join(failed)}")


if __name__ == "__main__":
    main()
