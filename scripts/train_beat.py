"""Train HORNs to keep a beat (the synchronisation-continuation task).

The network hears a pulse on every beat for the first second, plus a constant cue
that codes the tempo, and has to go on producing the beat after the pulses stop.

    python scripts/train_beat.py --ensemble 3 --steps 2000
    python scripts/train_beat.py --ensemble 3 --steps 2000 --continuation-ms 3000

--continuation-ms is how long the network has to continue during training. After
training, every tempo is tested twice: over that same window and over the longer
--test-continuation-ms, which shows whether the beat fades or goes on.

Files written to --out:

    config.json    arguments, parameter count, environment
    log.jsonl      training loss and validation error per member during training
    tempos.json    per member and tempo: produced tempo, number of beats, time of the
                   last beat, error in the continuation phase
    model.pt       parameters of every member at its best validation step
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
import time
from dataclasses import asdict, replace
from pathlib import Path

import torch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))  # so the script runs from a fresh clone without installing

from horndyn.model import HORN, count_params, log_uniform_omega  # noqa: E402
from horndyn.tasks import (EXTRAP_TEMPOS_HZ, INTERP_TEMPOS_HZ, TRAIN_TEMPOS_HZ, BeatConfig,  # noqa: E402
                           beat_batch, beat_peaks, produced_tempo)
from horndyn.training import clip_by_member, fmt_time, git_commit, keep_member, save_horn  # noqa: E402

TEMPO_SETS = {"train": TRAIN_TEMPOS_HZ, "interpolation": INTERP_TEMPOS_HZ, "extrapolation": EXTRAP_TEMPOS_HZ}


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Train HORNs on the beat-keeping task.")
    p.add_argument("--nodes", type=int, default=64)
    p.add_argument("--ensemble", type=int, default=3, help="networks trained side by side, each with its own "
                                                           "initial weights and natural frequencies")
    p.add_argument("--alpha", type=float, default=0.04)
    p.add_argument("--gamma", type=float, default=0.01)
    p.add_argument("--period-min", type=float, default=15, help="shortest natural period, in steps")
    p.add_argument("--period-max", type=float, default=150, help="longest natural period, in steps")
    p.add_argument("--dt-ms", type=float, default=5.0)
    p.add_argument("--sync-ms", type=float, default=1000.0)
    p.add_argument("--continuation-ms", type=float, default=1000.0, help="continuation phase in training")
    p.add_argument("--test-continuation-ms", type=float, default=5000.0, help="longer window used only at test")
    p.add_argument("--noise", type=float, default=0.01)
    p.add_argument("--steps", type=int, default=2000, help="optimiser steps")
    p.add_argument("--reps", type=int, default=4, help="trials per tempo in a batch")
    p.add_argument("--lr", type=float, default=3e-3)
    p.add_argument("--clip", type=float, default=1.0, help="gradient norm limit of each member")
    p.add_argument("--eval-every", type=int, default=50, help="steps between validation checks")
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--out", help="output folder (default: results/beat/<run name>)")
    return p.parse_args(argv)


def member_mse(out, target, start=0):
    """Mean squared error of each member from step `start` on: [K, T, B, 1], [T, B, 1] -> [K]."""
    return ((out[:, start:] - target[start:]) ** 2).mean(dim=(1, 2, 3))


@torch.no_grad()
def test_tempos(model, cfg):
    """Noise-free trials at every tempo. Returns one list of rows per member."""
    rows = [[] for _ in range(model.ensemble)]
    for set_name, tempos in TEMPO_SETS.items():
        u, target, _ = beat_batch(tempos, 1, cfg, noise=0.0)
        out = model(u)
        for m in range(model.ensemble):
            produced = produced_tempo(out[m, ..., 0], cfg)
            error = ((out[m] - target)[cfg.sync_steps:] ** 2).mean(dim=(0, 2))
            for b, tempo in enumerate(tempos):
                peaks = beat_peaks(out[m, :, b, 0], cfg)
                hz = produced[b].item()
                rows[m].append({
                    "set": set_name, "target_hz": tempo,
                    "produced_hz": None if math.isnan(hz) else round(hz, 4),
                    "beats": len(peaks),
                    "last_beat_ms": (peaks[-1] - cfg.sync_steps) * cfg.dt_ms if peaks else None,
                    "continuation_mse": round(error[b].item(), 6),
                })
    return rows


def print_tempos(title, rows):
    print(title)
    for set_name in TEMPO_SETS:
        cells = []
        for r in rows:
            if r["set"] == set_name:
                hz = "none" if r["produced_hz"] is None else f"{r['produced_hz']:.2f}"
                cells.append(f"{r['target_hz']:g}->{hz}")
        print(f"  {set_name:13s} " + "  ".join(cells))


def main(argv=None):
    args = parse_args(argv)
    k = args.ensemble
    cfg = BeatConfig(dt_ms=args.dt_ms, trial_ms=args.sync_ms + args.continuation_ms,
                     sync_ms=args.sync_ms, noise=args.noise)
    long_cfg = replace(cfg, trial_ms=args.sync_ms + args.test_continuation_ms)
    name = f"horn{args.nodes}_k{k}_seed{args.seed}_cont{args.continuation_ms:g}"
    out_dir = Path(args.out) if args.out else REPO / "results" / "beat" / name
    out_dir.mkdir(parents=True, exist_ok=True)

    omega = log_uniform_omega(k, args.nodes, args.period_min, args.period_max,
                              torch.Generator().manual_seed(args.seed))
    model = HORN(2, args.nodes, 1, ensemble=k, alpha=args.alpha, omega=omega, gamma=args.gamma,
                 readout="all", seed=args.seed)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    train_gen = torch.Generator().manual_seed(args.seed + 1000)
    # One fixed noisy batch decides which step to keep. It is never trained on.
    val_u, val_target, _ = beat_batch(TRAIN_TEMPOS_HZ, 4, cfg, torch.Generator().manual_seed(999))

    (out_dir / "config.json").write_text(json.dumps({
        "args": vars(args), "git_commit": git_commit(), "torch": torch.__version__,
        "params_per_model": count_params(model), "beat_config": asdict(cfg)}, indent=2))
    print(f"{name}: {k} HORN(s) with {args.nodes} nodes, {count_params(model)} parameters each, "
          f"{cfg.steps} time steps per trial, {args.steps} training steps", flush=True)

    best = [math.inf] * k
    best_step = [0] * k
    best_state = {key: t.detach().clone() for key, t in model.state_dict().items()}
    start = time.time()
    with open(out_dir / "log.jsonl", "w") as log:
        for step in range(1, args.steps + 1):
            u, target, _ = beat_batch(TRAIN_TEMPOS_HZ, args.reps, cfg, train_gen)
            loss = member_mse(model(u), target)
            opt.zero_grad(set_to_none=True)
            loss.sum().backward()
            grad_norm = clip_by_member(model, args.clip)
            opt.step()

            if step % args.eval_every == 0 or step == args.steps:
                with torch.no_grad():
                    val = member_mse(model(val_u), val_target, cfg.sync_steps).tolist()
                for m in range(k):
                    if val[m] < best[m]:
                        best[m], best_step[m] = val[m], step
                        keep_member(best_state, model, m, k)
                log.write(json.dumps({"step": step, "train_mse": loss.tolist(), "val_continuation_mse": val,
                                      "grad_norm": grad_norm.tolist()}) + "\n")
                log.flush()
                elapsed = time.time() - start
                members = " ".join(f"{v:.4f}" for v in val)
                print(f"step {step}/{args.steps} {100 * step / args.steps:3.0f}%  continuation error {members}  "
                      f"eta {fmt_time(elapsed / step * (args.steps - step))}", flush=True)

    model.load_state_dict(best_state)
    save_horn(out_dir / "model.pt", model, best_state, beat_config=asdict(cfg))

    trained_rows, long_rows = test_tempos(model, cfg), test_tempos(model, long_cfg)
    members = []
    for m in range(k):
        members.append({"member": m, "best_step": best_step[m], "val_continuation_mse": best[m],
                        "trained_window": trained_rows[m], "long_window": long_rows[m]})
        print_tempos(f"member {m} (best step {best_step[m]}), {args.continuation_ms:g} ms after the pulses:",
                     trained_rows[m])
    (out_dir / "tempos.json").write_text(json.dumps({
        "trained_window_ms": args.continuation_ms, "long_window_ms": args.test_continuation_ms,
        "train_time_s": round(time.time() - start, 1), "members": members}, indent=2))
    print(f"mean best continuation error {statistics.mean(best):.4f}, wrote {out_dir}", flush=True)


if __name__ == "__main__":
    main()
