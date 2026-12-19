"""Ask how a trained beat-keeping HORN keeps its beat.

    python scripts/analyse_beat.py results/beat/horn64_k3_seed1_cont1000

Two explanations are possible once the pulses stop:

    ringing       the pulses set the oscillators going and the beat dies away
    limit cycle   the network goes on oscillating by itself at that cue

A stable fixed point alone does not settle it, because a limit cycle can exist next to
a stable fixed point. So for every cue the network is run for a long time from two
starting points: next to its fixed point, and from the state the pulses leave it in.

Reads model.pt and writes analysis.json to the same folder, for every member:

    sweep         per cue: spectral radius, linear frequency and decay time at the fixed
                  point, and size and frequency of the late oscillation from both starts
    crossings     cues where the spectral radius passes through 1
    decay         per training tempo: size of the beat over time and its fitted decay time
    nodes         per training tempo: how much each node contributes to the beat
    eigenvalues   at a few cues, for plotting
    traces        readout at a few tempos, for plotting
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))  # so the script runs from a fresh clone without installing

from horndyn import dynamics as D  # noqa: E402
from horndyn.tasks import TRAIN_TEMPOS_HZ, BeatConfig, beat_batch  # noqa: E402
from horndyn.training import git_commit, load_horn  # noqa: E402

WINDOW_S = 0.5           # the size of the beat is measured in half-second windows
PERSISTS_ABOVE = 0.1     # late peak-to-peak size that counts as a beat (the target swings by 1)
EIGENVALUE_CUES = (0.2, 0.5, 0.8)
TRACE_TEMPOS = (3.0, 5.0, 7.0)


def finite(value, digits=5):
    """Rounded number, or None for NaN and infinity (JSON has neither)."""
    return round(float(value), digits) if math.isfinite(value) else None


def run_trial(net, cfg, tempos, continuation_s):
    """Noise-free trials from rest: pulses for the sync phase, then only the cue.

    Returns readout [T, B] and positions [T, B, n] for the whole trial.
    """
    long_cfg = replace(cfg, trial_ms=cfg.sync_ms + 1000 * continuation_s)
    u, _, _ = beat_batch(tempos, 1, long_cfg, noise=0.0)
    out, xs = D.simulate(net, u[-1], len(u), x0_scale=0.0, u_seq=u)
    return out[..., 0], xs


def late_oscillation(signal, dt_s, seconds=5.0):
    """Peak-to-peak size and frequency over the last few seconds of a signal [T]."""
    tail = signal[-int(seconds / dt_s):]
    size = float(tail.max() - tail.min())
    return size, D.dominant_frequency(tail, dt_s) if size > 1e-6 else 0.0


def analyse_member(net, cfg, cues, seconds):
    dt = cfg.dt_ms / 1000
    start = cfg.sync_steps  # first step after the pulses

    def drive(cue):
        return D.input_drive(net, torch.tensor([0.0, cue]))

    # ---- cue sweep, from next to the fixed point and from the state after the pulses
    constant = torch.tensor([[0.0, c] for c in cues])
    near, _ = D.simulate(net, constant, int(2 * seconds / dt), from_fixed_point=True)
    beat, _ = run_trial(net, cfg, [1000 * c / cfg.cue_scale for c in cues], seconds)
    sweep = []
    for i, cue in enumerate(cues):
        spec = D.spectrum_at_fixed_point(net, drive(cue), dt)
        near_size, near_hz = late_oscillation(near[:, i, 0], dt)
        beat_size, beat_hz = late_oscillation(beat[:, i], dt)
        sweep.append({
            "cue": round(cue, 4), "tempo_hz": finite(1000 * cue / cfg.cue_scale),
            "radius": finite(spec.radius, 7), "linear_hz": finite(spec.freq_hz),
            "linear_decay_s": finite(D.decay_time(spec.radius, dt)),
            "late_size_from_fixed_point": finite(near_size), "late_hz_from_fixed_point": finite(near_hz),
            "late_size_after_beat": finite(beat_size), "late_hz_after_beat": finite(beat_hz)})

    # ---- how the beat fades at each training tempo
    out, xs = run_trial(net, cfg, TRAIN_TEMPOS_HZ, seconds)
    sizes = D.envelope(out[start:], int(WINDOW_S / dt))
    times = (np.arange(len(sizes)) + 0.5) * WINDOW_S
    decay = []
    for i, tempo in enumerate(TRAIN_TEMPOS_HZ):
        radius = D.spectrum_at_fixed_point(net, drive(cfg.cue(tempo)), dt).radius
        tau, r2 = D.fit_decay(times, sizes[:, i])
        late = float(sizes[-int(5 / WINDOW_S):, i].max())
        below_half = np.nonzero(sizes[:, i] < sizes[0, i] / 2)[0]
        decay.append({
            "tempo_hz": tempo, "persists": late > PERSISTS_ABOVE, "late_size": finite(late),
            "half_size_after_s": finite(times[below_half[0]]) if len(below_half) else None,
            "fitted_decay_s": finite(tau), "fit_r2": finite(r2),
            "linear_decay_s": finite(D.decay_time(radius, dt)),
            "sizes": [finite(v) for v in sizes[:, i]]})

    # ---- which nodes carry the beat in the first second after the pulses
    one_second = xs[start:start + int(1 / dt)]
    swing = one_second.max(axis=0) - one_second.min(axis=0)  # [B, n]
    weight = np.abs(net.w_ho[0].numpy())
    share = swing * weight / (swing * weight).sum(axis=1, keepdims=True)

    traces = {}
    for tempo in TRACE_TEMPOS:
        i = TRAIN_TEMPOS_HZ.index(tempo)
        traces[f"{tempo:g}"] = [round(float(v), 4) for v in out[:start + int(6 / dt), i]]
    eigenvalues = {}
    for cue in EIGENVALUE_CUES:
        lam = D.spectrum_at_fixed_point(net, drive(cue), dt).eigenvalues
        eigenvalues[f"{cue:g}"] = [[round(z.real, 6), round(z.imag, 6)] for z in lam]

    return {
        "max_radius_in_training_range": max(r["radius"] for r in sweep
                                            if cfg.cue(min(TRAIN_TEMPOS_HZ)) - 1e-9 <= r["cue"]
                                            <= cfg.cue(max(TRAIN_TEMPOS_HZ)) + 1e-9),
        "crossings": D.radius_crossings(net, drive, cues, dt),
        "sweep": sweep, "decay": decay,
        "nodes": {"natural_hz": [finite(w / (2 * math.pi * dt)) for w in net.omega.tolist()],
                  "share": {f"{t:g}": [finite(v) for v in share[i]] for i, t in enumerate(TRAIN_TEMPOS_HZ)}},
        "eigenvalues": eigenvalues, "traces": traces}


def main(argv=None):
    p = argparse.ArgumentParser(description="Analyse a trained beat-keeping HORN.")
    p.add_argument("run", help="folder written by scripts/train_beat.py")
    p.add_argument("--seconds", type=float, default=30.0, help="how long to follow the beat after the pulses")
    p.add_argument("--cue-min", type=float, default=0.1)
    p.add_argument("--cue-max", type=float, default=1.2)
    p.add_argument("--cue-step", type=float, default=0.05)
    args = p.parse_args(argv)

    run = Path(args.run)
    model, extra = load_horn(run / "model.pt")
    cfg = BeatConfig(**extra["beat_config"])
    n_cues = int(round((args.cue_max - args.cue_min) / args.cue_step)) + 1
    cues = [args.cue_min + i * args.cue_step for i in range(n_cues)]

    members = []
    for k in range(model.ensemble):
        result = analyse_member(D.extract(model, k), cfg, cues, args.seconds)
        members.append({"member": k, **result})
        print(f"member {k}: largest spectral radius for training cues "
              f"{result['max_radius_in_training_range']:.5f}, radius passes 1 at "
              + (", ".join(f"cue {c['cue']:.3f} ({c['becomes']}, {c['freq_hz']:.2f} Hz)"
                           for c in result["crossings"]) or "no cue"))
        for d in result["decay"]:
            fit = "does not shrink" if d["fitted_decay_s"] is None else f"decay time {d['fitted_decay_s']:.2f} s"
            print(f"  {d['tempo_hz']:g} Hz: {'persists' if d['persists'] else 'fades':8s} late size "
                  f"{d['late_size']:.3f}, {fit}", flush=True)
    (run / "analysis.json").write_text(json.dumps({
        "git_commit": git_commit(), "dt_ms": cfg.dt_ms, "sync_ms": cfg.sync_ms,
        "seconds_followed": args.seconds, "window_s": WINDOW_S, "persists_above": PERSISTS_ABOVE,
        "members": members}) + "\n")
    print(f"wrote {run / 'analysis.json'}")


if __name__ == "__main__":
    main()
