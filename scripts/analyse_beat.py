"""Ask how a trained beat-keeping HORN keeps its beat.

    python scripts/analyse_beat.py results/beat/horn64_k3_seed1_cont1000

Two explanations are possible once the pulses stop:

    ringing       the pulses set the oscillators going and the beat dies away
    limit cycle   the network goes on oscillating by itself at that cue

A stable fixed point alone does not settle it, because a limit cycle can exist next to
a stable fixed point. So for every cue the network is run for a long time from two
starting points: next to its fixed point, and from the state the pulses leave it in.

An oscillation that lasts is not yet a beat that is kept: it can drift to another tempo.
So the strongest frequency is tracked as well, and a beat counts as kept only while that
frequency is the tempo asked for.

Reads model.pt and writes analysis.json to the same folder, for every member:

    sweep         per cue: spectral radius, linear frequency and decay time at the fixed
                  point, and size and frequency of the late oscillation from both starts
    crossings     cues from 0 to --crossing-max where the spectral radius passes through 1
    beats         per tempo: size and frequency over time, how long the tempo is kept, the
                  fitted decay time, and the least damped mode within 0.25 Hz of the tempo
    conflict      pulses at one training tempo with the cue for another: which one is followed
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
from horndyn.tasks import (EXTRAP_TEMPOS_HZ, INTERP_TEMPOS_HZ, TRAIN_TEMPOS_HZ, BeatConfig,  # noqa: E402
                           beat_batch)
from horndyn.training import git_commit, load_horn  # noqa: E402

WINDOW_S = 0.5           # the size of the beat is measured in half-second windows
PERSISTS_ABOVE = 0.1     # peak-to-peak size that counts as an oscillation (the target swings by 1)
TEMPO_WINDOW_S = 2.0     # the tempo is measured in 2 s windows, every half second
TEMPO_TOLERANCE_HZ = 0.25
TEMPO_SETS = {"train": TRAIN_TEMPOS_HZ, "interpolation": INTERP_TEMPOS_HZ, "extrapolation": EXTRAP_TEMPOS_HZ}
EIGENVALUE_CUES = (0.2, 0.5, 0.8)
TRACE_TEMPOS = (3.0, 5.0, 7.0)


def finite(value, digits=5):
    """Rounded number, or None for NaN and infinity (JSON has neither)."""
    return round(float(value), digits) if math.isfinite(value) else None


def run_trial(net, cfg, tempos, continuation_s, keep_x=False):
    """Noise-free trials from rest: pulses for the sync phase, then only the cue.

    Returns readout [T, B] and, with keep_x, positions [T, B, n] for the whole trial.
    """
    long_cfg = replace(cfg, trial_ms=cfg.sync_ms + 1000 * continuation_s)
    u, _, _ = beat_batch(tempos, 1, long_cfg, noise=0.0)
    out, xs = D.simulate(net, u[-1], len(u), x0_scale=0.0, u_seq=u, keep_x=keep_x)
    return out[..., 0], xs


def conflict_inputs(cfg, pairs):
    """Noise-free inputs [T, B, 2]: pulses at the first tempo of each pair, the cue for the second."""
    long_cfg = replace(cfg, trial_ms=cfg.sync_ms + 1000 * TEMPO_WINDOW_S)
    u, _, _ = beat_batch([pulses for pulses, _ in pairs], 1, long_cfg, noise=0.0)
    u[..., 1] = torch.tensor([cfg.cue(cue) for _, cue in pairs])
    return u


def late_oscillation(signal, dt_s, seconds=5.0):
    """Peak-to-peak size and frequency over the last few seconds of a signal [T]."""
    tail = signal[-int(seconds / dt_s):]
    size = float(tail.max() - tail.min())
    return size, D.dominant_frequency(tail, dt_s) if size > 1e-6 else 0.0


def kept_for(times, hz, sizes, tempo):
    """Seconds until the tempo is lost: the centre of the first window that is too quiet or off tempo."""
    lost = np.nonzero((sizes < PERSISTS_ABOVE) | (np.abs(hz - tempo) > TEMPO_TOLERANCE_HZ))[0]
    return float(times[lost[0]]) if len(lost) else None


def mode_at(eigenvalues, tempo, dt):
    """Frequency and radius of the least damped mode within the tolerance of a tempo, or None."""
    hz = np.abs(np.angle(eigenvalues)) / (2 * math.pi * dt)
    near = np.nonzero(np.abs(hz - tempo) <= TEMPO_TOLERANCE_HZ)[0]
    if not len(near):
        return None
    best = near[np.argmax(np.abs(eigenvalues[near]))]
    return [finite(hz[best]), finite(abs(eigenvalues[best]), 7)]


def analyse_member(net, cfg, cues, seconds, crossing_max=3.0):
    dt = cfg.dt_ms / 1000
    start = cfg.sync_steps  # first step after the pulses

    def drive(cue):
        return D.input_drive(net, torch.tensor([0.0, cue]))

    # ---- cue sweep, from next to the fixed point and from the state after the pulses
    constant = torch.tensor([[0.0, c] for c in cues])
    near, _ = D.simulate(net, constant, int(seconds / dt), from_fixed_point=True, keep_x=False)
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

    # ---- what becomes of the beat at each tempo
    tempos = [(name, tempo) for name, group in TEMPO_SETS.items() for tempo in group]
    out, _ = run_trial(net, cfg, [tempo for _, tempo in tempos], seconds)
    sizes = D.envelope(out[start:], int(WINDOW_S / dt))
    times = (np.arange(len(sizes)) + 0.5) * WINDOW_S
    beats = []
    for i, (name, tempo) in enumerate(tempos):
        spec = D.spectrum_at_fixed_point(net, drive(cfg.cue(tempo)), dt)
        tau, r2 = D.fit_decay(times, sizes[:, i])
        late_size, late_hz = late_oscillation(out[:, i], dt)
        centres, hz, window_sizes = D.track_frequency(out[start:, i], dt, TEMPO_WINDOW_S, WINDOW_S)
        fades = late_size <= PERSISTS_ABOVE
        beats.append({
            "tempo_hz": tempo, "set": name, "oscillates_at_end": not fades,
            "late_size": finite(late_size), "late_hz": None if fades else finite(late_hz, 3),
            "kept_s": kept_for(centres, hz, window_sizes, tempo),
            "fitted_decay_s": finite(tau) if fades else None, "fit_r2": finite(r2) if fades else None,
            "linear_decay_s": finite(D.decay_time(spec.radius, dt)),
            "mode_at_tempo": mode_at(spec.eigenvalues, tempo, dt),
            "sizes": [finite(v, 4) for v in sizes[:, i]],
            "hz": [None if size < PERSISTS_ABOVE else finite(f, 2) for f, size in zip(hz, window_sizes)]})

    # ---- pulses and cue that disagree: the rhythm in the first window after the pulses
    pairs = [(pulses, cue) for pulses in TRAIN_TEMPOS_HZ for cue in TRAIN_TEMPOS_HZ if pulses != cue]
    u = conflict_inputs(cfg, pairs)
    mixed, _ = D.simulate(net, u[-1], len(u), x0_scale=0.0, u_seq=u, keep_x=False)
    conflict = [{"pulses_hz": pulses, "cue_hz": cue, "hz": finite(D.dominant_frequency(mixed[start:, i, 0], dt), 3)}
                for i, (pulses, cue) in enumerate(pairs)]

    # ---- which nodes carry the beat in the first second after the pulses
    short, xs = run_trial(net, cfg, TRAIN_TEMPOS_HZ, 6, keep_x=True)
    one_second = xs[start:start + int(1 / dt)]
    swing = one_second.max(axis=0) - one_second.min(axis=0)  # [B, n]
    weight = np.abs(net.w_ho[0].numpy())
    share = swing * weight / (swing * weight).sum(axis=1, keepdims=True)

    traces = {}
    for tempo in TRACE_TEMPOS:
        i = TRAIN_TEMPOS_HZ.index(tempo)
        traces[f"{tempo:g}"] = [round(float(v), 4) for v in short[:, i]]
    eigenvalues = {}
    for cue in EIGENVALUE_CUES:
        lam = D.spectrum_at_fixed_point(net, drive(cue), dt).eigenvalues
        eigenvalues[f"{cue:g}"] = [[round(z.real, 6), round(z.imag, 6)] for z in lam]

    return {
        "max_radius_in_training_range": max(r["radius"] for r in sweep
                                            if cfg.cue(min(TRAIN_TEMPOS_HZ)) - 1e-9 <= r["cue"]
                                            <= cfg.cue(max(TRAIN_TEMPOS_HZ)) + 1e-9),
        "crossings": D.radius_crossings(net, drive, [0.05 * i for i in range(int(round(crossing_max / 0.05)) + 1)], dt),
        "sweep": sweep, "beats": beats, "conflict": conflict,
        "nodes": {"natural_hz": [finite(w / (2 * math.pi * dt)) for w in net.omega.tolist()],
                  "share": {f"{t:g}": [finite(v) for v in share[i]] for i, t in enumerate(TRAIN_TEMPOS_HZ)}},
        "eigenvalues": eigenvalues, "traces": traces}


def main(argv=None):
    p = argparse.ArgumentParser(description="Analyse a trained beat-keeping HORN.")
    p.add_argument("run", help="folder written by scripts/train_beat.py")
    p.add_argument("--seconds", type=float, default=300.0, help="how long to follow the beat after the pulses")
    p.add_argument("--cue-min", type=float, default=0.1)
    p.add_argument("--cue-max", type=float, default=1.2)
    p.add_argument("--cue-step", type=float, default=0.05)
    p.add_argument("--crossing-max", type=float, default=3.0, help="look for bifurcations from cue 0 up to this cue")
    args = p.parse_args(argv)

    run = Path(args.run)
    model, extra = load_horn(run / "model.pt")
    cfg = BeatConfig(**extra["beat_config"])
    n_cues = int(round((args.cue_max - args.cue_min) / args.cue_step)) + 1
    cues = [args.cue_min + i * args.cue_step for i in range(n_cues)]

    members = []
    for k in range(model.ensemble):
        result = analyse_member(D.extract(model, k), cfg, cues, args.seconds, args.crossing_max)
        members.append({"member": k, **result})
        print(f"member {k}: largest spectral radius for training cues "
              f"{result['max_radius_in_training_range']:.5f}, radius passes 1 at "
              + (", ".join(f"cue {c['cue']:.3f} ({c['becomes']}, {c['freq_hz']:.2f} Hz)"
                           for c in result["crossings"]) or "no cue"))
        for d in result["beats"]:
            kept = "to the end" if d["kept_s"] is None else f"for {d['kept_s']:g} s"
            end = (f"ends at {d['late_hz']:.2f} Hz, size {d['late_size']:.2f}" if d["oscillates_at_end"]
                   else f"fades, decay time {d['fitted_decay_s']:.2f} s")
            mode = "none" if d["mode_at_tempo"] is None else "{:.2f} Hz, radius {:.5f}".format(*d["mode_at_tempo"])
            print(f"  {d['tempo_hz']:g} Hz ({d['set']}): tempo kept {kept}, {end}, mode {mode}", flush=True)
        for name in ("pulses_hz", "cue_hz"):
            follows = sum(abs(c["hz"] - c[name]) <= TEMPO_TOLERANCE_HZ for c in result["conflict"])
            print(f"  conflict: follows {name[:-3]} in {follows} of {len(result['conflict'])} trials")
    (run / "analysis.json").write_text(json.dumps({
        "git_commit": git_commit(), "dt_ms": cfg.dt_ms, "sync_ms": cfg.sync_ms,
        "seconds_followed": args.seconds, "window_s": WINDOW_S, "persists_above": PERSISTS_ABOVE,
        "tempo_window_s": TEMPO_WINDOW_S, "tempo_tolerance_hz": TEMPO_TOLERANCE_HZ,
        "members": members}) + "\n")
    print(f"wrote {run / 'analysis.json'}")


if __name__ == "__main__":
    main()
