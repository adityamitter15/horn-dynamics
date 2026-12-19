"""Tests for the decay, bifurcation and beat analysis, on networks whose behaviour is known."""

import importlib.util
import json
import math
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pytest
import torch

from horndyn import dynamics as D
from horndyn.model import HORN
from horndyn.tasks import BeatConfig, beat_batch
from horndyn.training import save_horn

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "analyse_beat.py"
spec = importlib.util.spec_from_file_location("analyse_beat", SCRIPT)
analyse_beat = importlib.util.module_from_spec(spec)
spec.loader.exec_module(analyse_beat)

DT = 0.005
ALPHA, GAMMA = 0.04, 0.01


def one_node(self_coupling, period=40):
    """A single oscillator driven by the cue alone, with velocity feedback.

    Its 2x2 Jacobian has determinant 1 + h (alpha w sech^2(cue) - 2 gamma), which is
    |lambda|^2. With w > 2 gamma / alpha it oscillates by itself at cue 0, and a strong
    cue switches that off by flattening the tanh.
    """
    model = HORN(2, 1, 1, alpha=ALPHA, gamma=GAMMA, omega=2 * math.pi / period, readout="all", seed=0)
    with torch.no_grad():
        for p in model.parameters():
            p.zero_()
        model.w_ih[0, 0] = torch.tensor([1.0, 1.0])
        model.w_hh[0, 0, 0] = self_coupling
        model.w_ho[0, 0, 0] = 1.0
    return model


def cue_drive(net):
    return lambda cue: D.input_drive(net, torch.tensor([0.0, cue]))


def test_envelope_and_fit_recover_a_known_decay():
    t = np.arange(4000) * DT
    signal = np.exp(-t / 2.5) * np.cos(2 * math.pi * 4 * t)
    sizes = D.envelope(signal, 100)
    tau, r2 = D.fit_decay((np.arange(len(sizes)) + 0.5) * 0.5, sizes)
    assert tau == pytest.approx(2.5, rel=0.01) and r2 > 0.999
    assert D.fit_decay(np.arange(5), np.ones(5))[0] == math.inf
    assert math.isnan(D.fit_decay(np.arange(5), np.zeros(5))[0])


def test_ringing_decays_at_the_rate_the_eigenvalue_predicts():
    net = D.extract(one_node(0.0))
    radius = D.spectrum_at_fixed_point(net, cue_drive(net)(0.0), DT).radius
    out, _ = D.simulate(net, torch.zeros(2), 3000, x0_scale=0.1)
    sizes = D.envelope(out[:, 0], 100)
    tau, _ = D.fit_decay((np.arange(len(sizes)) + 0.5) * 0.5, sizes)
    assert radius == pytest.approx(math.sqrt(1 - 2 * GAMMA), abs=1e-7)
    assert tau == pytest.approx(D.decay_time(radius, DT), rel=0.01)


def test_bifurcation_is_found_at_the_cue_worked_out_by_hand():
    w = 2.0  # alpha w sech^2(cue) = 2 gamma gives sech^2(cue) = 0.25
    net = D.extract(one_node(w))
    expected = math.atanh(math.sqrt(1 - 2 * GAMMA / (ALPHA * w)))
    crossings = D.radius_crossings(net, cue_drive(net), [0.0, 0.5, 1.0, 1.5, 2.0], DT)
    assert len(crossings) == 1
    assert crossings[0]["cue"] == pytest.approx(expected, abs=1e-5)
    assert crossings[0]["becomes"] == "stable" and crossings[0]["complex_pair"]
    assert crossings[0]["freq_hz"] == pytest.approx(1 / (40 * DT), rel=0.01)


@pytest.mark.parametrize("self_coupling, persists", [(0.0, False), (4.0, True)])
def test_script_tells_ringing_from_a_limit_cycle(tmp_path, self_coupling, persists):
    model = one_node(self_coupling)
    save_horn(tmp_path / "model.pt", model, model.state_dict(), beat_config=asdict(BeatConfig()))
    analyse_beat.main([str(tmp_path), "--seconds", "15", "--cue-max", "0.8", "--cue-step", "0.1"])
    member = json.loads((tmp_path / "analysis.json").read_text())["members"][0]

    assert [b["tempo_hz"] for b in member["beats"] if b["set"] == "train"] == [2, 3, 4, 5, 6, 7, 8]
    for beat in member["beats"]:
        # the oscillator has one tempo of its own, 5 Hz, so it can only ever keep that one
        assert beat["oscillates_at_end"] == persists
        assert (beat["kept_s"] is None) == (persists and beat["tempo_hz"] == 5)
        if persists:
            assert beat["late_hz"] == pytest.approx(5, abs=0.1)
        else:  # without coupling the only mode is the 5 Hz oscillator
            assert (beat["mode_at_tempo"] is not None) == (beat["tempo_hz"] == 5)
    for row in member["sweep"]:
        assert (row["radius"] > 1) == persists
        assert (row["late_size_after_beat"] > 0.1) == persists
        # one attractor per cue: both starting points end in the same place
        assert row["late_size_from_fixed_point"] == pytest.approx(
            row["late_size_after_beat"], rel=0.01, abs=0.01)
    assert member["nodes"]["share"]["5"] == [1.0]


def test_tempo_tracking_sees_a_beat_change_tempo():
    t = np.arange(4000) * DT  # 20 s: 3 Hz for 10 s, then 7 Hz
    signal = np.where(t < 10, np.cos(2 * math.pi * 3 * t), np.cos(2 * math.pi * 7 * t))
    centres, hz, sizes = D.track_frequency(signal, DT, window_s=2.0, hop_s=0.5)
    assert centres[0] == pytest.approx(1.0) and centres[1] - centres[0] == pytest.approx(0.5)
    assert hz[0] == pytest.approx(3, abs=0.02) and hz[-1] == pytest.approx(7, abs=0.02)
    assert sizes == pytest.approx(2.0, abs=0.01)
    assert analyse_beat.kept_for(centres, hz, sizes, 3.0) == pytest.approx(10, abs=0.6)
    assert analyse_beat.kept_for(centres, hz, sizes, 7.0) == pytest.approx(1.0)
    assert analyse_beat.kept_for(centres[:10], hz[:10], sizes[:10], 3.0) is None
    assert analyse_beat.kept_for(centres, hz, sizes * 0.01, 3.0) == pytest.approx(1.0)


def test_conflict_trials_mix_the_pulses_of_one_tempo_with_the_cue_of_another():
    cfg = BeatConfig()
    u = analyse_beat.conflict_inputs(cfg, [(3.0, 7.0), (8.0, 2.0)])
    threes, _, _ = beat_batch([3.0], 1, cfg, noise=0.0)
    assert torch.equal(u[:cfg.sync_steps, 0, 0], threes[:cfg.sync_steps, 0, 0])
    assert u[:, 0, 0].sum() != u[:, 1, 0].sum()  # 3 Hz and 8 Hz pulses differ
    assert torch.allclose(u[:, 0, 1], torch.tensor(0.7)) and torch.allclose(u[:, 1, 1], torch.tensor(0.2))
