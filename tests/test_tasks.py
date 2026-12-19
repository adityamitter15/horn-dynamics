"""Tests for the task code: the beat-keeping batches, tempo measurement and sMNIST helpers."""

import math

import pytest
import torch

from horndyn.tasks import (EXTRAP_TEMPOS_HZ, INTERP_TEMPOS_HZ, TRAIN_TEMPOS_HZ, BeatConfig,
                           beat_batch, beat_peaks, pixel_permutation, produced_tempo, synthetic_smnist,
                           synthetic_splits, to_sequence)

CFG = BeatConfig()
ALL_TEMPOS = TRAIN_TEMPOS_HZ + INTERP_TEMPOS_HZ + EXTRAP_TEMPOS_HZ


def onsets(pulse):
    """Steps where a pulse switches on."""
    on = (pulse > 0.5).int()
    starts = (on[1:] - on[:-1]) == 1
    first = [0] if on[0] == 1 else []
    return first + (torch.nonzero(starts).flatten() + 1).tolist()


def local_maxima(signal):
    return [t for t in range(1, len(signal) - 1)
            if signal[t] > signal[t - 1] and signal[t] >= signal[t + 1]]


# ---------------------------------------------------------------- beat batches


def test_beat_batch_shapes_and_trial_order():
    u, target, tempos = beat_batch([2.0, 5.0], reps=3, cfg=CFG, noise=0.0)
    assert CFG.steps == 400 and CFG.sync_steps == 200
    assert u.shape == (400, 6, 2)
    assert target.shape == (400, 6, 1)
    assert tempos.tolist() == [2.0, 2.0, 2.0, 5.0, 5.0, 5.0]


@pytest.mark.parametrize("tempo", ALL_TEMPOS)
def test_pulses_start_on_every_beat_of_the_sync_phase_only(tempo):
    u, _, _ = beat_batch([tempo], reps=1, cfg=CFG, noise=0.0)
    pulse = u[:, 0, 0]
    period_ms = 1000.0 / tempo

    beats_ms = [k * period_ms for k in range(int(CFG.sync_ms / period_ms) + 1) if k * period_ms < CFG.sync_ms]
    expected = [math.ceil(b / CFG.dt_ms - 1e-9) for b in beats_ms]  # first step at or after each beat
    assert onsets(pulse) == expected

    steps_per_pulse = int(CFG.pulse_ms / CFG.dt_ms)
    assert pulse.sum().item() == steps_per_pulse * len(expected)
    assert pulse[CFG.sync_steps:].sum().item() == 0


@pytest.mark.parametrize("tempo", TRAIN_TEMPOS_HZ)
def test_cue_is_constant_and_scales_with_tempo(tempo):
    u, _, _ = beat_batch([tempo], reps=2, cfg=CFG, noise=0.0)
    expected = CFG.cue_scale / (1000.0 / tempo)  # 100 / period_ms
    assert CFG.cue(tempo) == pytest.approx(expected)
    assert torch.allclose(u[:, :, 1], torch.full((CFG.steps, 2), expected), rtol=0, atol=1e-6)


@pytest.mark.parametrize("tempo", ALL_TEMPOS)
def test_target_peaks_on_the_beats(tempo):
    _, target, _ = beat_batch([tempo], reps=1, cfg=CFG, noise=0.0)
    signal = target[:, 0, 0]
    period_steps = 1000.0 / tempo / CFG.dt_ms

    assert signal[0] == pytest.approx(1.0)
    assert signal.min() >= 0 and signal.max() <= 1
    beats = [round(k * period_steps) for k in range(1, int(CFG.steps / period_steps) + 1)]
    assert local_maxima(signal) == [b for b in beats if b < CFG.steps - 1]


def test_noise_is_reproducible_and_about_the_right_size():
    a, _, _ = beat_batch(TRAIN_TEMPOS_HZ, 4, CFG, torch.Generator().manual_seed(0))
    b, _, _ = beat_batch(TRAIN_TEMPOS_HZ, 4, CFG, torch.Generator().manual_seed(0))
    clean, _, _ = beat_batch(TRAIN_TEMPOS_HZ, 4, CFG, noise=0.0)
    assert torch.equal(a, b)
    assert (a - clean).std().item() == pytest.approx(CFG.noise, rel=0.05)


# ---------------------------------------------------------------- tempo measurement


@pytest.mark.parametrize("tempo", [3.0, 3.5, 4.0, 5.0, 6.0, 6.5, 7.0, 8.0])
def test_produced_tempo_of_a_clean_sinusoid(tempo):
    _, target, _ = beat_batch([tempo], reps=1, cfg=CFG, noise=0.0)
    measured = produced_tempo(target[..., 0], CFG)
    # one second of continuation and whole-step peak times: within about 1 step per interval
    assert measured.item() == pytest.approx(tempo, rel=0.03)


def test_produced_tempo_counts_a_beat_on_the_first_continuation_step():
    _, target, _ = beat_batch([2.0], reps=1, cfg=CFG, noise=0.0)
    assert beat_peaks(target[:, 0, 0], CFG) == [200, 300]  # 1.0 s and 1.5 s
    assert produced_tempo(target[..., 0], CFG).item() == pytest.approx(2.0)


def test_produced_tempo_needs_two_beats():
    _, target, _ = beat_batch([1.5], reps=1, cfg=CFG, noise=0.0)
    assert math.isnan(produced_tempo(target[..., 0], CFG).item())  # only the beat at 1.33 s

    long_cfg = BeatConfig(trial_ms=5000.0)
    _, target, _ = beat_batch([1.5], reps=1, cfg=long_cfg, noise=0.0)
    assert produced_tempo(target[..., 0], long_cfg).item() == pytest.approx(1.5, rel=0.01)


def test_produced_tempo_is_nan_without_beats():
    flat = torch.full((CFG.steps, 1), 0.7)
    t = torch.arange(CFG.steps, dtype=torch.float32)[:, None] * CFG.dt_ms / 1000
    weak = 0.2 + 0.1 * torch.cos(2 * math.pi * 4.0 * t)  # oscillates, but never above 0.5
    assert torch.isnan(produced_tempo(flat, CFG)).all()
    assert torch.isnan(produced_tempo(weak, CFG)).all()


# ---------------------------------------------------------------- sequential MNIST helpers


def test_to_sequence_reads_pixels_in_row_order():
    images = torch.arange(2 * 784, dtype=torch.float32).view(2, 1, 28, 28)
    seq = to_sequence(images)
    assert seq.shape == (784, 2, 1)
    assert torch.equal(seq[:, 1, 0], images[1].flatten())


def test_to_sequence_applies_the_permutation():
    images = torch.rand(3, 1, 28, 28)
    perm = torch.randperm(784, generator=torch.Generator().manual_seed(0))
    seq = to_sequence(images, perm)
    assert torch.equal(seq[:, 2, 0], images[2].flatten()[perm])


def test_synthetic_smnist_has_one_bright_pixel_coding_the_class():
    images, labels = synthetic_smnist(50, seed=0)
    assert images.shape == (50, 1, 28, 28)
    assert labels.min() >= 0 and labels.max() <= 9
    flat = images.flatten(1)
    assert torch.equal(flat.argmax(dim=1), labels * 78)
    assert torch.equal(synthetic_smnist(50, seed=0)[0], images)


def test_synthetic_splits_are_disjoint_slices_of_one_draw():
    train, val, test = synthetic_splits(40, 10, 5, seed=3)
    assert (len(train), len(val), len(test)) == (40, 10, 5)
    images, labels = synthetic_smnist(55, seed=3)
    assert torch.equal(val.tensors[0], images[40:50])
    assert torch.equal(test.tensors[1], labels[50:])


def test_pixel_permutation_is_fixed_by_its_seed():
    perm = pixel_permutation(0)
    assert torch.equal(perm.sort().values, torch.arange(784))
    assert torch.equal(pixel_permutation(0), perm)
    assert not torch.equal(pixel_permutation(1), perm)
