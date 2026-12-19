"""Tests for the shared training helpers and scripts/train_beat.py."""

import importlib.util
import json
import math
from pathlib import Path

import pytest
import torch

from horndyn.model import HORN
from horndyn.tasks import BeatConfig, beat_batch
from horndyn.training import clip_by_member, load_horn, save_horn

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "train_beat.py"
spec = importlib.util.spec_from_file_location("train_beat", SCRIPT)
train_beat = importlib.util.module_from_spec(spec)
spec.loader.exec_module(train_beat)


def horn_with_gradients(scales):
    """An ensemble whose member m has random gradients of size scales[m]."""
    model = HORN(2, 6, 1, ensemble=len(scales), seed=0)
    gen = torch.Generator().manual_seed(0)
    for p in model.parameters():
        p.grad = torch.randn(p.shape, generator=gen) * torch.tensor(scales).view(-1, *[1] * (p.dim() - 1))
    return model


def member_norm(model, m):
    return math.sqrt(sum(p.grad[m].pow(2).sum().item() for p in model.parameters()))


def test_clipping_one_member_leaves_the_others_alone():
    model = horn_with_gradients([1e-3, 10.0])
    small, large = member_norm(model, 0), member_norm(model, 1)
    before = [p.grad[0].clone() for p in model.parameters()]

    norms = clip_by_member(model, max_norm=1.0)
    assert norms.tolist() == pytest.approx([small, large], rel=1e-5)
    assert member_norm(model, 1) == pytest.approx(1.0, rel=1e-5)
    for p, old in zip(model.parameters(), before):
        assert torch.equal(p.grad[0], old)


def test_clipping_matches_torch_for_a_single_model():
    ours, theirs = horn_with_gradients([5.0]), horn_with_gradients([5.0])
    clip_by_member(ours, 1.0)
    torch.nn.utils.clip_grad_norm_(theirs.parameters(), 1.0)
    for a, b in zip(ours.parameters(), theirs.parameters()):
        assert torch.allclose(a.grad, b.grad, rtol=1e-5)


def test_a_member_with_a_broken_gradient_is_skipped():
    model = horn_with_gradients([0.01, 0.01])
    model.w_hh.grad[1, 0, 0] = float("nan")
    before = model.w_hh.grad[0].clone()
    clip_by_member(model, 1.0)
    assert torch.equal(model.w_hh.grad[0], before)
    assert all(p.grad[1].abs().sum() == 0 for p in model.parameters())


def test_saved_horn_loads_back_with_the_same_output(tmp_path):
    model = HORN(2, 8, 1, ensemble=2, omega=[0.1, 0.3], readout="all", seed=4)
    save_horn(tmp_path / "model.pt", model, model.state_dict(), note="x")
    loaded, extra = load_horn(tmp_path / "model.pt")
    u = torch.randn(30, 3, 2)
    assert torch.equal(loaded(u), model(u))
    assert extra == {"note": "x"}


def test_member_mse_scores_only_the_continuation_phase():
    cfg = BeatConfig()
    _, target, _ = beat_batch([4.0], 2, cfg, noise=0.0)
    out = target[None].repeat(2, 1, 1, 1)
    out[0, :cfg.sync_steps] += 1.0  # member 0 is wrong only while the pulses play
    out[1, cfg.sync_steps:] += 0.5  # member 1 is wrong only afterwards
    assert train_beat.member_mse(out, target, cfg.sync_steps).tolist() == pytest.approx([0.0, 0.25])


def test_short_run_writes_its_files_and_reduces_the_error(tmp_path):
    train_beat.main(["--nodes", "16", "--ensemble", "2", "--steps", "20", "--eval-every", "5", "--reps", "1",
                     "--continuation-ms", "500", "--test-continuation-ms", "1500", "--out", str(tmp_path)])
    log = [json.loads(line) for line in (tmp_path / "log.jsonl").read_text().splitlines()]
    result = json.loads((tmp_path / "tempos.json").read_text())
    model, extra = load_horn(tmp_path / "model.pt")

    assert [r["step"] for r in log] == [5, 10, 15, 20]
    for m, member in enumerate(result["members"]):
        history = [r["val_continuation_mse"][m] for r in log]
        assert member["val_continuation_mse"] == min(history) < history[0]
        assert len(member["trained_window"]) == len(member["long_window"]) == 15
    assert model.ensemble == 2 and extra["beat_config"]["trial_ms"] == 1500.0
