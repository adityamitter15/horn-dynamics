"""Tests for scripts/train_smnist.py: settings parsing, and that a two-process DDP
run on CPU (gloo) makes exactly the same updates as a one-process run."""

import importlib.util
import json
import math
import os
import socket
import subprocess
import sys
from pathlib import Path

import pytest
import torch
import torch.distributed as dist

REPO = Path(__file__).resolve().parents[1]
SCRIPT = REPO / "scripts" / "train_smnist.py"

spec = importlib.util.spec_from_file_location("train_smnist", SCRIPT)
train_smnist = importlib.util.module_from_spec(spec)
spec.loader.exec_module(train_smnist)

TINY_RUN = ["--synthetic", "--limit-train", "64", "--epochs", "2", "--batch-size", "32",
            "--ensemble", "2", "--workers", "0"]


def settings(*argv):
    return train_smnist.member_settings(train_smnist.parse_args(list(argv)))


def read_log(folder):
    return [json.loads(line) for line in (folder / "log.jsonl").read_text().splitlines()]


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


# ---------------------------------------------------------------- settings


def test_member_settings_broadcast_single_values():
    k, omega, gamma, alpha = settings("--ensemble", "3", "--gamma", "0.02")
    assert k == 3
    assert omega == [pytest.approx(2 * math.pi / 28)] * 3
    assert gamma == [0.02] * 3 and alpha == [0.04] * 3


def test_member_settings_take_k_from_a_list():
    k, omega, gamma, _ = settings("--omega", "0.1,0.2,0.3")
    assert k == 3 and omega == [0.1, 0.2, 0.3] and gamma == [0.01] * 3


def test_member_settings_grid_covers_every_pair():
    k, omega, gamma, _ = settings("--omega", "0.1,0.2", "--gamma", "0.01,0.02,0.03", "--grid")
    assert k == 6
    assert list(zip(omega, gamma)) == [(0.1, 0.01), (0.1, 0.02), (0.1, 0.03),
                                       (0.2, 0.01), (0.2, 0.02), (0.2, 0.03)]


def test_member_settings_reject_mismatched_lists():
    with pytest.raises(SystemExit):
        settings("--omega", "0.1,0.2", "--gamma", "0.01,0.02,0.03")


def test_omega_spread_stays_within_its_range():
    table = train_smnist.omega_table([0.2, 0.4], 50, spread=2.0, seed=0)
    assert table.shape == (2, 50)
    ratio = table / torch.tensor([[0.2], [0.4]])
    assert ratio.min() >= 0.5 and ratio.max() <= 2.0
    assert ratio.std() > 0.1
    assert torch.equal(train_smnist.omega_table([0.2, 0.4], 50, 1.0, 0), torch.tensor([[0.2] * 50, [0.4] * 50]))


# ---------------------------------------------------------------- whole runs


@pytest.fixture(scope="module")
def one_process_run(tmp_path_factory):
    out = tmp_path_factory.mktemp("one_process")
    train_smnist.main(TINY_RUN + ["--out", str(out)])
    return out


def test_one_process_run_writes_its_files(one_process_run):
    out = one_process_run
    config = json.loads((out / "config.json").read_text())
    summary = json.loads((out / "summary.json").read_text())
    rows = read_log(out)

    assert config["params_per_model"] == 2418 and config["ensemble"] == 2
    assert [r["epoch"] for r in rows] == [1, 2]
    assert all(len(r["val_acc"]) == 2 and r["seqs_per_s"] > 0 for r in rows)
    assert len(summary["members"]) == 2
    assert all(m["best_epoch"] in (1, 2) for m in summary["members"])
    assert (out / "best.pt").is_file()


@pytest.mark.skipif(not dist.is_available() or sys.platform == "win32", reason="needs torch.distributed")
def test_two_process_run_matches_one_process_run(one_process_run, tmp_path):
    one, two = one_process_run, tmp_path / "two"

    # Static rendezvous on 127.0.0.1: torchrun's --standalone can hang on macOS.
    env = {k: v for k, v in os.environ.items() if k not in ("RANK", "LOCAL_RANK", "WORLD_SIZE")}
    cmd = [sys.executable, "-m", "torch.distributed.run", "--nnodes=1", "--nproc_per_node=2",
           "--master_addr=127.0.0.1", f"--master_port={free_port()}", str(SCRIPT)] + TINY_RUN + ["--out", str(two)]
    result = subprocess.run(cmd, cwd=REPO, env=env, capture_output=True, text=True, timeout=180)
    assert result.returncode == 0, result.stdout[-2000:] + result.stderr[-2000:]

    assert json.loads((two / "config.json").read_text())["world_size"] == 2
    for a, b in zip(read_log(one), read_log(two), strict=True):
        assert a["val_acc"] == b["val_acc"]
        for key in ("train_loss", "val_loss"):
            assert a[key] == pytest.approx(b[key], abs=1e-5), key
    test_one = [m["test_acc"] for m in json.loads((one / "summary.json").read_text())["members"]]
    test_two = [m["test_acc"] for m in json.loads((two / "summary.json").read_text())["members"]]
    assert test_one == test_two


@pytest.mark.parametrize("model", ["horn", "gru"])
def test_clip_changes_training_only_when_gradients_are_larger(tmp_path, model):
    def losses(name, *extra):
        argv = ["--model", model, "--nodes", "6", "--synthetic", "--limit-train", "64", "--epochs", "2",
                "--batch-size", "32", "--workers", "0", "--out", str(tmp_path / name), *extra]
        train_smnist.main(argv)
        return [row["train_loss"] for row in read_log(tmp_path / name)]

    plain = losses("plain")
    assert losses("high", "--clip", "1e6") == plain
    # AdamW ignores the overall scale of the gradient unless it gets close to its epsilon
    assert losses("low", "--clip", "1e-8") != plain


def test_learning_rate_warms_up_and_ends_at_zero():
    factors = [train_smnist.learning_rate_factor(step, 1000) for step in range(1001)]
    assert factors[0] == pytest.approx(1 / 20) and factors[19] == factors[20] == 1
    assert factors[510] == pytest.approx(0.5) and factors[1000] == pytest.approx(0, abs=1e-12)
    assert all(a >= b for a, b in zip(factors[20:], factors[21:]))


def test_learned_oscillators_move_and_the_test_set_is_left_alone(tmp_path):
    common = ["--nodes", "6", "--synthetic", "--limit-train", "64", "--epochs", "2", "--batch-size", "32",
              "--workers", "0", "--cosine", "--clip", "1", "--omega-spread", "2", "--skip-test"]
    members = {}
    for name, learn in (("fixed", ""), ("learned", "omega,gamma,alpha")):
        train_smnist.main([*common, "--learn", learn, "--out", str(tmp_path / name)])
        summary = json.loads((tmp_path / name / "summary.json").read_text())
        assert summary["test_acc_mean"] is None and summary["best_val_acc_mean"] > 0
        members[name] = summary["members"][0]
    start = (2 * math.pi / train_smnist.omega_table([2 * math.pi / 28], 6, 2.0, 1))[0].tolist()
    assert members["fixed"]["period_steps"] == pytest.approx(start, abs=1e-2)
    assert members["learned"]["period_steps"] != pytest.approx(start, abs=1e-2)
    assert members["fixed"]["damping"] == [pytest.approx(0.01)] * 6 != members["learned"]["damping"]


def test_min_period_holds_at_every_step(tmp_path):
    train_smnist.main(["--nodes", "6", "--synthetic", "--limit-train", "64", "--epochs", "2", "--batch-size", "16",
                       "--workers", "0", "--learn", "omega", "--lr", "0.1", "--min-period", "27.9", "--skip-test",
                       "--out", str(tmp_path)])
    periods = json.loads((tmp_path / "summary.json").read_text())["members"][0]["period_steps"]
    assert min(periods) == pytest.approx(27.9, abs=2e-3) and max(periods) > 27.95
