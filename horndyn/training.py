"""Helpers shared by the training scripts."""

from __future__ import annotations

import subprocess
from pathlib import Path

import torch

from .model import HORN


def parse_list(text) -> list[float]:
    """'0.1,0.2' -> [0.1, 0.2]"""
    return [float(v) for v in str(text).split(",")]


def fmt_time(seconds: float) -> str:
    m, s = divmod(int(round(seconds)), 60)
    return f"{m // 60}:{m % 60:02d}:{s:02d}" if m >= 60 else f"{m}:{s:02d}"


def git_commit() -> str:
    """Short hash of the checked-out commit, marked when tracked files have been changed."""
    def git(*args):
        return subprocess.run(["git", *args], cwd=Path(__file__).parent, capture_output=True,
                              text=True, check=True).stdout.strip()
    try:
        changed = git("status", "--porcelain", "--untracked-files=no")
        return git("rev-parse", "--short", "HEAD") + ("-modified" if changed else "")
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def keep_member(best_state: dict, model: torch.nn.Module, m: int, k: int) -> None:
    """Store member m's current parameters in best_state (a copy of the model's state dict)."""
    for name, t in model.state_dict().items():
        if k == 1:
            best_state[name] = t.detach().clone()
        else:
            best_state[name][m] = t[m].detach()


def clip_by_member(model: HORN, max_norm: float) -> torch.Tensor:
    """Clip the gradient norm of each ensemble member separately; returns the norms [K].

    torch's clip_grad_norm_ uses one norm for all parameters, so a large gradient in
    one member would shrink the updates of the others. A member whose gradient is not
    finite gets a zero gradient for this step.
    """
    params = [p for p in model.parameters() if p.grad is not None]
    norm = sum(p.grad.flatten(1).pow(2).sum(1) for p in params).sqrt()
    scale = (max_norm / (norm + 1e-6)).clamp(max=1.0)
    scale = torch.where(torch.isfinite(norm), scale, torch.zeros_like(scale))
    for p in params:
        grad = torch.nan_to_num(p.grad, nan=0.0, posinf=0.0, neginf=0.0)
        p.grad = grad * scale.view(-1, *[1] * (p.dim() - 1))
    return norm


def save_horn(path, model: HORN, state: dict, **extra) -> None:
    """Save a HORN so that `load_horn` can rebuild it. `extra` holds plain settings."""
    shape = dict(n_in=model.n_in, n_nodes=model.n_nodes, n_out=model.n_out,
                 ensemble=model.ensemble, h=model.h, readout=model.readout, learn=model.learn)
    torch.save({"shape": shape, "state_dict": state, "extra": extra}, path)


def load_horn(path):
    """(model, extra) from a file written by `save_horn`."""
    saved = torch.load(path, map_location="cpu")
    model = HORN(**saved["shape"])
    model.load_state_dict(saved["state_dict"])
    return model, saved["extra"]
