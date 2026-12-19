"""Tasks: sequential MNIST and a synchronisation-continuation (beat-keeping) task.

Sequential MNIST feeds one pixel per step (784 steps), as in the PNAS HORN
paper. The permuted variant shuffles pixel order with a fixed permutation.

The beat task follows the set-up of Zemlianova, Bose and Rinzel,
"Dynamical mechanisms of how an RNN keeps a beat, uncovered with a
low-dimensional reduced model", Scientific Reports 14, 26388 (2024):

* two inputs: a pulse at every beat during the synchronisation phase
  (first second), and a constant context cue of amplitude 100 / period_ms;
* target: (cos(2 pi t / period) + 1) / 2 for the whole trial, so the
  network has to keep tapping at the right tempo after the pulses stop.

Defaults here use 5 ms steps (400 steps for a 2 s trial) instead of 1 ms.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional, Sequence

import torch

# ---------------------------------------------------------------- sequential MNIST


def mnist_splits(root: str, val_size: int = 1000, download: bool = True):
    """Train, validation and test sets of MNIST images (ToTensor only, values in [0, 1]).

    The last `val_size` training images are held out for validation, as in the
    reference set-up. Turn the images into pixel sequences with `to_sequence`.
    """
    from torch.utils.data import Subset
    from torchvision import datasets, transforms

    tf = transforms.ToTensor()
    train_full = datasets.MNIST(root, train=True, download=download, transform=tf)
    test = datasets.MNIST(root, train=False, download=download, transform=tf)
    n = len(train_full)
    train = Subset(train_full, range(0, n - val_size))
    val = Subset(train_full, range(n - val_size, n))
    return train, val, test


def synthetic_splits(n_train: int, n_val: int, n_test: int, seed: int = 0):
    """Train, validation and test sets of `synthetic_smnist` images, for tests and CI."""
    from torch.utils.data import TensorDataset

    images, labels = synthetic_smnist(n_train + n_val + n_test, seed)
    a, b = n_train, n_train + n_val
    return (TensorDataset(images[:a], labels[:a]), TensorDataset(images[a:b], labels[a:b]),
            TensorDataset(images[b:], labels[b:]))


def pixel_permutation(seed: int = 0) -> torch.Tensor:
    """The fixed pixel order for permuted sequential MNIST."""
    return torch.randperm(784, generator=torch.Generator().manual_seed(seed))


def to_sequence(images: torch.Tensor, perm: Optional[torch.Tensor] = None) -> torch.Tensor:
    """[B, 1, 28, 28] images to [784, B, 1] pixel sequences."""
    seq = images.flatten(1)  # [B, 784]
    if perm is not None:
        seq = seq[:, perm.to(seq.device)]
    return seq.T.unsqueeze(-1).contiguous()


def synthetic_smnist(n: int, seed: int = 0, length: int = 784):
    """Random 'images' with learnable labels, for tests and CI (no download)."""
    gen = torch.Generator().manual_seed(seed)
    labels = torch.randint(0, 10, (n,), generator=gen)
    x = torch.rand(n, length, generator=gen) * 0.1
    x[torch.arange(n), labels * (length // 10)] = 1.0  # one bright pixel whose position codes the class
    return x.view(n, 1, 28, 28) if length == 784 else x, labels


# ---------------------------------------------------------------- beat keeping

TRAIN_TEMPOS_HZ = (2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0)
INTERP_TEMPOS_HZ = (2.5, 3.5, 4.5, 5.5, 6.5, 7.5)
EXTRAP_TEMPOS_HZ = (1.5, 9.0)


@dataclass
class BeatConfig:
    dt_ms: float = 5.0
    trial_ms: float = 2000.0
    sync_ms: float = 1000.0
    pulse_ms: float = 25.0
    cue_scale: float = 100.0   # cue = cue_scale / period_ms
    noise: float = 0.01

    @property
    def steps(self) -> int:
        return int(round(self.trial_ms / self.dt_ms))

    @property
    def sync_steps(self) -> int:
        return int(round(self.sync_ms / self.dt_ms))

    def cue(self, tempo_hz: float) -> float:
        return self.cue_scale * tempo_hz / 1000.0


def beat_batch(tempos_hz: Sequence[float], reps: int, cfg: BeatConfig = BeatConfig(),
               generator: Optional[torch.Generator] = None, noise: Optional[float] = None):
    """Inputs [T, B, 2] (pulse, cue), targets [T, B, 1] and the tempo of each trial [B]."""
    # Times are worked out in float64. In float32, 3 * (1000 / 6) comes out just above
    # 500, so a beat that lands exactly on a step (6 Hz at 500 ms) would start one step late.
    tempos = torch.tensor([f for f in tempos_hz for _ in range(reps)], dtype=torch.float64)
    T, B = cfg.steps, len(tempos)
    t_ms = torch.arange(T, dtype=torch.float64)[:, None] * cfg.dt_ms  # [T, 1]
    period = 1000.0 / tempos[None, :]                                  # [1, B]

    beats_so_far = torch.floor(t_ms / period + 1e-9)
    phase_ms = t_ms - beats_so_far * period                            # time since the last beat
    pulse = ((phase_ms < cfg.pulse_ms) & (t_ms < cfg.sync_ms)).float()
    cue = (cfg.cue_scale / period).expand(T, B).float()
    u = torch.stack([pulse, cue], dim=-1)
    sigma = cfg.noise if noise is None else noise
    if sigma > 0:
        u = u + sigma * torch.randn(u.shape, generator=generator)

    target = ((torch.cos(2 * math.pi * t_ms / period) + 1) / 2).unsqueeze(-1).float()
    return u, target, tempos.float()


def beat_peaks(signal: torch.Tensor, cfg: BeatConfig, threshold: float = 0.5) -> list[int]:
    """Steps of the continuation phase where one readout [T] has a peak above the threshold."""
    s = signal.detach().cpu()
    return [t for t in range(max(cfg.sync_steps, 1), len(s) - 1)
            if s[t] >= s[t - 1] and s[t] > s[t + 1] and s[t] > threshold]


def produced_tempo(output: torch.Tensor, cfg: BeatConfig, threshold: float = 0.5) -> torch.Tensor:
    """Tempo (Hz) the network produces in the continuation phase, from its mean inter-peak interval.

    output: [T, B] readout. Returns [B] tempos, NaN where fewer than two peaks occur.
    """
    tempos = torch.full((output.shape[1],), float("nan"))
    for b in range(output.shape[1]):
        peaks = beat_peaks(output[:, b], cfg, threshold)
        if len(peaks) >= 2:
            interval_ms = (peaks[-1] - peaks[0]) / (len(peaks) - 1) * cfg.dt_ms
            tempos[b] = 1000.0 / interval_ms
    return tempos
