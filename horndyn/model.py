"""Harmonic oscillator recurrent networks (HORN) and matched baselines.

Every HORN node i is a driven, damped harmonic oscillator

    x_i'' + 2 gamma_i x_i' + omega_i^2 x_i = alpha_i * tanh(I_ext,i + g * I_rec,i)

with I_rec = W_hh y + b_hh acting on the velocity y = x', and g = 1 / sqrt(n).
The ODE is integrated with symplectic Euler and step h:

    y[t+1] = y[t] + h * (alpha * tanh(I_ext[t] + g * (W_hh y[t] + b_hh)) - omega^2 x[t] - 2 gamma y[t])
    x[t+1] = x[t] + h * y[t+1]

This follows the equations in Effenberger, Carvalho, Dubinin and Singer,
"The functional role of oscillatory dynamics in neocortical circuits",
PNAS 122(4), 2025.

Two things differ from a plain loop over time:

1. The input projection W_ih u[t] + b_ih is computed for all time steps in
   one matrix multiply before the loop, so each step only does the
   recurrent product.
2. The module holds an ensemble of K independent networks with stacked
   parameters ([K, ...]) and runs them together with batched matrix
   multiplies. Small recurrent nets on a GPU are limited by kernel launches,
   not arithmetic, so K networks cost little more than one. This is what
   makes seed and hyperparameter sweeps cheap.

Training normally uses the time loop in scan.py, which has a hand-written backward pass.
The plain loop below gives the same numbers through automatic differentiation; it is used
with torch.compile, under autocast, and when the states or a starting state are asked for.

The natural frequency, damping and input gain of every node are fixed by default, as in the
paper. With learn=("omega", "gamma", "alpha") they are trained too. Each one is its starting
value times exp(shift), so it stays positive and can be read off after training.

The state (x, y) is always kept in float32, even under autocast, because the
update adds small increments (h * y) to x over hundreds of steps.
"""

from __future__ import annotations

import math
from typing import Optional, Sequence, Union

import torch
from torch import nn

from .scan import horn_scan

Number = Union[float, int]
Spec = Union[Number, Sequence[Number], torch.Tensor]


def _per_node(value: Spec, k: int, n: int, name: str) -> torch.Tensor:
    """Broadcast a scalar, a per-model list [K] or a full [K, n] table to [K, n]."""
    t = torch.as_tensor(value, dtype=torch.get_default_dtype())
    if t.dim() == 0:
        return t.expand(k, n).clone()
    if t.dim() == 1 and t.numel() == k:
        return t[:, None].expand(k, n).clone()
    if t.dim() == 1 and t.numel() == n and k == 1:
        return t[None, :].clone()
    if t.shape == (k, n):
        return t.clone()
    raise ValueError(f"{name}: expected a scalar, [K={k}] or [K={k}, n={n}], got shape {tuple(t.shape)}")


def log_uniform_omega(k: int, n: int, period_min: float, period_max: float,
                      generator: Optional[torch.Generator] = None) -> torch.Tensor:
    """Natural frequencies whose periods (in steps) are log-uniform in [period_min, period_max]."""
    u = torch.rand(k, n, generator=generator)
    period = period_min * (period_max / period_min) ** u
    return 2 * math.pi / period


def horn_step(x: torch.Tensor, y: torch.Tensor, drive: torch.Tensor,
              w_hh_t: torch.Tensor, b_hh: torch.Tensor, gain: float, h: float,
              alpha: torch.Tensor, omega_sq: torch.Tensor, two_gamma: torch.Tensor):
    """One symplectic Euler step for K networks at once.

    Shapes: x, y, drive [K, B, n]; w_hh_t [K, n, n] (already transposed);
    b_hh, alpha, omega_sq, two_gamma [K, 1, n].
    """
    rec = torch.baddbmm(b_hh, y, w_hh_t)
    force = alpha * torch.tanh(drive + gain * rec) - omega_sq * x - two_gamma * y
    y = y + h * force.to(y.dtype)
    x = x + h * y
    return x, y


class HORN(nn.Module):
    """K independent HORNs evaluated in one pass.

    Input u has shape [T, B, n_in] (time first). The same input goes to every
    network in the ensemble. Output has shape [K, B, n_out] for
    readout="last", or [K, T, B, n_out] for readout="all".
    """

    def __init__(self, n_in: int, n_nodes: int, n_out: int, *, ensemble: int = 1,
                 h: float = 1.0, alpha: Spec = 0.04, omega: Spec = 2 * math.pi / 28,
                 gamma: Spec = 0.01, readout: str = "last", seed: Optional[int] = None,
                 learn: Sequence[str] = ()):
        super().__init__()
        if readout not in ("last", "all"):
            raise ValueError("readout must be 'last' or 'all'")
        if not set(learn) <= {"omega", "gamma", "alpha"}:
            raise ValueError("learn can hold 'omega', 'gamma' and 'alpha'")
        k, n = ensemble, n_nodes
        self.n_in, self.n_nodes, self.n_out, self.ensemble = n_in, n_nodes, n_out, ensemble
        self.h = float(h)
        self.gain = 1.0 / math.sqrt(n_nodes)
        self.readout = readout

        gen = torch.Generator().manual_seed(seed) if seed is not None else None

        def uniform(shape, fan_in):
            # same distribution as torch.nn.Linear's default initialisation
            bound = 1.0 / math.sqrt(fan_in)
            return nn.Parameter((torch.rand(*shape, generator=gen) * 2 - 1) * bound)

        self.w_ih = uniform((k, n, n_in), n_in)
        self.b_ih = uniform((k, n), n_in)
        self.w_hh = uniform((k, n, n), n)
        self.b_hh = uniform((k, n), n)
        self.w_ho = uniform((k, n_out, n), n)
        self.b_ho = uniform((k, n_out), n)

        self.register_buffer("alpha", _per_node(alpha, k, n, "alpha"))
        self.register_buffer("omega", _per_node(omega, k, n, "omega"))
        self.register_buffer("gamma", _per_node(gamma, k, n, "gamma"))
        self.learn = tuple(sorted(learn))
        for name in self.learn:
            self.register_parameter(f"{name}_shift", nn.Parameter(torch.zeros(k, n)))
        self._step = horn_step
        self.use_scan = True

    def oscillators(self):
        """The input gain, natural frequency and damping of every node, each [K, n]."""
        return tuple(getattr(self, name) * torch.exp(getattr(self, f"{name}_shift"))
                     if name in self.learn else getattr(self, name) for name in ("alpha", "omega", "gamma"))

    @torch.no_grad()
    def limit_periods(self, min_steps: float) -> None:
        """Slow down every learned oscillator whose period is shorter than min_steps time steps.

        Training can push an oscillator past the point where the step itself is unstable,
        omega h = 2 sqrt(1 - h gamma), a period of a little over pi steps. The drive is bounded
        by the tanh, so this is the only way the state can grow without limit.
        """
        if "omega" in self.learn:
            highest = torch.log(2 * math.pi / (min_steps * self.h * self.omega))
            self.omega_shift.copy_(torch.minimum(self.omega_shift, highest))

    def compile_step(self, **kwargs) -> None:
        """Compile the per-step function with torch.compile (fuses the elementwise ops)."""
        self._step = torch.compile(horn_step, **kwargs)
        self.use_scan = False

    def input_drive(self, u: torch.Tensor) -> torch.Tensor:
        """W_ih u[t] + b_ih for every step and every network: [K, T, B, n]."""
        drive = torch.einsum("tbi,kni->ktbn", u, self.w_ih.to(u.dtype))
        return drive + self.b_ih[:, None, None, :].to(drive.dtype)

    def forward(self, u: torch.Tensor, state=None, return_states: bool = False):
        B = u.shape[1]
        k, n = self.ensemble, self.n_nodes
        alpha, omega, gamma = (value[:, None, :] for value in self.oscillators())

        if self.use_scan and state is None and not return_states and not torch.is_autocast_enabled(u.device.type):
            base = torch.einsum("tbi,kni->tkbn", u.to(self.w_hh.dtype), self.w_ih)
            base = base + (self.b_ih + self.gain * self.b_hh)[:, None, :]
            x = horn_scan(base.contiguous(), self.gain * self.w_hh, self.h * alpha, self.h * omega ** 2,
                          1 - 2 * self.h * gamma, self.h, keep_all=self.readout == "all")
            if self.readout == "all":  # [T, K, B, n]
                return torch.einsum("tkbn,kon->ktbo", x, self.w_ho) + self.b_ho[:, None, None, :]
            return torch.baddbmm(self.b_ho[:, None, :], x, self.w_ho.transpose(1, 2))

        drive = self.input_drive(u)
        if state is None:
            # state in the parameters' dtype (float32 under autocast, float64 for analysis)
            x = torch.zeros(k, B, n, device=u.device, dtype=self.w_hh.dtype)
            y = torch.zeros(k, B, n, device=u.device, dtype=self.w_hh.dtype)
        else:
            x, y = (s.to(self.w_hh.dtype) for s in state)

        w_hh_t = self.w_hh.transpose(1, 2)
        b_hh = self.b_hh[:, None, :]
        omega_sq, two_gamma = omega ** 2, 2 * gamma

        xs, ys = [], []
        # unbind, not drive[:, t]: the backward pass of an index fills a zero tensor the size
        # of the whole drive at every step, so its cost grows with T squared
        for d in drive.unbind(1):
            x, y = self._step(x, y, d, w_hh_t, b_hh, self.gain, self.h,
                              alpha, omega_sq, two_gamma)
            if self.readout == "all" or return_states:
                xs.append(x)
                ys.append(y)

        if self.readout == "all":
            xt = torch.stack(xs, dim=1)  # [K, T, B, n]
            out = torch.einsum("ktbn,kon->ktbo", xt, self.w_ho) + self.b_ho[:, None, None, :]
        else:
            out = torch.baddbmm(self.b_ho[:, None, :], x, self.w_ho.transpose(1, 2))

        if return_states:
            return out, (torch.stack(xs, dim=1), torch.stack(ys, dim=1))
        return out

    def extra_repr(self) -> str:
        return (f"n_in={self.n_in}, n_nodes={self.n_nodes}, n_out={self.n_out}, "
                f"ensemble={self.ensemble}, h={self.h}, readout={self.readout}")


class GatedRNN(nn.Module):
    """GRU or LSTM with a linear readout, returning [1, B, n_out] like HORN with K = 1.

    With memory_steps = T the gates start out remembering for between 1 and T steps, spread
    over the units (the "chrono" start of Tallec and Ollivier, 2018). It is the gated
    counterpart of giving the oscillators a spread of periods.
    """

    def __init__(self, kind: str, n_in: int, n_hidden: int, n_out: int, readout: str = "last",
                 memory_steps: Optional[int] = None):
        super().__init__()
        cls = {"gru": nn.GRU, "lstm": nn.LSTM}[kind]
        self.rnn = cls(n_in, n_hidden)
        self.out = nn.Linear(n_hidden, n_out)
        self.readout = readout
        self.ensemble = 1
        if memory_steps:
            self._start_with_long_memory(kind, n_hidden, memory_steps)

    @torch.no_grad()
    def _start_with_long_memory(self, kind, n, steps):
        """A gate with bias log(m) keeps m / (m + 1) of the state, a memory of about m steps.

        PyTorch stores the biases gate by gate: reset, update, new for the GRU (the update gate
        is the share that is kept) and input, forget, new, output for the LSTM.
        """
        bias = torch.log(1 + (steps - 2) * torch.rand(n))
        total, extra = self.rnn.bias_ih_l0, self.rnn.bias_hh_l0  # the two are added together
        total[n:2 * n], extra[n:2 * n] = bias, 0
        if kind == "lstm":
            total[:n], extra[:n] = -bias, 0

    def forward(self, u: torch.Tensor):
        seq, _ = self.rnn(u)  # [T, B, H]
        if self.readout == "all":
            return self.out(seq)[None]
        return self.out(seq[-1])[None]


def count_params(module: nn.Module, per_model: bool = True) -> int:
    """Trainable parameters, divided by the ensemble size when per_model is True."""
    total = sum(p.numel() for p in module.parameters() if p.requires_grad)
    k = getattr(module, "ensemble", 1)
    return total // k if per_model else total


# Sizes that give about 2.5k and 10k parameters for one input and ten classes,
# as in the PNAS paper's comparisons.
MATCHED_SIZES = {
    "2.5k": {"horn": 43, "gru": 25, "lstm": 22},
    "10k": {"horn": 94, "gru": 54, "lstm": 47},
}


def build_model(kind: str, n_in: int, n_hidden: int, n_out: int, **horn_kwargs) -> nn.Module:
    if kind == "horn":
        return HORN(n_in, n_hidden, n_out, **horn_kwargs)
    readout = horn_kwargs.get("readout", "last")
    return GatedRNN(kind, n_in, n_hidden, n_out, readout=readout, memory_steps=horn_kwargs.get("memory_steps"))
