"""Dynamical-systems analysis of trained HORNs.

Because the recurrent coupling acts only on the velocity y, a HORN driven by a
constant input d has exactly one fixed point, and it has a closed form:

    y* = 0,   x* = alpha * tanh(d + g * b_hh) / omega^2

(set x[t+1] = x[t], which forces y[t+1] = 0, then y[t+1] = y[t] forces y = 0,
so W_hh y drops out). The stability of that point is set by the 2n x 2n
Jacobian of the one-step map, which is also available in closed form:

    z        = d + g (W y + b)
    dy'/dx   = -h diag(omega^2)
    dy'/dy   = I + h (diag(alpha * sech^2(z)) g W - diag(2 gamma))
    dx'/dx   = I - h^2 diag(omega^2)
    dx'/dy   = h dy'/dy

A complex pair of eigenvalues leaving the unit circle as an input changes is a
Neimark-Sacker bifurcation, the discrete-time counterpart of a Hopf
bifurcation: the network starts to oscillate on its own, at roughly the
frequency arg(lambda) / (2 pi dt). The functions below compute these
quantities and check them against simulation.

All analysis runs in float64 on one network of the ensemble (index k).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional, Sequence

import numpy as np
import torch

from .model import HORN


@dataclass
class Net:
    """Float64 copy of one network from a HORN ensemble."""
    w_ih: torch.Tensor
    b_ih: torch.Tensor
    w_hh: torch.Tensor
    b_hh: torch.Tensor
    w_ho: torch.Tensor
    b_ho: torch.Tensor
    alpha: torch.Tensor
    omega: torch.Tensor
    gamma: torch.Tensor
    h: float
    gain: float

    @property
    def n(self) -> int:
        return self.w_hh.shape[0]


def extract(model: HORN, k: int = 0) -> Net:
    g = lambda t: t[k].detach().to("cpu", torch.float64)
    alpha, omega, gamma = model.oscillators()
    return Net(g(model.w_ih), g(model.b_ih), g(model.w_hh), g(model.b_hh), g(model.w_ho),
               g(model.b_ho), g(alpha), g(omega), g(gamma),
               model.h, model.gain)


def input_drive(net: Net, u: torch.Tensor) -> torch.Tensor:
    """W_ih u + b_ih for an input vector (or a batch of them)."""
    return torch.as_tensor(u, dtype=torch.float64) @ net.w_ih.T + net.b_ih


def step(net: Net, x: torch.Tensor, y: torch.Tensor, d: torch.Tensor):
    z = d + net.gain * (y @ net.w_hh.T + net.b_hh)
    y = y + net.h * (net.alpha * torch.tanh(z) - net.omega ** 2 * x - 2 * net.gamma * y)
    x = x + net.h * y
    return x, y


def fixed_point(net: Net, d: torch.Tensor):
    """Closed-form fixed point (x*, y*) for constant drive d."""
    x = net.alpha * torch.tanh(d + net.gain * net.b_hh) / net.omega ** 2
    return x, torch.zeros_like(x)


def jacobian(net: Net, x: torch.Tensor, y: torch.Tensor, d: torch.Tensor) -> torch.Tensor:
    """Analytic Jacobian of (x, y) -> (x', y'), state ordered as [x; y]."""
    n, h = net.n, net.h
    eye = torch.eye(n, dtype=torch.float64)
    z = d + net.gain * (y @ net.w_hh.T + net.b_hh)
    sech2 = 1.0 - torch.tanh(z) ** 2
    dyy = eye + h * ((net.alpha * sech2)[:, None] * net.gain * net.w_hh - torch.diag(2 * net.gamma))
    dyx = -h * torch.diag(net.omega ** 2)
    dxx = eye + h * dyx
    dxy = h * dyy
    return torch.cat([torch.cat([dxx, dxy], 1), torch.cat([dyx, dyy], 1)], 0)


def jacobian_autograd(net: Net, x, y, d) -> torch.Tensor:
    """Same Jacobian through autograd, used to test the analytic one."""
    n = net.n

    def f(s):
        x1, y1 = step(net, s[:n], s[n:], d)
        return torch.cat([x1, y1])

    return torch.autograd.functional.jacobian(f, torch.cat([x, y]))


@dataclass
class Spectrum:
    eigenvalues: np.ndarray
    radius: float          # largest |lambda|
    freq_hz: float         # frequency of the leading oscillatory mode
    leading: complex


def spectrum_at_fixed_point(net: Net, d: torch.Tensor, dt_s: float) -> Spectrum:
    x, y = fixed_point(net, d)
    lam = np.linalg.eigvals(jacobian(net, x, y, d).numpy())
    osc = lam[np.abs(lam.imag) > 1e-9]
    pool = osc if osc.size else lam
    lead = pool[np.argmax(np.abs(pool))]
    freq = abs(np.angle(lead)) / (2 * math.pi * dt_s)
    return Spectrum(lam, float(np.abs(lam).max()), float(freq), complex(lead))


def simulate(net: Net, u_const: torch.Tensor, steps: int, x0_scale: float = 1e-3,
             seed: int = 0, u_seq: Optional[torch.Tensor] = None, from_fixed_point: bool = False,
             keep_x: bool = True):
    """Run one network with constant input (or an input sequence).

    Starts from a small random state, or from the fixed point of u_const plus
    that small perturbation. Returns readout [steps, n_out] and x [steps, n]
    (None with keep_x=False, which saves memory in long runs).
    """
    gen = torch.Generator().manual_seed(seed)
    d_const = input_drive(net, u_const)
    x = torch.randn(net.n, generator=gen, dtype=torch.float64) * x0_scale
    y = torch.randn(net.n, generator=gen, dtype=torch.float64) * x0_scale
    if from_fixed_point:
        x = x + fixed_point(net, d_const)[0]
    outs, xs = [], []
    for t in range(steps):
        d = input_drive(net, u_seq[t]) if u_seq is not None else d_const
        x, y = step(net, x, y, d)
        if keep_x:
            xs.append(x)
        outs.append(x @ net.w_ho.T + net.b_ho)
    return torch.stack(outs).numpy(), torch.stack(xs).numpy() if keep_x else None


def dominant_frequency(signal: np.ndarray, dt_s: float, fmin: float = 0.5) -> float:
    """Peak of a Hann-windowed spectrum, refined by parabolic interpolation."""
    s = np.asarray(signal, dtype=float)
    s = s - s.mean()
    if np.allclose(s, 0):
        return 0.0
    w = np.hanning(len(s))
    spec = np.abs(np.fft.rfft(s * w))
    freqs = np.fft.rfftfreq(len(s), dt_s)
    spec[freqs < fmin] = 0
    i = int(np.argmax(spec))
    if 0 < i < len(spec) - 1:
        a, b, c = np.log(spec[i - 1] + 1e-30), np.log(spec[i] + 1e-30), np.log(spec[i + 1] + 1e-30)
        shift = 0.5 * (a - c) / (a - 2 * b + c) if (a - 2 * b + c) != 0 else 0.0
        return float((i + shift) * (freqs[1] - freqs[0]))
    return float(freqs[i])


@dataclass
class SweepRow:
    cue: float
    radius: float
    freq_linear_hz: float
    amplitude: float
    freq_sim_hz: float


def cue_sweep(net: Net, cues: Sequence[float], cue_index: int, n_in: int, dt_s: float,
              steps: int = 4000, out_index: int = 0) -> list[SweepRow]:
    """For each constant cue (all other inputs zero): linear prediction and simulated behaviour.

    The simulated amplitude and frequency use the second half of the run, after transients.
    """
    rows = []
    for c in cues:
        u = torch.zeros(n_in, dtype=torch.float64)
        u[cue_index] = c
        spec = spectrum_at_fixed_point(net, input_drive(net, u), dt_s)
        out, _ = simulate(net, u, steps, from_fixed_point=True)
        tail = out[steps // 2:, out_index]
        amp = float(tail.max() - tail.min())
        f = dominant_frequency(tail, dt_s) if amp > 1e-6 else 0.0
        rows.append(SweepRow(float(c), spec.radius, spec.freq_hz, amp, f))
    return rows


def decay_time(radius: float, dt_s: float) -> float:
    """Seconds for a mode with |lambda| = radius < 1 to shrink by a factor e (infinite from 1 up)."""
    return -dt_s / math.log(radius) if radius < 1 else math.inf


def envelope(signal: np.ndarray, window: int) -> np.ndarray:
    """Peak-to-peak size of a signal [T, ...] in consecutive windows of `window` steps."""
    s = np.asarray(signal)
    n = len(s) // window
    s = s[:n * window].reshape(n, window, *s.shape[1:])
    return s.max(axis=1) - s.min(axis=1)


def fit_decay(times_s: np.ndarray, sizes: np.ndarray, floor: float = 1e-6):
    """Fit sizes = A exp(-t / tau) by least squares on log(size), over the sizes above `floor`.

    Returns (tau, R^2). tau is infinite when the size does not shrink, and both are
    NaN with fewer than three usable points.
    """
    keep = np.asarray(sizes) > floor
    if keep.sum() < 3:
        return math.nan, math.nan
    t, logs = np.asarray(times_s)[keep], np.log(np.asarray(sizes)[keep])
    slope, intercept = np.polyfit(t, logs, 1)
    spread = np.sum((logs - logs.mean()) ** 2)
    r2 = 1 - np.sum((logs - slope * t - intercept) ** 2) / spread if spread > 0 else math.nan
    return (-1 / slope if slope < 0 else math.inf), float(r2)


def track_frequency(signal: np.ndarray, dt_s: float, window_s: float, hop_s: float):
    """Strongest frequency of a signal [T] in sliding windows.

    Returns the window centres in seconds, the frequencies and the peak-to-peak sizes.
    """
    window, hop = int(round(window_s / dt_s)), int(round(hop_s / dt_s))
    starts = range(0, len(signal) - window + 1, hop)
    parts = [np.asarray(signal[s:s + window]) for s in starts]
    return (np.array([(s + window / 2) * dt_s for s in starts]),
            np.array([dominant_frequency(part, dt_s) for part in parts]),
            np.array([part.max() - part.min() for part in parts]))


def radius_crossings(net: Net, drive_of_cue, cues: Sequence[float], dt_s: float, tol: float = 1e-6):
    """Cues where the spectral radius at the fixed point passes through 1.

    Looks for sign changes of (radius - 1) between neighbouring cues and narrows each
    one down by bisection. A complex pair crossing there is a Neimark-Sacker
    bifurcation; its frequency is reported too.
    """
    def excess(c):
        return spectrum_at_fixed_point(net, drive_of_cue(c), dt_s).radius - 1

    found = []
    values = [excess(c) for c in cues]
    for lo, hi, f_lo, f_hi in zip(cues[:-1], cues[1:], values[:-1], values[1:]):
        if (f_lo > 0) == (f_hi > 0):
            continue
        while hi - lo > tol:
            mid = (lo + hi) / 2
            if (excess(mid) > 0) == (f_lo > 0):
                lo = mid
            else:
                hi = mid
        spec = spectrum_at_fixed_point(net, drive_of_cue(hi), dt_s)
        found.append({"cue": hi, "becomes": "stable" if f_lo > 0 else "unstable",
                      "freq_hz": spec.freq_hz, "complex_pair": abs(spec.leading.imag) > 1e-9})
    return found
