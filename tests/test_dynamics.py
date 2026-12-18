"""Tests for the float64 dynamical-systems analysis in horndyn.dynamics."""

import math

import numpy as np
import pytest
import torch

from horndyn import dynamics as D
from horndyn.model import HORN, log_uniform_omega

DT = 0.005  # seconds per step, as in the beat task


def coupled_net(gamma=0.01, coupling=5.0, n=12, seed=3):
    """One network with heterogeneous frequencies and a recurrent matrix strong
    enough that the coupling term matters."""
    gen = torch.Generator().manual_seed(seed)
    model = HORN(2, n, 1, seed=seed, gamma=gamma,
                 omega=log_uniform_omega(1, n, 15, 150, gen)[0]).double()
    with torch.no_grad():
        model.w_hh.mul_(coupling)
    return D.extract(model)


def uncoupled_net(omega, gamma, alpha=0.04):
    """A network with W_hh = 0, so every node is an independent damped oscillator."""
    model = HORN(2, len(omega), 1, seed=0, alpha=alpha,
                 omega=torch.tensor(omega), gamma=torch.tensor(gamma)).double()
    with torch.no_grad():
        model.w_hh.zero_()
    return D.extract(model)


def stored(net):
    """omega and gamma as the network holds them (rounded to float32 when it was built)."""
    return net.omega.numpy(), net.gamma.numpy()


def node_eigenvalues(omega, gamma, h=1.0):
    """Eigenvalues of one uncoupled node's 2x2 Jacobian.

    J = [[1 - h^2 w^2, h (1 - 2 h gamma)], [-h w^2, 1 - 2 h gamma]], so
    trace = 2 - h^2 w^2 - 2 h gamma and det = 1 - 2 h gamma.
    """
    trace = 2 - h ** 2 * omega ** 2 - 2 * h * gamma
    det = 1 - 2 * h * gamma
    root = np.sqrt(complex(trace ** 2 / 4 - det))
    return trace / 2 + root, trace / 2 - root


# ---------------------------------------------------------------- Jacobian and fixed point


def test_analytic_jacobian_matches_autograd():
    net = coupled_net()
    gen = torch.Generator().manual_seed(1)
    x = 0.5 * torch.randn(net.n, generator=gen, dtype=torch.float64)
    y = 0.5 * torch.randn(net.n, generator=gen, dtype=torch.float64)
    d = D.input_drive(net, torch.tensor([0.3, 0.7]))

    analytic = D.jacobian(net, x, y, d)
    numeric = D.jacobian_autograd(net, x, y, d)
    assert analytic.shape == (2 * net.n, 2 * net.n)
    assert torch.allclose(analytic, numeric, rtol=0, atol=1e-13)


def test_closed_form_fixed_point_does_not_move():
    net = coupled_net()
    d = D.input_drive(net, torch.tensor([0.3, -0.8]))
    x, y = D.fixed_point(net, d)
    x1, y1 = D.step(net, x, y, d)
    assert torch.all(y == 0)
    assert (x1 - x).abs().max() < 1e-15
    assert (y1 - y).abs().max() < 1e-15


def test_stable_fixed_point_attracts_the_state():
    net = coupled_net(gamma=0.05)
    u = torch.tensor([0.5, 0.2])
    d = D.input_drive(net, u)
    assert D.spectrum_at_fixed_point(net, d, DT).radius < 1

    _, xs = D.simulate(net, u, steps=1500, x0_scale=0.1)
    x_star, _ = D.fixed_point(net, d)
    assert np.allclose(xs[-1], x_star.numpy(), rtol=0, atol=1e-10)


# ---------------------------------------------------------------- uncoupled nodes


OMEGA = [2 * math.pi / p for p in (20, 35, 50, 80, 120)]  # periods in steps
GAMMA = [0.02, 0.0005, 0.03, 0.01, 0.015]


def test_uncoupled_jacobian_matches_two_by_two_formula():
    net = uncoupled_net(OMEGA, GAMMA)
    n, h = net.n, net.h
    omega, gamma = stored(net)
    d = D.input_drive(net, torch.tensor([0.4, 0.1]))
    jac = D.jacobian(net, *D.fixed_point(net, d), d).numpy()

    for i, (w, g) in enumerate(zip(omega, gamma)):
        block = jac[np.ix_([i, n + i], [i, n + i])]
        expected = [[1 - h ** 2 * w ** 2, h * (1 - 2 * h * g)], [-h * w ** 2, 1 - 2 * h * g]]
        assert np.allclose(block, expected, rtol=0, atol=1e-15)
        assert np.linalg.det(block) == pytest.approx(1 - 2 * h * g, abs=1e-14)

    expected_eigs = np.concatenate([node_eigenvalues(w, g) for w, g in zip(omega, gamma)])
    eigs = np.linalg.eigvals(jac)
    assert np.allclose(np.sort_complex(eigs), np.sort_complex(expected_eigs), rtol=0, atol=1e-12)
    assert np.allclose(np.sort(np.abs(eigs)), np.sort(np.sqrt(1 - 2 * np.repeat(gamma, 2))),
                       rtol=0, atol=1e-12)


def test_free_oscillation_frequency_matches_eigenvalue_angle():
    """Kick each node away from the fixed point and let it ring: the FFT peak of
    its position should sit at arg(lambda) / (2 pi dt)."""
    net = uncoupled_net(OMEGA, GAMMA)
    _, xs = D.simulate(net, torch.tensor([0.4, 0.1]), steps=4000, from_fixed_point=True)

    for i, (w, g) in enumerate(zip(*stored(net))):
        predicted = abs(np.angle(node_eigenvalues(w, g)[0])) / (2 * math.pi * DT)
        measured = D.dominant_frequency(xs[:, i], DT)
        assert measured == pytest.approx(predicted, rel=0.002), i


def test_spectrum_reports_the_slowest_decaying_mode():
    net = uncoupled_net(OMEGA, GAMMA)
    omega, gamma = stored(net)
    spec = D.spectrum_at_fixed_point(net, D.input_drive(net, torch.zeros(2)), DT)
    slowest = int(np.argmin(gamma))
    lam = node_eigenvalues(omega[slowest], gamma[slowest])[0]
    assert spec.eigenvalues.shape == (2 * net.n,)
    assert spec.radius == pytest.approx(math.sqrt(1 - 2 * gamma[slowest]), abs=1e-12)
    assert spec.freq_hz == pytest.approx(abs(np.angle(lam)) / (2 * math.pi * DT), rel=1e-9)


# ---------------------------------------------------------------- frequency and cue sweep


def test_dominant_frequency_of_a_clean_sinusoid():
    t = np.arange(2000) * DT
    assert D.dominant_frequency(np.sin(2 * math.pi * 3.7 * t), DT) == pytest.approx(3.7, rel=0.005)
    assert D.dominant_frequency(np.zeros(2000), DT) == 0.0


def test_cue_sweep_on_a_stable_network_shows_no_oscillation():
    net = uncoupled_net(OMEGA, [0.01] * len(OMEGA))
    rows = D.cue_sweep(net, [0.0, 0.5, 1.0], cue_index=1, n_in=2, dt_s=DT)
    assert [r.cue for r in rows] == [0.0, 0.5, 1.0]
    for r in rows:
        assert r.radius < 1
        assert r.amplitude < 1e-6
        assert r.freq_sim_hz == 0.0


def test_cue_sweep_on_an_unstable_network_oscillates_at_the_predicted_frequency():
    """Negative damping on one node pushes its eigenvalue pair outside the unit
    circle; the simulated readout should then oscillate at the linear frequency."""
    net = uncoupled_net(OMEGA, [0.01, 0.01, -0.001, 0.01, 0.01])
    rows = D.cue_sweep(net, [0.0, 0.5], cue_index=1, n_in=2, dt_s=DT)
    for r in rows:
        assert r.radius > 1
        assert r.amplitude > 1e-6
        assert r.freq_sim_hz == pytest.approx(r.freq_linear_hz, rel=0.01)
