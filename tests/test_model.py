"""Tests for the HORN module: shapes, the paper's equations, ensembles and precision."""

import math

import pytest
import torch

from horndyn.model import (HORN, MATCHED_SIZES, GatedRNN, _per_node, build_model, count_params,
                           log_uniform_omega)

PARAM_NAMES = ["w_ih", "b_ih", "w_hh", "b_hh", "w_ho", "b_ho"]


def paper_loop(model, u, k=0):
    """The update equations from the paper, written out one step at a time in float64.

    Returns the readout at every step [T, B, n_out] and the positions x [T, B, n]
    for member k of the ensemble.
    """
    w_ih, b_ih = model.w_ih[k].double(), model.b_ih[k].double()
    w_hh, b_hh = model.w_hh[k].double(), model.b_hh[k].double()
    w_ho, b_ho = model.w_ho[k].double(), model.b_ho[k].double()
    alpha, omega, gamma = model.alpha[k].double(), model.omega[k].double(), model.gamma[k].double()
    h = model.h
    n = w_hh.shape[0]
    g = 1.0 / math.sqrt(n)

    T, B, _ = u.shape
    x = torch.zeros(B, n, dtype=torch.float64)
    y = torch.zeros(B, n, dtype=torch.float64)
    xs = []
    for t in range(T):
        i_ext = u[t] @ w_ih.T + b_ih
        i_rec = y @ w_hh.T + b_hh
        y = y + h * (alpha * torch.tanh(i_ext + g * i_rec) - omega ** 2 * x - 2 * gamma * y)
        x = x + h * y
        xs.append(x)
    xs = torch.stack(xs)
    return xs @ w_ho.T + b_ho, xs


def copy_member(ensemble, k):
    """A single-network HORN holding the parameters of member k of an ensemble."""
    single = HORN(ensemble.n_in, ensemble.n_nodes, ensemble.n_out, h=ensemble.h,
                  alpha=ensemble.alpha[k], omega=ensemble.omega[k], gamma=ensemble.gamma[k],
                  readout=ensemble.readout).to(ensemble.w_hh.dtype)
    with torch.no_grad():
        for name in PARAM_NAMES:
            getattr(single, name).copy_(getattr(ensemble, name)[k:k + 1])
    return single


# ---------------------------------------------------------------- shapes and sizes


@pytest.mark.parametrize("k", [1, 3])
def test_output_shapes(k):
    T, B, n_in, n, n_out = 20, 4, 2, 8, 5
    u = torch.randn(T, B, n_in)

    last = HORN(n_in, n, n_out, ensemble=k, readout="last")
    assert last(u).shape == (k, B, n_out)

    every = HORN(n_in, n, n_out, ensemble=k, readout="all")
    out, (xs, ys) = every(u, return_states=True)
    assert out.shape == (k, T, B, n_out)
    assert xs.shape == ys.shape == (k, T, B, n)


@pytest.mark.parametrize("kind", ["gru", "lstm"])
def test_gated_rnn_shapes(kind):
    u = torch.randn(20, 4, 1)
    assert GatedRNN(kind, 1, 6, 10)(u).shape == (1, 4, 10)
    assert GatedRNN(kind, 1, 6, 10, readout="all")(u).shape == (1, 20, 4, 10)


@pytest.mark.parametrize("size, target", [("2.5k", 2500), ("10k", 10000)])
def test_matched_sizes_have_about_the_right_parameter_count(size, target):
    for kind, n_hidden in MATCHED_SIZES[size].items():
        count = count_params(build_model(kind, 1, n_hidden, 10))
        assert abs(count - target) / target < 0.10, (kind, count)


def test_count_params_is_per_model_for_ensembles():
    one = HORN(1, 43, 10)
    five = HORN(1, 43, 10, ensemble=5)
    assert count_params(five) == count_params(one)
    assert count_params(five, per_model=False) == 5 * count_params(one)


def test_per_node_broadcasting():
    assert torch.equal(_per_node(0.5, 2, 3, "a"), torch.full((2, 3), 0.5))
    assert torch.equal(_per_node([1.0, 2.0], 2, 3, "a"), torch.tensor([[1.0] * 3, [2.0] * 3]))
    assert torch.equal(_per_node([1.0, 2.0, 3.0], 1, 3, "a"), torch.tensor([[1.0, 2.0, 3.0]]))
    table = torch.rand(2, 3)
    assert torch.equal(_per_node(table, 2, 3, "a"), table)
    with pytest.raises(ValueError):
        _per_node([1.0, 2.0, 3.0, 4.0], 2, 3, "a")


def test_log_uniform_omega_periods_stay_in_range():
    gen = torch.Generator().manual_seed(0)
    omega = log_uniform_omega(4, 100, 15, 150, gen)
    period = 2 * math.pi / omega
    assert omega.shape == (4, 100)
    assert period.min() >= 15 and period.max() <= 150


# ---------------------------------------------------------------- the equations


@pytest.mark.parametrize("readout", ["last", "all"])
def test_matches_explicit_loop_of_paper_equations(readout):
    n = 12
    gen = torch.Generator().manual_seed(0)
    model = HORN(3, n, 4, readout=readout, seed=1,
                 alpha=0.02 + 0.04 * torch.rand(n, generator=gen),
                 omega=log_uniform_omega(1, n, 10, 60, gen)[0],
                 gamma=0.005 + 0.02 * torch.rand(n, generator=gen)).double()
    u = torch.randn(60, 3, 3, dtype=torch.float64)

    out, (xs, _) = model(u, return_states=True)
    expected_out, expected_xs = paper_loop(model, u)

    assert torch.allclose(xs[0], expected_xs, rtol=0, atol=1e-12)
    if readout == "all":
        assert torch.allclose(out[0], expected_out, rtol=0, atol=1e-12)
    else:
        assert torch.allclose(out[0], expected_out[-1], rtol=0, atol=1e-12)


def test_default_hyperparameters_match_the_reference_settings():
    model = HORN(1, 32, 10)
    assert model.h == 1.0
    assert model.gain == pytest.approx(1 / math.sqrt(32))
    assert torch.allclose(model.alpha, torch.tensor(0.04))
    assert torch.allclose(model.omega, torch.tensor(2 * math.pi / 28))
    assert torch.allclose(model.gamma, torch.tensor(0.01))


def test_continuing_from_a_saved_state_equals_one_long_run():
    model = HORN(2, 10, 3, readout="all", seed=2).double()
    u = torch.randn(40, 5, 2, dtype=torch.float64)

    full = model(u)
    first, (xs, ys) = model(u[:25], return_states=True)
    second = model(u[25:], state=(xs[:, -1], ys[:, -1]))

    assert torch.allclose(torch.cat([first, second], dim=1), full, rtol=0, atol=1e-13)


# ---------------------------------------------------------------- ensembles


def test_ensemble_equals_separate_models_outputs_and_gradients():
    ensemble = HORN(2, 16, 3, ensemble=3, readout="all", seed=5,
                    omega=[0.1, 0.2, 0.3], gamma=[0.01, 0.02, 0.03]).double()
    singles = [copy_member(ensemble, k) for k in range(3)]
    u = torch.randn(50, 4, 2, dtype=torch.float64)
    target = torch.randn(50, 4, 3, dtype=torch.float64)

    out = ensemble(u)
    ((out - target) ** 2).sum().backward()

    for k, single in enumerate(singles):
        single_out = single(u)
        ((single_out - target) ** 2).sum().backward()
        assert torch.allclose(out[k], single_out[0], rtol=0, atol=1e-12)
        for name in PARAM_NAMES:
            grad_ens = getattr(ensemble, name).grad[k]
            grad_one = getattr(single, name).grad[0]
            assert torch.allclose(grad_ens, grad_one, rtol=0, atol=1e-12), (k, name)


def test_summed_loss_with_adam_trains_members_independently():
    """Adam works element by element, so one optimiser on the summed loss of K
    members takes exactly the steps that K separate optimisers would take."""
    ensemble = HORN(2, 8, 3, ensemble=3, seed=7, omega=[0.2, 0.3, 0.4]).double()
    singles = [copy_member(ensemble, k) for k in range(3)]
    u = torch.randn(30, 5, 2, dtype=torch.float64)
    target = torch.randn(5, 3, dtype=torch.float64)

    opt = torch.optim.Adam(ensemble.parameters(), lr=1e-2)
    single_opts = [torch.optim.Adam(s.parameters(), lr=1e-2) for s in singles]
    for _ in range(3):
        loss = ((ensemble(u) - target) ** 2).mean(dim=(1, 2)).sum()
        opt.zero_grad()
        loss.backward()
        opt.step()
        for single, single_opt in zip(singles, single_opts):
            single_loss = ((single(u)[0] - target) ** 2).mean()
            single_opt.zero_grad()
            single_loss.backward()
            single_opt.step()

    for k, single in enumerate(singles):
        for name in PARAM_NAMES:
            assert torch.allclose(getattr(ensemble, name)[k], getattr(single, name)[0],
                                  rtol=0, atol=1e-12), (k, name)


# ---------------------------------------------------------------- precision


def test_state_stays_float32_under_autocast():
    model = HORN(1, 8, 4, readout="all", seed=0)
    u = torch.rand(30, 2, 1)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        out, (xs, ys) = model(u, return_states=True)
    assert xs.dtype == torch.float32
    assert ys.dtype == torch.float32
    assert torch.isfinite(out).all()


def test_backward_cost_does_not_grow_with_the_square_of_the_length():
    """Indexing the precomputed drive at every step would put one full-size gradient buffer
    per time step in the backward pass. Look for those index nodes in the autograd graph."""
    model = HORN(1, 5, 2, ensemble=2, seed=0)
    model.use_scan = False  # the plain loop, used with torch.compile and autocast
    out = model(torch.rand(30, 4, 1))
    names, queue, seen = [], [out.grad_fn], set()
    while queue:
        node = queue.pop()
        if node is None or node in seen:
            continue
        seen.add(node)
        names.append(node.name())
        queue += [parent for parent, _ in node.next_functions]
    assert len(names) > 30  # the walk did reach back through the time steps
    assert not [name for name in names if name.startswith("SelectBackward")]


@pytest.mark.parametrize("kind", ["gru", "lstm"])
def test_long_memory_start_keeps_the_state_for_1_to_t_steps(kind):
    n, steps = 400, 784
    torch.manual_seed(0)
    rnn = GatedRNN(kind, 1, n, 10, memory_steps=steps).rnn
    with torch.no_grad():
        for name, p in rnn.named_parameters():
            if name.startswith("weight"):
                p.zero_()

    def step(start):  # the part of the state that is carried to the next step
        if kind == "gru":
            return rnn(torch.zeros(1, 1, 1), torch.full((1, 1, n), start))[1]
        return rnn(torch.zeros(1, 1, 1), (torch.zeros(1, 1, n), torch.full((1, 1, n), start)))[1][1]

    kept = (step(1.0) - step(0.0)).detach().double().flatten()
    memory = kept / (1 - kept)  # kept = m / (m + 1)
    assert 0.9 < memory.min() < 20 and 750 < memory.max() < steps
    assert memory.mean() == pytest.approx(steps / 2, rel=0.1)


def test_a_learned_oscillator_is_only_safe_above_the_shortest_stable_period():
    model = HORN(1, 5, 2, gamma=0.02, seed=0, learn=["omega"])
    u = torch.rand(3000, 2, 1, generator=torch.Generator().manual_seed(0))
    limit = 2 * math.sqrt(1 - 0.02)  # largest stable omega, from the 2 x 2 matrix of one uncoupled step

    def largest_output(omega):
        with torch.no_grad():
            model.omega_shift[0, 2] = math.log(omega / model.omega[0, 2].item())
            return model(u).abs().max().item()

    assert largest_output(0.99 * limit) < 100
    assert not largest_output(1.01 * limit) < 1e30  # infinite or not a number
    model.limit_periods(4)
    periods = 2 * math.pi / model.oscillators()[1][0]
    assert periods.tolist() == pytest.approx([28, 28, 4, 28, 28])  # only the fast one is moved
    with torch.no_grad():
        assert model(u).abs().max().item() < 100


def test_limiting_periods_leaves_fixed_oscillators_alone():
    model = HORN(1, 5, 2, omega=2 * math.pi / 3.5, seed=0)
    model.limit_periods(4)
    assert (2 * math.pi / model.oscillators()[1]).flatten().tolist() == pytest.approx([3.5] * 5)
