"""The HORN time loop with a backward pass worked out by hand.

With everything that does not depend on the state computed beforehand, one step is

    a  = tanh(base[t] + y V^T)             V = g W_hh,  base[t] = W_ih u[t] + b_ih + g b_hh
    y' = c_y y - c_x x + c_a a             c_y = 1 - 2 h gamma,  c_x = h omega^2,  c_a = h alpha
    x' = x + h y'

Write X, Y for the derivatives of the loss with respect to x, y. The chain rule, from the
last step to the first, gives

    E  = Y' + h X'                         y' acts on the loss directly and through x'
    D  = E * c_a (1 - a^2)                 derivative with respect to the input of the tanh
    X  = X' - c_x E
    Y  = c_y E + D V

The derivatives of the parameters are sums over time. They are added up inside the loop, so
that each step only touches small arrays that are still in the cache:

    dV = sum_t D[t]^T y[t],  dbase[t] = D[t],  dc_a = sum E a,  dc_x = -sum E x,  dc_y = sum E y

Automatic differentiation gives the same numbers (tests/test_scan.py) but records and
replays every small operation of every step, which is most of the cost for small networks.
"""

from __future__ import annotations

import torch
from torch.autograd.function import once_differentiable


class HornScan(torch.autograd.Function):
    """Positions of K networks over time.

    base [T, K, B, n], v [K, n, n], c_a, c_x, c_y [K, 1, n]. Starts at rest (x = y = 0).
    Returns x after the last step [K, B, n], or with keep_all after every step [T, K, B, n].
    """

    @staticmethod
    def forward(ctx, base, v, c_a, c_x, c_y, h, keep_all):
        steps, k, b, n = base.shape
        v_t = v.transpose(1, 2).contiguous()
        xs, ys = base.new_empty(steps + 1, k, b, n), base.new_empty(steps + 1, k, b, n)
        act = base.new_empty(steps, k, b, n)
        xs[0] = 0
        ys[0] = 0
        x_all, y_all, a_all, base_all = xs.unbind(0), ys.unbind(0), act.unbind(0), base.unbind(0)
        for t in range(steps):
            x, y, a, y_next = x_all[t], y_all[t], a_all[t], y_all[t + 1]
            torch.baddbmm(base_all[t], y, v_t, out=a)
            a.tanh_()
            torch.mul(y, c_y, out=y_next)
            y_next.addcmul_(x, c_x, value=-1).addcmul_(a, c_a)
            torch.add(x, y_next, alpha=h, out=x_all[t + 1])
        ctx.save_for_backward(xs, ys, act, v, c_a, c_x, c_y)
        ctx.h, ctx.keep_all = h, keep_all
        return xs[1:].clone() if keep_all else xs[-1].clone()

    @staticmethod
    @once_differentiable
    def backward(ctx, grad):
        xs, ys, act, v, c_a, c_x, c_y = ctx.saved_tensors
        h, keep_all, need = ctx.h, ctx.keep_all, ctx.needs_input_grad
        steps, k, b, n = act.shape
        x_all, y_all, a_all = xs.unbind(0), ys.unbind(0), act.unbind(0)
        d_all = torch.empty_like(act)
        d_t = d_all.unbind(0)
        grad_t = grad.unbind(0) if keep_all else None

        gx = grad_t[-1].clone() if keep_all else grad.clone()
        gy, e, work = torch.zeros_like(gx), torch.empty_like(gx), torch.empty_like(gx)
        g_v = torch.zeros_like(v)
        g_a, g_x, g_y = (torch.zeros_like(c) if wanted else None for c, wanted in zip((c_a, c_x, c_y), need[2:5]))
        for t in range(steps - 1, -1, -1):
            x, y, a, d = x_all[t], y_all[t], a_all[t], d_t[t]
            torch.add(gy, gx, alpha=h, out=e)
            torch.mul(e, c_a, out=work)
            torch.mul(a, a, out=d)
            torch.addcmul(work, work, d, value=-1, out=d)  # D = E c_a (1 - a^2)
            g_v.baddbmm_(d.transpose(1, 2), y)
            for total, value, sign in ((g_a, a, 1), (g_x, x, -1), (g_y, y, 1)):
                if total is not None:
                    total.add_(torch.mul(e, value, out=work).sum(dim=1, keepdim=True), alpha=sign)
            gx.addcmul_(e, c_x, value=-1)
            torch.mul(e, c_y, out=gy)
            gy.baddbmm_(d, v)
            if keep_all and t > 0:
                gx.add_(grad_t[t - 1])
        return d_all, g_v, g_a, g_x, g_y, None, None


def horn_scan(base, v, c_a, c_x, c_y, h: float, keep_all: bool = False) -> torch.Tensor:
    return HornScan.apply(base, v, c_a, c_x, c_y, h, keep_all)
