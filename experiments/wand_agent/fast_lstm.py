"""The agent's LSTM in numpy, forwards and backwards: the same function as torch.nn.LSTM, much faster here.

PyTorch goes through a game step by step with a dozen tiny operations per step and keeps a record of each for
the gradient. With 7 games in a batch that bookkeeping takes nearly all the time of a training run. Here the
gradient is written out by hand (backpropagation through time), so a step costs a few numpy calls each way.
Only the matrix products are left to torch: on a Mac it uses Apple's matrix unit, which numpy does not (13 to 17
times as fast at the sizes here).

    i, f, o = sigmoid(...), g = tanh(...)   of  x_t W_x + h W_h + b        (PyTorch's order: i, f, g, o)
    c = f * c + i * g,   h = o * tanh(c)
"""
# // START GENAI — Claude, 24.12.2026
import numpy as np
import torch


class _Run(torch.autograd.Function):
    """x [T, N, D], memory h, c [N, H] before step 0, weights, keep [T, N, 1] (0 where a new game starts) -> h, c after every step."""

    @staticmethod
    def forward(ctx, x, h, c, w_x, w_h, bias, keep):
        ctx.set_materialize_grads(False)
        x, w_x, w_h = x.detach(), w_x.detach(), w_h.detach()
        h, c = h.detach().numpy(), c.detach().numpy()
        steps, n, size = len(x), len(h), h.shape[1]
        kind = h.dtype.type
        # tanh(a / 2) / 2 + 1 / 2 = sigmoid(a), so one tanh serves all four gates.
        scale = np.repeat(np.array([0.5, 0.5, 1, 0.5], kind), size)
        shift = np.repeat(np.array([0.5, 0.5, 0, 0.5], kind), size)
        gates = torch.addmm(bias.detach(), x.reshape(steps * n, -1), w_x.t()).numpy().reshape(steps, n, 4 * size)
        across, product = w_h.t(), torch.empty((n, 4 * size), dtype=x.dtype)
        product_ = product.numpy()   # the same memory
        old_h, old_c, hs, cs, squashed = (np.empty((steps, n, size), kind) for _ in range(5))
        before = torch.from_numpy(old_h)
        cleared = np.zeros(steps, bool) if keep is None else (keep == 0).any((1, 2))
        for t in range(steps):
            if cleared[t]:
                h, c = h * keep[t], c * keep[t]
            old_h[t], old_c[t] = h, c
            z = gates[t]
            torch.mm(before[t], across, out=product)
            z += product_
            z *= scale
            np.tanh(z, z)
            z *= scale
            z += shift
            c = z[:, size:2 * size] * c
            c += z[:, :size] * z[:, 2 * size:3 * size]
            tc = np.tanh(c, squashed[t])
            h = z[:, 3 * size:] * tc
            hs[t], cs[t] = h, c
        ctx.kept = x, w_x, w_h, gates, old_h, old_c, squashed, keep, cleared
        return torch.from_numpy(hs), torch.from_numpy(cs)

    @staticmethod
    def backward(ctx, grad_h, grad_c):
        x, w_x, w_h, gates, old_h, old_c, squashed, keep, cleared = ctx.kept
        steps, n, size = old_h.shape
        grad_h, grad_c = (None if g is None else g.numpy() for g in (grad_h, grad_c))
        i, f, g, o = (gates.reshape(steps, n, 4, size)[:, :, k] for k in range(4))
        # Everything that does not depend on later steps, for all steps at once.
        through_h = o * (1 - squashed ** 2)
        factor = np.stack([g * i * (1 - i), old_c * f * (1 - f), i * (1 - g * g)], 2)
        factor_o = squashed * o * (1 - o)
        d = np.empty((steps, n, 4, size), old_h.dtype)
        dh, dc = np.zeros((n, size), old_h.dtype), np.zeros((n, size), old_h.dtype)
        flat, back = torch.from_numpy(d).view(steps, n, 4 * size), torch.empty((n, size), dtype=x.dtype)
        for t in range(steps - 1, -1, -1):
            if grad_h is not None:
                dh = dh + grad_h[t]
            dc = dc + dh * through_h[t]
            if grad_c is not None:
                dc += grad_c[t]
            now = d[t]
            np.multiply(factor[t], dc[:, None], now[:, :3])
            np.multiply(dh, factor_o[t], now[:, 3])
            dh = torch.mm(flat[t], w_h, out=back).numpy()
            dc *= f[t]
            if cleared[t]:
                dh *= keep[t]
                dc *= keep[t]
        flat = flat.reshape(steps * n, 4 * size)
        return (torch.mm(flat, w_x).view(x.shape) if ctx.needs_input_grad[0] else None, torch.from_numpy(dh), torch.from_numpy(dc),
                torch.mm(flat.t(), x.reshape(steps * n, -1)), torch.mm(flat.t(), torch.from_numpy(old_h).view(steps * n, size)), flat.sum(0), None)


def run(lstm, x, state, first=None):
    """x [T, N, D] through a one-layer nn.LSTM. first [T, N]: this step starts a new game, forget everything before it.
    Returns the memory after every step: h, c, each [T, N, H]."""
    keep = None if first is None or not first.any() else (~first).numpy()[..., None].astype(x.detach().numpy().dtype)
    return _Run.apply(x, state[0][0], state[1][0], lstm.weight_ih_l0, lstm.weight_hh_l0, lstm.bias_ih_l0 + lstm.bias_hh_l0, keep)
# // END GENAI
