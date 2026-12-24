"""The numpy LSTM must compute what torch.nn.LSTM computes, and the same gradients."""
# // START GENAI — Claude, 24.12.2026
import unittest

import torch
from torch import nn

from wand_agent import fast_lstm


def by_torch(lstm, x, state, first):
    h, c = state
    hs, cs = [], []
    for t in range(len(x)):
        keep = (~first[t]).to(x.dtype).view(1, -1, 1)
        _, (h, c) = lstm(x[t:t + 1], (h * keep, c * keep))
        hs.append(h[0])
        cs.append(c[0])
    return torch.stack(hs), torch.stack(cs)


class FastLstmTests(unittest.TestCase):
    def compare(self, steps, n, inputs, size, use_c, dtype=torch.float64, close=1e-10):
        torch.manual_seed(steps + n)
        lstm = nn.LSTM(inputs, size).to(dtype)
        x = torch.randn(steps, n, inputs, dtype=dtype, requires_grad=True)
        state = tuple(torch.randn(1, n, size, dtype=dtype, requires_grad=True) for _ in range(2))
        first = torch.rand(steps, n) < 0.15
        weights = torch.randn(2, steps, n, size, dtype=dtype)
        found = []
        for method in (by_torch, fast_lstm.run):
            h, c = method(lstm, x, state, first)
            loss = (weights[0] * h).sum() + (weights[1] * c).sum() * use_c
            wanted = [x, *state, *lstm.parameters()]
            found.append([h, c, *torch.autograd.grad(loss, wanted)])
        for a, b in zip(*found):
            torch.testing.assert_close(a, b, rtol=close, atol=close)

    def test_same_outputs_and_gradients_as_torch(self):
        for steps, n, inputs, size in ((1, 1, 3, 2), (1, 14, 5, 4), (40, 7, 6, 5), (150, 2, 4, 8)):
            for use_c in (True, False):
                with self.subTest(steps=steps, n=n, use_c=use_c):
                    self.compare(steps, n, inputs, size, use_c)

    def test_single_precision_of_the_real_size(self):
        self.compare(128, 7, 128, 128, False, torch.float32, 2e-4)

    def test_no_new_games_and_no_gradient(self):
        lstm = nn.LSTM(3, 4)
        x, state = torch.randn(9, 2, 3), (torch.zeros(1, 2, 4), torch.zeros(1, 2, 4))
        with torch.inference_mode():
            h, c = fast_lstm.run(lstm, x, state)
            expected, (last_h, last_c) = lstm(x, state)
        torch.testing.assert_close(h, expected)
        torch.testing.assert_close(c[-1], last_c[0])


if __name__ == '__main__':
    unittest.main()
# // END GENAI
