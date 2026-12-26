"""Models put together from the parts of two others."""
# // START GENAI — Claude, 26.12.2026
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import torch

from tools import swap_part
from wand_agent.screen_model import ScreenModel


def model(seed, messages=('',)):
    torch.manual_seed(seed)
    return ScreenModel(messages)


class SwapPartTests(unittest.TestCase):
    def test_only_the_chosen_parts_change(self):
        with tempfile.TemporaryDirectory() as folder:
            a, b, out = (Path(folder, name) for name in ('a.npz', 'b.npz', 'new/c.npz'))
            for seed, path in ((1, a), (2, b)):
                model(seed).save(path)
            with mock.patch('sys.argv', ['swap_part', '--model', str(a), '--other', str(b), '--parts', 'place', 'pace', '--out', str(out)]):
                swap_part.main()
            one, two, new = (ScreenModel.load(path).state_dict() for path in (a, b, out))
        for name in new:
            source = two if name.split('.')[0] in ('place', 'pace') else one
            self.assertTrue(torch.equal(new[name], source[name]), name)
        self.assertFalse(torch.equal(one['place.0.weight'], two['place.0.weight']))

    def test_what_cannot_be_swapped_is_refused(self):
        with tempfile.TemporaryDirectory() as folder:
            files = []
            for seed, messages in ((1, ('', 'Boing!')), (2, ('', 'Ouch!'))):
                model(seed, messages).save(Path(folder, f'{seed}.npz'))
                files.append(dict(np.load(Path(folder, f'{seed}.npz'))))
        self.assertEqual(set(swap_part.parts(files[0])), {'worth', 'pace', 'player', 'monster', 'ray', 'bounce', 'goal', 'harm', 'message', 'place'})
        for part in ('plaice', 'message'):   # no such part; and the two number the messages differently
            with self.assertRaises(ValueError):
                swap_part.swap(*files, [part])


if __name__ == '__main__':
    unittest.main()
# // END GENAI
