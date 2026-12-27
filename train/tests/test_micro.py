"""train/run.py: every micro-batch of a run exists, whatever the size of a later epoch's plan."""
import types
import unittest

import torch

from train import run
from train.data import Rows, plan


def rows(n: int) -> Rows:
    g = torch.Generator().manual_seed(3)
    lens = torch.randint(8, 400, (n,), generator=g).tolist()
    return Rows([torch.ones(k, dtype=torch.long) for k in lens], [torch.ones(k, dtype=torch.bool) for k in lens], {}, 0)


class MicroBatches(unittest.TestCase):
    def test_epochs_of_other_plan_sizes(self):
        data, tokens = rows(3000), 4096
        sizes = {len(plan(data, tokens, s)) for s in range(1, 12)}
        self.assertGreater(len(sizes), 1, "the test needs plans of different sizes")
        t = object.__new__(run.Trainer)
        t.train, t.job = data, types.SimpleNamespace(cfg={"batch_tokens": tokens, "seed": 1})
        t.per_epoch = len(plan(data, tokens, t._seed(0)))
        for n in range(t.per_epoch * 6 + 1):          # the read-ahead asks for one past the last
            self.assertTrue(t._micro(n))


if __name__ == "__main__":
    unittest.main()
