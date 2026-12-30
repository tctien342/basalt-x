"""When to fold: the design's rule (the word-for-word end has grown by GROW steps) against folding only when the context passes a share of its room. The real budgets, nodes and `shrink`
of serve/infinity with made-up message sizes; no text, no model.  python -m serve.tests.test_infinity_sim [tokens, 1e8]"""
import random
import sys
import unittest
from concurrent.futures import ProcessPoolExecutor
from unittest import mock

from serve.infinity import budget as budgets
from serve.infinity import tree

FIXED = 8000


def count(text):
    return (len(text) + 3) // 4


def run(base, total, grow=None, share=None, seed=0, closes=.7):
    """`grow`: steps over the budget of the end. `share`: of the room, for the other rule."""
    with mock.patch.object(budgets, "GROW", grow or budgets.GROW):
        b = budgets.budget(base, FIXED)
        r, store, flow, end, seq, size, had = random.Random(seed), (), (), [], 0, 0, 0
        notes, facts, folds, again, peak, words, seen, sync = 0, 0, 0, 0, 0, 0, 0, 0
        fill = "x" * (b.node * 4)
        while had < total:
            m = int(min(b.spill, max(20, r.lognormvariate(6.2, 1.3))))
            end.append(m)
            size, had = size + m, had + m
            context = notes + size
            peak, words, seen = max(peak, context), words + m * size, seen + m * context
            if not (context > share * b.room if share else size > b.due) and context <= b.hard:
                continue
            sync += context > b.hard
            keep = 0
            while keep < len(end) and sum(end[-keep - 1:]) <= b.tail:
                keep += 1
            old, end = end[:len(end) - keep], end[len(end) - keep:]
            tasks, new, at = min(4, len(old)), [], seq
            for i in range(tasks):
                hi = seq + len(old) * (i + 1) // tasks
                new.append(tree.leaf(at, hi, {"title": "a task of the ledger", "status": "claimed" if i < tasks - 1 or r.random() < closes else "open", "outcome": fill, "why": "", "avoid": ["x"] * (r.random() < .3)}, count, b.node))
                at = hi
            seq, before = at, flow
            flow = (*flow, *new)
            room = b.flow * 9 // 10                                 # the open tasks have the rest
            if tree.total(flow) > room:
                store, flow = tree.shrink(store, flow, room * 6 // 10, count)
            tree.check(store, flow, seq)
            facts = min(b.facts, facts + r.randint(50, 400))
            same = next((i for i, (x, y) in enumerate(zip(before, flow)) if x is not y), min(len(before), len(flow)))
            size, notes, folds = sum(end), int(.6 * b.pins) + tree.total(flow) + b.flow // 10 + facts, folds + 1
            again += sum(n.tokens for n in flow[same:]) + b.flow // 10 + facts + size       # all behind the first change
        return {"peak": peak / b.room, "folds": folds, "again": again / had, "each": again / max(1, folds), "words": words / had, "share": words / seen, "sync": sync,
                "levels": max((n.level for n in (*store, *flow)), default=0), "store": len(store)}


RULES = {"grow 0.5": {"grow": .5}, "grow 1 (design)": {"grow": 1.0}, "grow 1.5": {"grow": 1.5}, "grow 2": {"grow": 2.0}, "75% of U": {"share": .75}}


def _row(args):
    base, total, name = args
    rows = [run(base, total // 4, **RULES[name], seed=s) for s in range(4)]
    return base, name, {k: (max if k in ("peak", "levels", "store") else sum)(x[k] for x in rows) / (1 if k in ("peak", "levels", "store", "folds", "sync") else 4) for k in rows[0]}


def main(total):
    print(f"{total:.0e} tokens in 4 conversations\n{'base':>8} {'rule':<16} {'peak/U':>7} {'folds':>6} {'read again/new':>15} {'read again/fold':>16} {'word for word':>14} {'of context':>11} {'waits':>6} {'levels':>7} {'store':>6}")
    with ProcessPoolExecutor(8) as pool:
        for base, name, x in pool.map(_row, [(base, total, name) for base in (32768, 131072, 262144, 524288) for name in RULES]):
            print(f"{base:>8} {name:<16} {x['peak']:>7.2f} {x['folds']:>6} {x['again']:>15.2f} {x['each']:>16,.0f} {x['words']:>14,.0f} {x['share']:>11.0%} {x['sync']:>6} {x['levels']:>7} {x['store']:>6}")


class Rules(unittest.TestCase):
    def test_both_stay_under_the_hard_line(self):
        for base in (32768, 262144, 524288):
            design, late = run(base, 3_000_000, grow=1.0), run(base, 3_000_000, share=.75)
            self.assertLess(max(design["peak"], late["peak"]), .95)
            self.assertLess(late["folds"], design["folds"])
            self.assertLess(late["again"], design["again"])
            self.assertEqual(design, run(base, 3_000_000, grow=1.0))


if __name__ == "__main__":
    main(int(float(sys.argv[1])) if len(sys.argv) > 1 else 10 ** 8)
