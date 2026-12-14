# -*- coding: utf-8 -*-
"""線F22：MCTS 三輪——終局根 value、短 pool 補齊、
evaluator 列數驗證、fpu 非有限。"""
import os, sys, unittest
sys.path.insert(0, os.path.dirname(__file__))
import test_step41 as t41  # noqa stub + env helper
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "sv_ai_v2"))
import numpy as np  # noqa
from module_4_brain import (  # noqa
    _DeterminizedTree, run_parallel_determinized_trees,
    run_single_determinized_tree)


def _env():
    return t41._behind_env()


class TestF22(unittest.TestCase):
    def test_terminal_root_value(self):
        for winner_offset, expect in ((0, 1.0), (1, -1.0)):
            env = _env()
            env.done = True
            env.winner = (env.active + winner_offset) % 2
            tree = _DeterminizedTree(
                env, t41.synthetic_db(),
                env.hands[1] + env.decks[1], sims=5)
            self.assertIsNone(tree.request_leaf())
            self.assertTrue(tree.done)
            self.assertEqual(tree.result()[1], expect)

    def test_short_or_bad_pool_preserves_counts(self):
        env = _env()
        h, d = len(env.hands[1]), len(env.decks[1])
        for pool in (env.hands[1][:1], [], None, [None, "x"]):
            tree = _DeterminizedTree(
                env.clone(), t41.synthetic_db(), pool, sims=3)
            self.assertEqual(len(tree.base_sim.hands[1]), h)
            self.assertEqual(len(tree.base_sim.decks[1]), d)
        # 過長 pool 仍截斷至實際張數（線F20）
        pool = (env.hands[1] + env.decks[1]) * 2
        tree = _DeterminizedTree(
            env.clone(), t41.synthetic_db(), pool, sims=3)
        self.assertEqual(len(tree.base_sim.hands[1]), h)
        self.assertEqual(len(tree.base_sim.decks[1]), d)

    def test_evaluator_row_mismatch_explicit(self):
        env = _env()
        db = t41.synthetic_db()
        pool = env.hands[1] + env.decks[1]
        bad = [
            lambda s: (np.zeros((0, 246)), np.zeros(0)),
            lambda s: (np.zeros((len(s) + 1, 246)),
                       np.zeros(len(s) + 1)),
            lambda s: (np.zeros((len(s), 246)), np.zeros(0)),
            lambda s: (np.zeros(246), np.zeros(1)),
        ]
        for ev in bad:
            with self.assertRaises(ValueError):
                run_single_determinized_tree(
                    env.clone(), None, db, None, pool,
                    sims=2, evaluator=ev)
            with self.assertRaises(ValueError):
                run_parallel_determinized_trees(
                    env.clone(), None, db, None, [pool] * 3,
                    sims=2, evaluator=ev)
        # 正常 evaluator 不受影響
        ok = lambda s: (np.zeros((len(s), 246)),  # noqa
                        np.zeros(len(s)))
        pi, val = run_single_determinized_tree(
            env.clone(), None, db, None, pool, sims=5,
            evaluator=ok)
        self.assertAlmostEqual(float(pi.sum()), 1.0, places=6)

    def test_fpu_nonfinite_and_bool_sims(self):
        env = _env()
        pool = env.hands[1] + env.decks[1]
        for fpu in (float("inf"), float("-inf")):
            tree = _DeterminizedTree(
                env.clone(), t41.synthetic_db(), pool,
                sims=3, fpu_reduction=fpu)
            self.assertTrue(np.isfinite(tree.fpu_reduction))
        tree = _DeterminizedTree(
            env.clone(), t41.synthetic_db(), pool, sims=True)
        self.assertEqual(tree.sims, 30)


if __name__ == "__main__":
    unittest.main()
