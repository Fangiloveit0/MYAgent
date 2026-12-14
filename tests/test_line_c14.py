# -*- coding: utf-8 -*-
"""線C14：MCTS 擴展非有限 logits/value/prior 防呆、pi 回退。"""
import os, sys, unittest
sys.path.insert(0, os.path.dirname(__file__))
import test_step41 as t41  # noqa 安裝 torch 等 stub + env helper
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "sv_ai_v2"))
import numpy as np  # noqa
from module_4_brain import (  # noqa
    _DeterminizedTree, apply_dirichlet_noise, unvisited_q)


def _tree(sims=10, **kw):
    env = t41._behind_env()
    return _DeterminizedTree(
        env, t41.synthetic_db(), env.hands[1] + env.decks[1],
        sims=sims, **kw)


class TestC14(unittest.TestCase):
    def test_nonfinite_logits_priors_finite(self):
        for logits in (np.full(246, np.nan),
                       np.full(246, np.inf),
                       np.full(246, -np.inf)):
            tree = _tree()
            tree.request_leaf()
            tree.apply_leaf(logits, 0.0)
            priors = [c.prior for c in tree.root.children.values()]
            self.assertTrue(priors)
            self.assertTrue(all(np.isfinite(priors)))
            self.assertAlmostEqual(sum(priors), 1.0, places=9)
        # 單一 +Inf 合法動作獨佔先驗，NaN 動作質量 0
        tree = _tree()
        tree.request_leaf()
        legal = list(tree._pending[3])
        logits = np.zeros(246)
        logits[legal[0]] = np.inf
        if len(legal) > 1:
            logits[legal[1]] = np.nan
        tree.apply_leaf(logits, 0.0)
        self.assertEqual(tree.root.children[legal[0]].prior, 1.0)
        if len(legal) > 1:
            self.assertEqual(tree.root.children[legal[1]].prior, 0.0)

    def test_nonfinite_value_clamped(self):
        for value, expect in ((float("nan"), 0.0),
                              (float("inf"), 1.0),
                              (float("-inf"), -1.0), (5.0, 1.0)):
            tree = _tree()
            tree.request_leaf()
            tree.apply_leaf(np.zeros(246), value)
            self.assertEqual(tree.root.q, expect)
            self.assertEqual(tree.result()[1], expect)

    def test_short_logits_explicit_error_and_no_pending(self):
        tree = _tree()
        tree.request_leaf()
        with self.assertRaises(ValueError):
            tree.apply_leaf(np.zeros(3), 0.0)
        tree2 = _tree()
        with self.assertRaises(RuntimeError):
            tree2.apply_leaf(np.zeros(246), 0.0)

    def test_sims_and_noise_params_sanitized(self):
        for sims in (float("nan"), float("inf"), None, "x"):
            self.assertEqual(_tree(sims=sims).sims, 30)
        self.assertEqual(_tree(sims=0).sims, 1)
        priors = np.array([0.5, 0.5])
        for alpha, eps in ((float("nan"), 0.25),
                           (float("inf"), 0.25),
                           (0.3, float("nan"))):
            out = apply_dirichlet_noise(
                priors, alpha, eps, rng=np.random.RandomState(1))
            np.testing.assert_array_equal(out, priors)
        self.assertAlmostEqual(
            unvisited_q(float("nan"), float("nan")), -0.2)

    def test_sims1_pi_falls_back_to_prior(self):
        tree = _tree(sims=1)
        tree.request_leaf()
        logits = np.zeros(246)
        legal = list(tree._pending[3])
        logits[legal[0]] = 10.0
        tree.apply_leaf(logits, 0.25)
        pi, value = tree.result()
        self.assertAlmostEqual(float(pi.sum()), 1.0, places=6)
        self.assertEqual(int(np.argmax(pi)), legal[0])
        self.assertEqual(value, 0.25)

    def test_search_continues_after_nan_leaf(self):
        tree = _tree(sims=6)
        while not tree.done:
            state = tree.request_leaf()
            if state is None:
                break
            tree.apply_leaf(np.full(246, np.nan), float("nan"))
        pi, value = tree.result()
        self.assertAlmostEqual(float(pi.sum()), 1.0, places=6)
        self.assertTrue(np.isfinite(value))
        self.assertTrue(all(
            np.isfinite(c.prior) and np.isfinite(c.q)
            for c in tree.root.children.values()))


if __name__ == "__main__":
    unittest.main()
