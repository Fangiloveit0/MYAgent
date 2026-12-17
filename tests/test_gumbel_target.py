"""Gumbel completed-Q improved-policy 目標測試（本地 patch）。

Danihelka et al., ICLR 2022。預設關；開啟時 pi 為
softmax(log prior + sigma(completed Q))，未訪問合法動作
不再恆 0。執行：python3 tests/test_gumbel_target.py
"""
import os
import random
import sys
import unittest

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "sv_ai_v2"))
sys.path.insert(0, os.path.join(ROOT, "tests"))

import test_step41 as base  # noqa: E402  (安裝 torch/Qt stubs)
from module_4_brain import (  # noqa: E402
    MCTSNode, _DeterminizedTree, gumbel_improved_policy,
    run_parallel_determinized_trees, run_single_determinized_tree)
from bench import synthetic_db  # noqa: E402
import alphazero_search as az  # noqa: E402


class TestGumbelImprovedPolicy(unittest.TestCase):
    def test_unvisited_action_gets_mass_and_better_q_wins(self):
        # 動作0 先驗高但 Q 差；動作1 先驗低 Q 好；動作2 未訪問
        out = gumbel_improved_policy(
            [0.6, 0.3, 0.1], [8, 8, 0], [-0.8, 0.8, 0.0],
            root_value=0.0)
        self.assertAlmostEqual(float(out.sum()), 1.0, places=9)
        self.assertGreater(out[1], out[0])
        self.assertGreater(out[2], 0.0)  # visit 目標此處恆 0

    def test_equal_q_recovers_prior(self):
        prior = np.array([0.5, 0.3, 0.2])
        out = gumbel_improved_policy(
            prior, [4, 4, 4], [0.1, 0.1, 0.1], root_value=0.1)
        np.testing.assert_allclose(out, prior, atol=1e-9)

    def test_more_visits_sharpens_toward_q(self):
        few = gumbel_improved_policy(
            [0.5, 0.5], [1, 1], [0.5, -0.5])
        many = gumbel_improved_policy(
            [0.5, 0.5], [200, 200], [0.5, -0.5])
        self.assertGreater(many[0], few[0])
        self.assertGreater(few[0], 0.5)

    def test_bad_inputs_fallback(self):
        self.assertEqual(
            gumbel_improved_policy([0.5], [1, 2], [0.0]).size, 0)
        out = gumbel_improved_policy(
            [0.0, 0.0], [0, 0], [np.nan, np.inf])
        np.testing.assert_allclose(out, [0.5, 0.5])
        out = gumbel_improved_policy(
            [np.nan, 1.0], [3, 3], [5.0, -5.0])  # Q 夾 [-1,1]
        self.assertAlmostEqual(float(out.sum()), 1.0, places=9)
        self.assertTrue(np.all(np.isfinite(out)))


class TestTreeIntegration(unittest.TestCase):
    def _tree(self, gumbel):
        env = base._behind_env()
        tree = _DeterminizedTree(
            env, synthetic_db(),
            env.hands[1] + env.decks[1], sims=10,
            gumbel_target=gumbel)
        tree.root.children = {
            10: MCTSNode(0.6), 11: MCTSNode(0.3), 158: MCTSNode(0.1)}
        tree.root.children[10].visits = 8
        tree.root.children[10].value_sum = -6.4
        tree.root.children[11].visits = 8
        tree.root.children[11].value_sum = 6.4
        return tree

    def test_default_off_is_visit_counts(self):
        pi, _ = self._tree(False).result()
        self.assertAlmostEqual(float(pi[10]), 0.5, places=6)
        self.assertAlmostEqual(float(pi[158]), 0.0, places=6)

    def test_gumbel_on_unvisited_nonzero_and_q_order(self):
        pi, root_val = self._tree(True).result()
        self.assertAlmostEqual(float(pi.sum()), 1.0, places=5)
        self.assertGreater(float(pi[11]), float(pi[10]))
        self.assertGreater(float(pi[158]), 0.0)
        self.assertAlmostEqual(root_val, 0.0, places=6)
        # 非 root 合法動作不捏造質量
        self.assertAlmostEqual(float(pi[0]), 0.0, places=9)

    def test_vmix_uses_network_root_value_not_visit_q(self):
        tree = self._tree(True)
        tree.root_val = -0.8
        pi, root_val = tree.result()
        expected = gumbel_improved_policy(
            [0.6, 0.3, 0.1], [8, 8, 0], [-0.8, 0.8, 0.0],
            root_value=-0.8)
        self.assertAlmostEqual(float(pi[158]),
                               float(expected[2]), places=6)
        self.assertAlmostEqual(root_val, 0.0, places=6)

    def test_alphazero_tree_reports_network_root_value(self):
        env = base._behind_env()
        calls = []
        def evaluator(states):
            calls.append(1)
            value = -0.9 if len(calls) == 1 else 0.9
            return (np.zeros((len(states), 246)),
                    np.full(len(states), value))
        root, done, root_network_value = az._run_tree(
            env, synthetic_db(), evaluator, 24,
            np.random.default_rng(1))
        self.assertGreater(done, 0)
        self.assertAlmostEqual(root_network_value, -0.9)
        self.assertGreater(root.q, 0.0)

    def test_parallel_matches_sequential_gumbel(self):
        env = base._behind_env()
        pool = env.hands[1] + env.decks[1]
        kwargs = dict(sims=15, evaluator=base._advantage_evaluator,
                      gumbel_target=True)
        random.seed(42)
        seq = [run_single_determinized_tree(
            env, None, synthetic_db(), "cpu", list(pool), **kwargs)
            for _ in range(2)]
        random.seed(42)
        par = run_parallel_determinized_trees(
            env, None, synthetic_db(), "cpu",
            [list(pool), list(pool)], **kwargs)
        for (pi_s, v_s), (pi_p, v_p) in zip(seq, par):
            np.testing.assert_allclose(pi_s, pi_p, atol=1e-6)
            self.assertAlmostEqual(v_s, v_p, places=6)
            self.assertAlmostEqual(float(pi_s.sum()), 1.0, places=5)


if __name__ == "__main__":
    unittest.main(verbosity=2)
