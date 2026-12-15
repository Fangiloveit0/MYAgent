# -*- coding: utf-8 -*-
"""線B32：MCTS 五輪——和局非零和 backprop、越界/NaN mask、
np.int64 untrusted、bool 參數/耗時、字串/bool evaluator。"""
import os, sys, unittest
sys.path.insert(0, os.path.dirname(__file__))
import test_step41 as t41  # noqa stub + env helper
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "sv_ai_v2"))
import numpy as np  # noqa
from module_4_brain import (  # noqa
    GLOBAL_DIM, ITEM_DIM, MCTSNode, _DeterminizedTree,
    apply_dirichlet_noise, choose_planned_action,
    evaluate_states_batch, run_single_determinized_tree,
    sample_action_from_pi, unvisited_q)
from ismcts_config import adapt_sims, recommend_sims  # noqa


def _env_pool():
    env = t41._behind_env()
    return env, env.hands[1] + env.decks[1]


class TestB32(unittest.TestCase):
    def test_draw_backprop_symmetric(self):
        env, pool = _env_pool()
        env.hp = [10, 10]
        env.turn = 99  # 結束回合 -> 超限同血和局 winner=-1
        tree = _DeterminizedTree(
            env, t41.synthetic_db(), pool, sims=1)
        tree.root.children[158] = MCTSNode(1.0)
        self.assertIsNone(tree.request_leaf())
        # 和局雙方各 -0.3，root/子節點不得拿到 +0.3
        self.assertAlmostEqual(tree.root.value_sum, -0.3)
        self.assertAlmostEqual(
            tree.root.children[158].value_sum, -0.3)
        self.assertAlmostEqual(tree.result()[1], -0.3)

    def test_choose_bounds_mask_untrusted(self):
        votes = np.zeros(300)
        votes[299] = 10
        votes[158] = 1
        mask = np.zeros(300, dtype=bool)
        mask[299] = mask[158] = True
        act, _ = choose_planned_action(votes, mask)
        self.assertEqual(act, 158)  # 不建議 246+ 越界動作
        votes = np.zeros(246)
        votes[0] = 5
        votes[158] = 1
        mask = np.zeros(246)
        mask[0] = np.nan
        mask[158] = 1
        act, _ = choose_planned_action(votes, mask)
        self.assertEqual(act, 158)  # NaN mask 非合法
        mask = np.zeros(246, dtype=bool)
        mask[0] = mask[158] = True
        for untrusted in ({np.int64(0)}, np.array([0])):
            act, _ = choose_planned_action(
                votes, mask, untrusted_actions=untrusted)
            self.assertEqual(act, 158)
        act, _ = choose_planned_action(votes, mask)
        self.assertEqual(act, 0)  # 正常路徑不變

    def test_bool_params_and_timing(self):
        env, pool = _env_pool()
        tree = _DeterminizedTree(
            env.clone(), t41.synthetic_db(), pool,
            fpu_reduction=True, dirichlet_alpha=True,
            dirichlet_epsilon=True)
        self.assertEqual(tree.fpu_reduction, 0.2)
        self.assertEqual(tree.dirichlet_alpha, 0.0)
        self.assertEqual(tree.dirichlet_epsilon, 0.0)
        out = apply_dirichlet_noise(
            [0.5, 0.5], alpha=True, epsilon=True,
            rng=np.random.RandomState(0))
        self.assertTrue(np.allclose(out, [0.5, 0.5]))
        self.assertEqual(sample_action_from_pi([True, False]), 158)
        self.assertAlmostEqual(unvisited_q(True, True), -0.2)
        self.assertEqual(recommend_sims(True, 48, 500), 48)
        self.assertEqual(recommend_sims(250, 48, True), 48)
        self.assertEqual(
            adapt_sims(48, True, 500, planned_steps=7), 48)
        self.assertEqual(recommend_sims(250, 48, 500), 64)

    def test_evaluator_string_bool_rejected(self):
        env, pool = _env_pool()
        db = t41.synthetic_db()
        bad = [
            lambda s: (np.array([["0"] * 246] * len(s)),
                       np.zeros(len(s))),
            lambda s: (np.zeros((len(s), 246)),
                       np.array(["0.5"] * len(s))),
            lambda s: (np.zeros((len(s), 246), dtype=bool),
                       np.zeros(len(s))),
            lambda s: (np.zeros((len(s), 246)),
                       np.array([True] * len(s))),
        ]
        for ev in bad:
            with self.assertRaises(ValueError):
                run_single_determinized_tree(
                    env.clone(), None, db, None, pool,
                    sims=2, evaluator=ev)
        state = [(np.zeros(GLOBAL_DIM), np.zeros((9, ITEM_DIM)),
                  np.zeros((5, ITEM_DIM)),
                  np.zeros((5, ITEM_DIM)))]
        with self.assertRaises(ValueError):
            evaluate_states_batch(
                lambda s: (np.array([["0"] * 246]),
                           np.zeros(1)), state)
        # apply_leaf 直接呼叫：字串 value 不捏造、字串 logits 報錯
        tree = _DeterminizedTree(env.clone(), db, pool, sims=2)
        tree.request_leaf()
        tree.apply_leaf(np.zeros(246), "0.5")
        self.assertEqual(tree.root_val, 0.0)
        tree = _DeterminizedTree(env.clone(), db, pool, sims=2)
        tree.request_leaf()
        with self.assertRaises(ValueError):
            tree.apply_leaf(np.array(["0"] * 246), 0.0)


if __name__ == "__main__":
    unittest.main()
