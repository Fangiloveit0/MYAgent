# -*- coding: utf-8 -*-
"""線B29：MCTS 四輪——sims/樹數上限、Dirichlet 極大 alpha
總和契約、evaluator/forward 回傳格式、pools 型別、
untrusted 字串、ismcts save 非 dict。"""
import os, sys, tempfile, unittest
sys.path.insert(0, os.path.dirname(__file__))
import test_step41 as t41  # noqa stub + env helper
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "sv_ai_v2"))
import numpy as np  # noqa
from module_4_brain import (  # noqa
    GLOBAL_DIM, ITEM_DIM, MAX_PARALLEL_TREES, MAX_TREE_SIMS,
    _DeterminizedTree, apply_dirichlet_noise,
    choose_planned_action, evaluate_states_batch,
    run_parallel_determinized_trees, run_single_determinized_tree)
from ismcts_config import load_ismcts_config, save_ismcts_config  # noqa


def _env_pool():
    env = t41._behind_env()
    return env, env.hands[1] + env.decks[1]


class TestB29(unittest.TestCase):
    def test_sims_capped(self):
        env, pool = _env_pool()
        for sims in (10 ** 9, 1e18):
            tree = _DeterminizedTree(
                env.clone(), t41.synthetic_db(), pool, sims=sims)
            self.assertEqual(tree.sims, MAX_TREE_SIMS)
        tree = _DeterminizedTree(
            env.clone(), t41.synthetic_db(), pool, sims=32)
        self.assertEqual(tree.sims, 32)  # 正常值不變

    def test_dirichlet_huge_alpha_sum(self):
        out = apply_dirichlet_noise(
            [0.5, 0.5], alpha=1e308, epsilon=0.5,
            rng=np.random.RandomState(0))
        self.assertAlmostEqual(float(out.sum()), 1.0, places=9)
        out = apply_dirichlet_noise(
            [0.5, 0.5], alpha=0.3, epsilon=0.25,
            rng=np.random.RandomState(0))
        self.assertAlmostEqual(float(out.sum()), 1.0, places=9)

    def test_evaluator_bad_return_value_error(self):
        env, pool = _env_pool()
        db = t41.synthetic_db()
        bad = [lambda s: None, lambda s: 5,
               lambda s: (np.zeros((len(s), 246)),
                          np.zeros(len(s)), 1),
               lambda s: (np.array([["x"] * 246] * len(s)),
                          np.zeros(len(s)))]
        for ev in bad:
            with self.assertRaises(ValueError):
                run_single_determinized_tree(
                    env.clone(), None, db, None, pool,
                    sims=2, evaluator=ev)
        # apply_leaf dict logits 同樣明示 ValueError
        tree = _DeterminizedTree(env.clone(), db, pool, sims=2)
        tree.request_leaf()
        with self.assertRaises(ValueError):
            tree.apply_leaf({1: 2}, 0.0)

    def test_pools_type_and_count(self):
        env, pool = _env_pool()
        db = t41.synthetic_db()
        ok = lambda s: (np.zeros((len(s), 246)),  # noqa
                        np.zeros(len(s)))
        for pools in (None, "abc", 123,
                      [pool] * (MAX_PARALLEL_TREES + 1)):
            with self.assertRaises(ValueError):
                run_parallel_determinized_trees(
                    env.clone(), None, db, None, pools,
                    sims=1, evaluator=ok)
        results = run_parallel_determinized_trees(
            env.clone(), None, db, None, [pool] * 3,
            sims=3, evaluator=ok)
        self.assertEqual(len(results), 3)

    def test_untrusted_string_not_excluded_wrongly(self):
        votes = np.zeros(246)
        votes[158] = 10
        votes[0] = 1
        mask = np.zeros(246, dtype=bool)
        mask[0] = mask[158] = True
        # 字串 "0" 不是動作集合：不排除、也不誤排除其他
        act, _ = choose_planned_action(
            votes, mask, untrusted_actions="0")
        self.assertEqual(act, 0)  # 防呆改選 meaningful
        # 真 untrusted 集合仍排除假卡 -> 結束回合
        act, info = choose_planned_action(
            votes, mask, untrusted_actions={0})
        self.assertEqual(act, 158)
        self.assertIn("辨識不足", info["reason"])

    def test_save_config_non_dict_and_eval_batch_bad(self):
        with tempfile.TemporaryDirectory() as td:
            path = os.path.join(td, "cfg.json")
            save_ismcts_config(None, path=path)
            cfg = load_ismcts_config(path)
            self.assertEqual(cfg["sims"], 48)
        state = [(np.zeros(GLOBAL_DIM), np.zeros((9, ITEM_DIM)),
                  np.zeros((5, ITEM_DIM)),
                  np.zeros((5, ITEM_DIM)))]
        for fwd in (lambda s: None,
                    lambda s: (np.array([["x"] * 246]),
                               np.zeros(1))):
            with self.assertRaises(ValueError):
                evaluate_states_batch(fwd, state)


if __name__ == "__main__":
    unittest.main()
