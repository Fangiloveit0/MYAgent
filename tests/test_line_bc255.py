# -*- coding: utf-8 -*-
"""線BC255：MCTS 搜尋預算/節點上限/逾時降級。

原預算僅在 plan_turn_safe 步與步之間檢查，首步 8 樹 x
sims 葉評估可獨自超 target 數十倍（實測 target50ms、
evaluator 20ms/批、sims48 首步 2068ms）。修正：搜尋
迴圈內 deadline 降級（至少 1 輪根展開）、live 傳入剩餘
預算；訓練/手動 sims 不傳 deadline 語意不變。
"""
import math
import os
import sys
import time
import unittest

sys.path.insert(0, os.path.dirname(__file__))
import test_step18  # noqa 安裝 torch 等 stub
sys.path.insert(0, os.path.join(
    os.path.dirname(__file__), "..", "sv_ai_v2"))
from bench import (  # noqa: E402
    synthetic_db, synthetic_env, _StubBelief, make_stub_evaluator)
from module_4_brain import (  # noqa: E402
    MAX_PARALLEL_TREES, MAX_TREE_SIMS, TacticalBrainV2,
    run_parallel_determinized_trees, run_single_determinized_tree)


class TestDeadlineDegrade(unittest.TestCase):
    def setUp(self):
        self.db = synthetic_db()
        self.env = synthetic_env(self.db)
        self.belief = _StubBelief(self.db)

    def _slow(self, delay=0.02):
        base = make_stub_evaluator()
        calls = [0]

        def slow(states):
            calls[0] += 1
            time.sleep(delay)
            return base(states)
        return slow, calls

    def test_parallel_deadline_partial_result(self):
        slow, calls = self._slow()
        info = {}
        t0 = time.perf_counter()
        results = run_parallel_determinized_trees(
            self.env, None, self.db, None,
            self.belief.sample_hidden_pools(8), sims=48,
            evaluator=slow, deadline=t0 + 0.05,
            budget_info=info)
        elapsed = time.perf_counter() - t0
        self.assertTrue(info["deadline_hit"])
        self.assertTrue(all(1 <= d < 48
                            for d in info["sims_done"]))
        self.assertLess(calls[0], 48)
        self.assertLess(elapsed, 1.0)  # 原需 48 批 x 20ms
        for pi, _val in results:
            self.assertAlmostEqual(float(pi.sum()), 1.0, places=5)

    def test_past_deadline_still_expands_root_once(self):
        info = {}
        results = run_parallel_determinized_trees(
            self.env, None, self.db, None,
            self.belief.sample_hidden_pools(4), sims=32,
            evaluator=make_stub_evaluator(),
            deadline=time.perf_counter() - 10.0,
            budget_info=info)
        self.assertTrue(info["deadline_hit"])
        self.assertEqual(info["sims_done"], [1, 1, 1, 1])
        for pi, _val in results:  # pi 回退根先驗，不全零
            self.assertAlmostEqual(float(pi.sum()), 1.0, places=5)

    def test_invalid_deadline_ignored_full_sims(self):
        for bad in (None, True, "soon", math.nan, math.inf):
            info = {}
            run_parallel_determinized_trees(
                self.env, None, self.db, None,
                self.belief.sample_hidden_pools(2), sims=6,
                evaluator=make_stub_evaluator(), deadline=bad,
                budget_info=info)
            self.assertFalse(info["deadline_hit"], bad)
            self.assertEqual(info["sims_done"], [6, 6], bad)

    def test_single_tree_deadline(self):
        slow, calls = self._slow(0.01)
        info = {}
        pi, _val = run_single_determinized_tree(
            self.env, None, self.db, None,
            self.belief.sample_hidden_pool(), sims=64,
            evaluator=slow,
            deadline=time.perf_counter() + 0.03,
            budget_info=info)
        self.assertTrue(info["deadline_hit"])
        self.assertTrue(1 <= info["sims_done"][0] < 64)
        self.assertAlmostEqual(float(pi.sum()), 1.0, places=5)

    def test_no_deadline_training_semantics_unchanged(self):
        info = {}
        run_single_determinized_tree(
            self.env, None, self.db, None,
            self.belief.sample_hidden_pool(), sims=10,
            evaluator=make_stub_evaluator(), budget_info=info)
        self.assertEqual(info["sims_done"], [10])
        self.assertFalse(info["deadline_hit"])

    def test_node_count_bounded_by_sims(self):
        info = {}
        run_parallel_determinized_trees(
            self.env, None, self.db, None,
            self.belief.sample_hidden_pools(4), sims=16,
            evaluator=make_stub_evaluator(), budget_info=info)
        # 每樹節點 <= 1 + sims x ACTION_SIZE(246)；實際遠低
        self.assertGreater(info["nodes_created"], 4)
        self.assertLessEqual(info["nodes_created"],
                             4 * (1 + 16 * 246))
        self.assertEqual(MAX_TREE_SIMS, 4096)
        self.assertEqual(MAX_PARALLEL_TREES, 64)

    def test_plan_turn_safe_first_step_bounded(self):
        brain = object.__new__(TacticalBrainV2)
        brain.db, brain.model, brain.device = self.db, None, None
        brain.sims, brain.target_ms = 48, 50.0
        slow, calls = self._slow()
        t0 = time.perf_counter()
        actions, _ = brain.plan_turn_safe(
            synthetic_env(self.db), _StubBelief(self.db),
            num_trees=8, evaluator=slow)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        self.assertTrue(actions)
        self.assertTrue(brain.last_plan_truncated)
        self.assertTrue(brain.last_search_budget["deadline_hit"])
        self.assertLess(calls[0], 48)
        # 修正前同條件 2068ms；容忍共享 CPU 噪聲仍須遠低
        self.assertLess(elapsed_ms, 1000.0)


if __name__ == "__main__":
    unittest.main()
