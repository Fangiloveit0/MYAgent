# -*- coding: utf-8 -*-
"""模型線C2：validation 勝率統計/對手池稽核。"""
import math, os, sys, types, unittest
for _n in ("cv2", "httpx", "imagehash", "keyboard"):
    sys.modules.setdefault(_n, types.ModuleType(_n))
_p = types.ModuleType("pydantic"); _p.BaseModel = object
_p.Field = lambda *a, **k: None; sys.modules.setdefault("pydantic", _p)
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "sv_ai_v2"))
import numpy as np  # noqa: E402
import train_eval as te  # noqa: E402
from anti_overfit import (EarlyStopper, holdout_opponent_indices,  # noqa: E402
                          opponent_diversity, summarize_validation)
from curriculum import pfsp_deck_weights, validation_match_plan  # noqa: E402


class TestModelC2(unittest.TestCase):
    def test_pair_offset_continues_seat_and_legacy_pairs(self):
        seen = []
        orig = te.SVHeadlessEnv

        class FakeEnv:
            def __init__(self, deck_first, deck_second, seed=None):
                seen.append((deck_first[0], deck_second[0]))
                self.done = True; self.winner = 0; self.active = 0
            def step(self, action):
                return True

        decks = [[i] for i in range(4)]
        te.SVHeadlessEnv = FakeEnv
        try:
            te.evaluate_policies(decks, lambda e, p: 158,
                                 lambda e, p: 158, games=3, seed=1)
            te.evaluate_policies(decks, lambda e, p: 158,
                                 lambda e, p: 158, games=3, seed=2,
                                 pair_offset=3)
        finally:
            te.SVHeadlessEnv = orig
        # 累計序號 0..5 連續：座位交替不重啟；線B23 鏡像
        # 輪替同配對連打兩局交換座位（舊版先手永遠偶數牌組）
        self.assertEqual(seen, [(0, 1), (1, 0), (1, 2),
                                (2, 1), (2, 3), (3, 2)])

    def test_nan_winrate_not_pass_and_merge_clamps(self):
        self.assertEqual(te.regression_decision(
            {"games": 120, "winrate": float("nan")}), "unknown")
        self.assertEqual(te.regression_decision(
            {"games": 120, "winrate": 1.5}), "unknown")
        merged = te.merge_eval_results(
            {"wins": -1, "losses": 2, "draws": 0})
        self.assertEqual((merged["games"], merged["winrate"]), (2, 0.0))

    def test_logits_dimension_mismatch_clear_error(self):
        class FakeEnv:
            def get_legal_mask(self):
                m = np.zeros(246); m[158] = 1; return m
            def encode_structured_state(self, db):
                return None
        for make in (te.make_greedy_policy, te.make_sampled_policy):
            pol = make(lambda s: (np.zeros((1, 160)), np.zeros(1)),
                       db=None)
            with self.assertRaises(ValueError):
                pol(FakeEnv(), 0)

    def test_holdout_fraction_clamped_and_pfsp_finite(self):
        hold = holdout_opponent_indices(14, fraction=float("inf"))
        self.assertTrue(0 < len(hold) <= 7)
        self.assertLessEqual(
            len(holdout_opponent_indices(14, fraction=2)), 7)
        w = pfsp_deck_weights([
            {"origin": "representative", "cr": float("nan"),
             "winrate": float("nan")},
            {"origin": "user_imported", "cr": float("inf"),
             "winrate": 0.5}])
        self.assertTrue(all(math.isfinite(x) for x in w))
        self.assertAlmostEqual(sum(w), 1.0)

    def test_validation_stats_robust_and_plan_140(self):
        detail = summarize_validation([
            {"result": 1, "current_is_first": True, "steps": "x"},
            {"result": 0, "current_is_first": False, "steps": 10}])
        self.assertEqual(detail["avg_steps"], 10.0)
        self.assertEqual(opponent_diversity(
            [float("nan"), 2])["total_games"], 2)
        stopper = EarlyStopper()
        self.assertFalse(stopper.update(1, float("inf"))["is_best"])
        self.assertEqual(len(validation_match_plan(
            [f"m{i}" for i in range(14)])), 140)


if __name__ == "__main__":
    unittest.main()
