# -*- coding: utf-8 -*-
"""線B23 模型評估二輪：配對混淆/整局播種/壞值防護。"""
import os, random, sys, types, unittest
for _n in ("cv2", "httpx", "imagehash", "keyboard"):
    sys.modules.setdefault(_n, types.ModuleType(_n))
_p = types.ModuleType("pydantic"); _p.BaseModel = object
_p.Field = lambda *a, **k: None; sys.modules.setdefault("pydantic", _p)
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "sv_ai_v2"))
import numpy as np  # noqa: E402
import train_eval as te  # noqa: E402


class _DoneEnv:
    seen = []
    def __init__(self, deck_first, deck_second):
        _DoneEnv.seen.append((deck_first[0], deck_second[0]))
        self.done = True; self.winner = 0; self.active = 0
    def step(self, action):
        return True


class _RandomWinnerEnv:
    def __init__(self, deck_first, deck_second):
        self.done = False; self.winner = None; self.active = 0
    def step(self, action):
        self.done = True
        self.winner = 0 if random.random() < 0.5 else 1
        return True


class _StepEnv:
    def __init__(self, deck_first, deck_second):
        self.done = False; self.winner = None; self.active = 0
        self.n = 0
    def step(self, action):
        self.n += 1
        if self.n >= 2:
            self.done = True; self.winner = 0
        self.active = 1 - self.active
        return True


class _MaskEnv:
    def get_legal_mask(self):
        m = [0] * 246; m[0] = m[158] = 1; return m
    def encode_structured_state(self, db):
        return None


class TestB23(unittest.TestCase):
    def setUp(self):
        self.orig = te.SVHeadlessEnv

    def tearDown(self):
        te.SVHeadlessEnv = self.orig

    def test_legacy_pairing_mirrored_not_seat_confounded(self):
        # 14 套舊版先手永遠偶數索引牌組；鏡像輪替每配對
        # 連打兩局交換座位，先手牌組涵蓋奇偶。
        _DoneEnv.seen = []
        te.SVHeadlessEnv = _DoneEnv
        te.evaluate_policies([[i] for i in range(14)],
                             lambda e, p: 158, lambda e, p: 158,
                             games=28, seed=1)
        seen = _DoneEnv.seen
        self.assertEqual(seen[:4], [(0, 1), (1, 0), (1, 2), (2, 1)])
        self.assertTrue(any(a % 2 == 1 for a, _ in seen))
        for i in range(0, 28, 2):
            self.assertEqual(seen[i], seen[i + 1][::-1])

    def test_seed_reproducible_whole_game_and_no_pollution(self):
        te.SVHeadlessEnv = _RandomWinnerEnv
        results = []
        for trial in range(3):
            random.seed(1000 + trial)
            results.append(te.evaluate_policies(
                [[0], [1]], lambda e, p: 158, lambda e, p: 158,
                games=10, seed=42))
        self.assertEqual(results[0], results[1])
        self.assertEqual(results[1], results[2])
        # 不污染呼叫端全域 random 序列
        random.seed(7)
        expected = [random.random() for _ in range(3)]
        random.seed(7)
        te.evaluate_policies([[0], [1]], lambda e, p: 158,
                             lambda e, p: 158, games=4, seed=42)
        self.assertEqual([random.random() for _ in range(3)], expected)

    def test_bad_policy_action_and_params_no_crash(self):
        te.SVHeadlessEnv = _StepEnv
        for bad in (None, float("nan"), "158", True, 10 ** 9, -5):
            r = te.evaluate_policies([[0], [1]],
                                     lambda e, p, b=bad: b,
                                     lambda e, p: 158,
                                     games=1, seed=1)
            self.assertEqual(r["games"], 1)
            self.assertEqual(r["a_illegal"], 1, bad)
        r = te.evaluate_policies([[0], [1], [2], [3]],
                                 lambda e, p: 158, lambda e, p: 158,
                                 games=2, seed=1,
                                 pair_offset=float("nan"),
                                 user_deck_index="x")
        self.assertEqual(r["games"], 2)

    def test_sampled_tiny_temperature_and_empty_evaluator(self):
        ev = lambda st: ([np.array([10.0] + [0] * 245)], [0])
        for temp in (1e-300, 1e-320, 5e-324):
            pol = te.make_sampled_policy(
                ev, None, temperature=temp, rng=random.Random(1))
            self.assertEqual(pol(_MaskEnv(), 0), 0)
        for make in (te.make_greedy_policy, te.make_sampled_policy):
            with self.assertRaises(ValueError):
                make(lambda st: ([], []), None)(_MaskEnv(), 0)

    def test_regression_inconsistent_record_unknown(self):
        # 120 局 0 勝卻 winrate 0.9：損壞紀錄不可判 pass
        self.assertEqual(te.regression_decision(
            {"games": 120, "wins": 0, "losses": 120, "draws": 0,
             "winrate": 0.9}), "unknown")
        self.assertEqual(te.regression_decision("x"), "unknown")
        self.assertEqual(te.regression_decision(
            {"games": 120.5, "winrate": 0.5}), "unknown")
        self.assertEqual(te.regression_decision(
            {"games": True, "winrate": 0.5}), "unknown")
        # 一致紀錄照常判定
        self.assertEqual(te.regression_decision(
            {"games": 120, "wins": 51, "losses": 69, "draws": 0,
             "winrate": 0.425}), "regression")
        s = te.format_eval_summary(
            {"games": 10, "wins": 99, "losses": -1, "draws": 0,
             "winrate": 1.5}, None, False)
        self.assertIn("未評估", s)
        merged = te.merge_eval_results(
            {"wins": 2.9, "losses": True, "draws": 1}, "junk")
        self.assertEqual((merged["games"], merged["wins"]), (1, 0))


if __name__ == "__main__":
    unittest.main()
