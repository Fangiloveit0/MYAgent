# -*- coding: utf-8 -*-
"""線F24 模型評估三輪：貪婪非法 argmax/OC 大局數溢位/
append 非有限 JSON/壞 decks 與診斷計數。"""
import json, os, random, sys, tempfile, types, unittest
for _n in ("cv2", "httpx", "imagehash", "keyboard"):
    sys.modules.setdefault(_n, types.ModuleType(_n))
_p = types.ModuleType("pydantic"); _p.BaseModel = object
_p.Field = lambda *a, **k: None; sys.modules.setdefault("pydantic", _p)
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "sv_ai_v2"))
import numpy as np  # noqa: E402
import train_eval as te  # noqa: E402


class _MaskEnv:
    def __init__(self, legal):
        self._legal = legal
    def get_legal_mask(self):
        m = [0] * 246
        for a in self._legal:
            m[a] = 1
        return m
    def encode_structured_state(self, db):
        return None


class TestF24(unittest.TestCase):
    def setUp(self):
        self.orig = te.SVHeadlessEnv

    def tearDown(self):
        te.SVHeadlessEnv = self.orig

    def test_greedy_extreme_logits_stays_legal(self):
        # 合法 logits 全 -inf/NaN/極負：舊版全域 argmax 回 0 非法
        for vals in ([float("-inf")] * 246, [float("nan")] * 246,
                     [-1e30] * 246, [-1e18] * 246):
            pol = te.make_greedy_policy(
                lambda st, v=vals: ([np.array(v)], [0]), None)
            self.assertEqual(pol(_MaskEnv([158]), 0), 158)
            self.assertIn(pol(_MaskEnv([5, 158]), 0), (5, 158))
        # 正常 logits 仍取合法最大值
        logits = np.zeros(246); logits[0] = 99; logits[158] = 1
        pol = te.make_greedy_policy(lambda st: ([logits], [0]), None)
        self.assertEqual(pol(_MaskEnv([5, 158]), 0), 158)
        # evaluator 回傳格式損壞明示 ValueError
        for ev in (lambda st: None, lambda st: ([np.zeros(246)],)):
            with self.assertRaises(ValueError):
                te.make_greedy_policy(ev, None)(_MaskEnv([158]), 0)

    def test_random_policy_bad_mask_and_bad_decks(self):
        class _M:
            def __init__(self, m): self.m = m
            def get_legal_mask(self): return self.m
        pol = te.make_random_policy(random.Random(1))
        for m in ([0] * 10, None, 246, ["x"] * 246):
            self.assertEqual(pol(_M(m), 0), 158)
        # decks 元素非序列：不評估、不崩潰、不捏造勝率
        for decks in ([None, None], [5, 5], ["ab", "cd"]):
            r = te.evaluate_policies(decks, lambda e, p: 158,
                                     lambda e, p: 158, games=2, seed=1)
            self.assertEqual(r["games"], 0)
            self.assertIsNone(r["winrate"])

    def test_illegal_end_turn_and_bool_winner(self):
        class _Illegal158:
            def __init__(self, a, b):
                self.done = False; self.winner = None
                self.active = 0; self.n = 0
            def step(self, action):
                self.n += 1
                if self.n == 1:
                    return False
                self.done = True; self.winner = 0
                return True
        te.SVHeadlessEnv = _Illegal158
        r = te.evaluate_policies([[0], [1]], lambda e, p: 158,
                                 lambda e, p: 158, games=1, seed=1)
        self.assertEqual((r["a_illegal"], r["a_end_turns"]), (1, 0))

        class _BoolWinner:
            def __init__(self, a, b):
                self.done = True; self.winner = True; self.active = 0
            def step(self, action):
                return True
        te.SVHeadlessEnv = _BoolWinner
        r = te.evaluate_policies([[0], [1]], lambda e, p: 158,
                                 lambda e, p: 158, games=2, seed=1)
        self.assertEqual((r["wins"], r["losses"], r["draws"]), (0, 0, 2))

    def test_oc_large_games_no_overflow_and_strict_counts(self):
        # 舊版 n=1000 即 OverflowError（comb 轉 float）
        r = te.regression_test_operating_characteristics(
            0.5, 1000, 0.45, 4000, 0.43)
        self.assertTrue(0.0 <= r["regression_prob"] <= 1.0)
        self.assertTrue(0.0 <= r["extension_prob"] <= 1.0)
        self.assertTrue(1000 <= r["expected_games"] <= 4000)
        # 預設校準數字不變
        r = te.regression_test_operating_characteristics(0.5)
        self.assertAlmostEqual(r["expected_games"], 56.3, places=1)
        # bool/小數局數退預設，不截斷成 1/30
        for bad in (True, 30.9, "30"):
            r = te.regression_test_operating_characteristics(
                0.5, bad, 0.45, 120, 0.43)
            self.assertAlmostEqual(r["expected_games"], 56.3, places=1)
        # p 邊界
        self.assertEqual(te._binom_pmf(10, 0, 0.0), 1.0)
        self.assertEqual(te._binom_pmf(10, 10, 1.0), 1.0)
        self.assertAlmostEqual(te._binom_cdf(10, 10, 0.3), 1.0)

    def test_append_nonfinite_becomes_null_valid_json(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "train_eval.jsonl")
            te.append_train_eval(
                {"episodes": 10, "loss": float("nan"),
                 "vs_old": {"winrate": float("inf")},
                 "tags": (1, float("-inf"))}, path)
            line = open(path, encoding="utf-8").read().strip()
            self.assertNotIn("NaN", line)
            self.assertNotIn("Infinity", line)
            rec = json.loads(line)
            self.assertIsNone(rec["loss"])
            self.assertIsNone(rec["vs_old"]["winrate"])
            self.assertEqual(rec["tags"], [1, None])

    def test_format_winrate_only_record(self):
        s = te.format_eval_summary({"games": 30, "winrate": 0.5},
                                   None, False)
        self.assertIn("勝率50.0%（30局）", s)
        self.assertNotIn("未評估 |", s.split("|")[0])


if __name__ == "__main__":
    unittest.main()
