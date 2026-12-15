# -*- coding: utf-8 -*-
"""線F30 模型評估五輪：壞 rng 合法動作/active 與 winner
嚴格整數/merge 診斷一致性/append 巨整數/np.bool_ 警告/
OC 局數上限。"""
import json, os, sys, tempfile, types, unittest
for _n in ("cv2", "httpx", "imagehash", "keyboard"):
    sys.modules.setdefault(_n, types.ModuleType(_n))
_p = types.ModuleType("pydantic"); _p.BaseModel = object
_p.Field = lambda *a, **k: None; sys.modules.setdefault("pydantic", _p)
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "sv_ai_v2"))
import numpy as np  # noqa: E402
import train_eval as te  # noqa: E402


class _MaskEnv:
    def __init__(self, legal=(5, 158)):
        self._legal = legal
    def get_legal_mask(self):
        m = [0] * 246
        for a in self._legal:
            m[a] = 1
        return m
    def encode_structured_state(self, db):
        return None


class TestF30(unittest.TestCase):
    def setUp(self):
        self.orig = te.SVHeadlessEnv

    def tearDown(self):
        te.SVHeadlessEnv = self.orig

    def test_bad_rng_returns_legal(self):
        ev = lambda st: ([np.zeros(246)], [0])  # noqa: E731
        class _Illegal:
            def choice(self, pop):
                return 999
            def choices(self, pop, weights=None):
                return [999]
        class _Empty:
            def choice(self, pop):
                raise RuntimeError("boom")
            def choices(self, pop, weights=None):
                return []
        for rng in (_Illegal(), _Empty()):
            self.assertEqual(te.make_random_policy(rng)(_MaskEnv(), 0), 158)
            # 採樣退貪婪：同分取首個合法動作 5
            self.assertEqual(
                te.make_sampled_policy(ev, None, rng=rng)(_MaskEnv(), 0), 5)
        # 158 不合法時退首個合法動作，不回非法 158
        self.assertEqual(
            te.make_random_policy(_Illegal())(_MaskEnv((7,)), 0), 7)

    def test_active_and_winner_strict_int(self):
        class _NpWinner:
            def __init__(self, a, b):
                self.done = True; self.winner = np.int64(0); self.active = 0
            def step(self, action):
                return True
        te.SVHeadlessEnv = _NpWinner
        r = te.evaluate_policies([[0]], lambda e, p: 158,
                                 lambda e, p: 158, games=2, seed=1)
        # np.int64 winner 原誤記和局灌水勝率 0.5
        self.assertEqual((r["wins"], r["losses"], r["draws"]), (1, 1, 0))
        class _BadActive:
            def __init__(self, a, b):
                self.done = False; self.winner = None; self.active = 2
            def step(self, action):
                return True
        te.SVHeadlessEnv = _BadActive
        # active 越界原 IndexError 崩潰整批；損壞局記和局
        r = te.evaluate_policies([[0]], lambda e, p: 158,
                                 lambda e, p: 158, games=1, seed=1)
        self.assertEqual((r["games"], r["draws"]), (1, 1))

    def test_merge_diagnostics_consistency(self):
        merged = te.merge_eval_results(
            {"games": 1, "wins": 1, "losses": 0, "draws": 0,
             "winrate": 1.0, "a_actions": 1, "a_end_turns": 99,
             "a_illegal": 99},
            {"games": 1, "wins": 0, "losses": 1, "draws": 0,
             "winrate": 0.0, "a_actions": 10, "a_end_turns": 3,
             "a_illegal": 1})
        # 矛盾段診斷歸零，一致段照常併入，勝敗保留
        self.assertEqual((merged["games"], merged["wins"]), (2, 1))
        self.assertEqual((merged["a_actions"], merged["a_end_turns"],
                          merged["a_illegal"]), (10, 3, 1))

    def test_append_huge_int_and_np_bool_warning(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "train_eval.jsonl")
            te.append_train_eval(
                {"big": 10 ** 5000, "ok": 3,
                 "nested": {10 ** 5000: 1}}, path)
            with open(path, encoding="utf-8") as fh:
                rec = json.loads(fh.read())
            self.assertIsNone(rec["big"])
            self.assertEqual(rec["ok"], 3)
            self.assertEqual(rec["nested"], {"null": 1})
        s = te.format_eval_summary(
            {"games": 120, "wins": 0, "losses": 120, "draws": 0,
             "winrate": 0.0}, None, np.bool_(True))
        self.assertIn("警告", s)

    def test_oc_games_cap(self):
        with self.assertRaises(ValueError):
            te.regression_test_operating_characteristics(
                0.5, stage1_games=100_001, final_games=100_002)
        # 預設校準數字不變
        r = te.regression_test_operating_characteristics(0.5)
        self.assertAlmostEqual(r["expected_games"], 56.3, places=1)


if __name__ == "__main__":
    unittest.main()
