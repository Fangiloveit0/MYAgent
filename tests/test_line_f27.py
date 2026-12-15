# -*- coding: utf-8 -*-
"""線F27 模型評估四輪：merge 不一致片段/嚴格數字型別/
append numpy 型別/decks generator/複數 logits。"""
import json, os, random, sys, tempfile, types, unittest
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


class TestF27(unittest.TestCase):
    def setUp(self):
        self.orig = te.SVHeadlessEnv

    def tearDown(self):
        te.SVHeadlessEnv = self.orig

    def test_merge_inconsistent_segment_not_salvaged(self):
        # games=0 卻 wins=10：舊版併入捏造 130 局
        merged = te.merge_eval_results(
            {"games": 120, "wins": 0, "losses": 120, "draws": 0,
             "winrate": 0.0},
            {"games": 0, "wins": 10, "losses": 0, "draws": 0,
             "winrate": None})
        self.assertEqual((merged["games"], merged["wins"]), (120, 0))
        self.assertEqual(te.regression_decision(merged), "regression")
        # 只有 games+部分計數：舊版捏造 15 局 100% 勝率
        merged = te.merge_eval_results({"games": 30, "wins": 15,
                                        "winrate": 0.5})
        self.assertEqual(merged["games"], 0)
        self.assertIsNone(merged["winrate"])
        # winrate 與計數矛盾的片段整段略過
        merged = te.merge_eval_results(
            {"games": 30, "wins": 0, "losses": 30, "draws": 0,
             "winrate": 0.9})
        self.assertEqual(merged["games"], 0)
        # 一致片段照常合併；無 games/winrate 的舊片段維持
        # 逐計數 salvage（既有約定）
        merged = te.merge_eval_results(
            {"games": 30, "wins": 15, "losses": 15, "draws": 0,
             "winrate": 0.5},
            {"wins": 1, "losses": 1, "draws": 0})
        self.assertEqual((merged["games"], merged["wins"]), (32, 16))

    def test_strict_numeric_types(self):
        # 字串勝率原可判退步；字串溫度原被採樣採信
        self.assertEqual(te.regression_decision(
            {"games": 120, "winrate": "0.1"}), "unknown")
        ev = lambda st: ([np.zeros(246)], [0])  # noqa: E731
        # 字串/bool 溫度退貪婪（合法子集 argmax 同分取首個=5）
        for temp in ("0.7", True):
            pol = te.make_sampled_policy(
                ev, None, temperature=temp, rng=random.Random(3))
            self.assertEqual(pol(_MaskEnv(), 0), 5)
        # OC 字串機率退預設，不靜默改校準
        r = te.regression_test_operating_characteristics("0.1")
        self.assertEqual(r["true_winrate"], 0.5)
        # format regression 字串 "false" 原印退步警告
        s = te.format_eval_summary({"games": 30, "winrate": 0.5},
                                   None, "false")
        self.assertNotIn("警告", s)
        # games 小數/字串不截斷採信
        class _Done:
            def __init__(self, a, b):
                self.done = True; self.winner = 0; self.active = 0
            def step(self, action):
                return True
        te.SVHeadlessEnv = _Done
        for bad in (2.9, "2"):
            r = te.evaluate_policies([[0]], lambda e, p: 158,
                                     lambda e, p: 158, games=bad,
                                     seed=1)
            self.assertEqual(r["games"], 0)

    def test_append_numpy_and_cycle(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "train_eval.jsonl")
            circ = {"episodes": np.int64(10)}
            circ["self"] = circ
            te.append_train_eval(
                {"episodes": np.int64(10), "flag": np.bool_(True),
                 "loss": np.float32(0.5),
                 "curve": np.array([1.0, float("nan")]),
                 "circ": circ, "blob": b"x",
                 "badkey": {float("nan"): 1}}, path)
            with open(path, encoding="utf-8") as fh:
                rec = json.loads(fh.read())
            self.assertEqual(rec["episodes"], 10)
            self.assertIs(rec["flag"], True)
            self.assertAlmostEqual(rec["loss"], 0.5)
            self.assertEqual(rec["curve"], [1.0, None])
            self.assertIsNone(rec["circ"]["self"])
            self.assertIsNone(rec["blob"])
            self.assertEqual(rec["badkey"], {"nan": 1})

    def test_decks_generator_materialized(self):
        seen = []
        class _Fake:
            def __init__(self, a, b):
                seen.append((len(a), len(b)))
                self.done = True; self.winner = 0; self.active = 0
            def step(self, action):
                return True
        te.SVHeadlessEnv = _Fake
        def deck():
            yield {"x": 1}
        # decks 本身與內層牌組皆 generator：舊版 len() 崩潰/
        # 第二局起牌組被吃空
        r = te.evaluate_policies(
            (d for d in [deck(), deck()]), lambda e, p: 158,
            lambda e, p: 158, games=4, seed=1)
        self.assertEqual(r["games"], 4)
        self.assertEqual(seen, [(1, 1)] * 4)

    def test_complex_and_string_logits_rejected(self):
        ev = lambda st: ([np.zeros(246)], [0])  # noqa: E731
        class _ComplexMask(_MaskEnv):
            def get_legal_mask(self):
                return [1j] * 246
        # 複數 mask 原 TypeError 崩潰；明示 ValueError
        with self.assertRaises(ValueError):
            te.make_greedy_policy(ev, None)(_ComplexMask(), 0)
        # 複數 logits 原靜默丟虛部；字串 logits 原轉 float 採信
        for logits in ([1j] * 246, ["1"] * 246):
            with self.assertRaises(ValueError):
                te.make_greedy_policy(
                    lambda st, v=logits: ([v], [0]), None)(
                        _MaskEnv(), 0)
        # 壞 rng 建構時明示，不等評估中途崩潰
        with self.assertRaises(TypeError):
            te.make_random_policy(object())
        with self.assertRaises(TypeError):
            te.make_sampled_policy(ev, None, rng=object())


if __name__ == "__main__":
    unittest.main()
