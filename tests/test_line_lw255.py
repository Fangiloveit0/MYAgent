# -*- coding: utf-8 -*-
"""線LW255：停止沙盒無效。

根因：模型模式一批 model_batch*2=128 局 lockstep，
play_model_games_batched 未接 should_stop，整批打完
（每決策含 threat 評估）才在局間看停止旗標，按停止
長時間無效、速度顯示 0。修：批次逐決策檢查，停止時
未完成局不計、已完成局與樣本照回；ladder 傳入旗標
並套用部分結果、停止跳過參數更新；spawn pool 改
async 輪詢可 terminate。
"""
import os
import sys
import time
import types
import unittest

for _n in ("cv2", "httpx", "imagehash", "keyboard",
           "rapidocr_onnxruntime"):
    sys.modules.setdefault(_n, types.ModuleType(_n))
_p = types.ModuleType("pydantic")
_p.BaseModel = object
_p.Field = lambda *a, **k: None
sys.modules.setdefault("pydantic", _p)
sys.path.insert(0, os.path.join(os.path.dirname(__file__),
                                "..", "sv_ai_v2"))
import numpy as np  # noqa: E402
import shared_model as sm  # noqa: E402


def _setup(n_games=8):
    cards = {f"1{i:04d}": {"name": str(i), "cost": 1,
                           "class_id": 1, "type": 4,
                           "atk": 3, "hp": 3}
             for i in range(60)}
    db = types.SimpleNamespace(
        cards=cards,
        card_to_feature_vector=lambda c: np.zeros(24, np.float32))
    deck = [f"1{i % 60:04d}" for i in range(60)]
    matches = [{"deck_ids_a": deck, "deck_ids_b": deck,
                "a_is_first": True, "seed": i + 1}
               for i in range(n_games)]
    return cards, db, matches


class TestLineLW255(unittest.TestCase):
    def setUp(self):
        self._guard = sm.guard_strength
        sm.guard_strength = lambda *a, **k: 0.0

    def tearDown(self):
        sm.guard_strength = self._guard

    def test_stop_mid_batch_returns_promptly_partial(self):
        cards, db, matches = _setup(8)
        calls = [0]

        def evaluator(states):
            calls[0] += 1
            logits = np.zeros((len(states), 246))
            logits[:, 158] = 10
            return logits, np.zeros(len(states))

        t0 = time.time()
        out = sm.play_model_games_batched(
            matches, cards, db, evaluator, batch_size=8,
            collect_training=True, explore=0,
            should_stop=lambda: calls[0] >= 3)
        elapsed = time.time() - t0
        self.assertTrue(out["stopped"])
        self.assertLess(out["completed_games"], 8)
        self.assertEqual(
            out["completed_games"] + out["abandoned_games"], 8)
        self.assertEqual(
            sum(1 for r in out["results"] if r is None),
            out["abandoned_games"])
        # 停止後不再跑完整批決策（全批需上百次呼叫）
        self.assertLess(calls[0], 20)
        self.assertLess(elapsed, 10)

    def test_stop_immediately_no_games(self):
        cards, db, matches = _setup(4)

        def evaluator(states):
            logits = np.zeros((len(states), 246))
            logits[:, 158] = 10
            return logits, np.zeros(len(states))

        out = sm.play_model_games_batched(
            matches, cards, db, evaluator, batch_size=4,
            collect_training=True, explore=0,
            should_stop=lambda: True)
        self.assertTrue(out["stopped"])
        self.assertEqual(out["completed_games"], 0)
        self.assertEqual(out["abandoned_games"], 4)
        self.assertEqual(out["samples"], [])

    def test_no_stop_completes_all(self):
        cards, db, matches = _setup(2)

        def evaluator(states):
            logits = np.zeros((len(states), 246))
            logits[:, 158] = 10
            return logits, np.zeros(len(states))

        out = sm.play_model_games_batched(
            matches, cards, db, evaluator, batch_size=2,
            collect_training=False, explore=0,
            should_stop=lambda: False)
        self.assertFalse(out["stopped"])
        self.assertEqual(out["completed_games"], 2)
        self.assertTrue(all(r is not None
                            for r in out["results"]))

    def test_ladder_wires_should_stop(self):
        # ladder 須把旗標傳入批次、部分結果套用、
        # 停止跳過參數更新、pool 可 terminate
        path = os.path.join(os.path.dirname(__file__), "..",
                            "sv_ai_v2", "ladder_sandbox.py")
        src = open(path, encoding="utf-8").read()
        self.assertIn("should_stop=should_stop", src)
        self.assertIn('played_batch.get("stopped")', src)
        self.assertIn("跳過本輪參數更新", src)
        self.assertIn("apply_async", src)
        self.assertIn("pool.terminate()", src)


if __name__ == "__main__":
    unittest.main()
