# -*- coding: utf-8 -*-
"""線LZ255：沙盒跑了沒局數。

根因：主流專用140名每輪420局，模型批次128併發、首批
256局；每決策 threat_assessment 算兩次（Φ前/後），
opponent_lethal_probability 曲線6回合各枚舉（閘門4000
向量），synthetic實測 threat平均48ms佔批次97%、約
3.5秒/局，首批十餘分鐘；進度只逐輪回報，UI恆0局/速度0，
使用者停止後半輪0局保存（Nai截圖）。

修：枚舉閘門4000->128（大規模走DP近似）、Φ快取同方
連續決策重用（逐值等價）、批次內即時進度回報至UI。
"""
import os
import sys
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


def _setup(n_games=4):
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


class TestLineLZ255(unittest.TestCase):
    def setUp(self):
        self._guard = sm.guard_strength
        sm.guard_strength = lambda *a, **k: 0.0

    def tearDown(self):
        sm.guard_strength = self._guard

    def test_progress_callback_reports_in_batch(self):
        cards, db, matches = _setup(4)
        prog = []

        def evaluator(states):
            logits = np.zeros((len(states), 246))
            logits[:, 158] = 10
            return logits, np.zeros(len(states))

        out = sm.play_model_games_batched(
            matches, cards, db, evaluator, batch_size=4,
            collect_training=True, explore=0,
            progress_callback=prog.append)
        self.assertEqual(out["completed_games"], 4)
        self.assertTrue(prog)
        self.assertEqual(prog[-1]["completed_games"], 4)
        self.assertEqual(prog[-1]["total_games"], 4)
        self.assertGreater(prog[-1]["decisions"], 0)

    def test_progress_callback_error_does_not_break(self):
        cards, db, matches = _setup(2)

        def evaluator(states):
            logits = np.zeros((len(states), 246))
            logits[:, 158] = 10
            return logits, np.zeros(len(states))

        def bad(info):
            raise RuntimeError("boom")

        out = sm.play_model_games_batched(
            matches, cards, db, evaluator, batch_size=2,
            collect_training=False, explore=0,
            progress_callback=bad)
        self.assertEqual(out["completed_games"], 2)

    def test_enumeration_gate_and_phi_cache_wired(self):
        root = os.path.join(os.path.dirname(__file__), "..",
                            "sv_ai_v2")
        om = open(os.path.join(root, "opponent_model.py"),
                  encoding="utf-8").read()
        self.assertIn("_vectors > 32", om)  # 線MA255 再降閘門
        self.assertNotIn("_vectors > 4000", om)
        src = open(os.path.join(root, "shared_model.py"),
                   encoding="utf-8").read()
        self.assertIn("phi_cache", src)
        ladder = open(os.path.join(root, "ladder_sandbox.py"),
                      encoding="utf-8").read()
        self.assertIn("report_in_progress", ladder)
        self.assertIn("_batch_progress", ladder)
        ui = open(os.path.join(root, "control_panel.py"),
                  encoding="utf-8").read()
        self.assertIn('info.get("phase") == "in_progress"', ui)


if __name__ == "__main__":
    unittest.main()
