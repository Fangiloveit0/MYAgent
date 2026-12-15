# -*- coding: utf-8 -*-
"""線CD255 減半捨入查證：WB 官方未查得奇數捨入原文，
維持既有 floor 並鎖定行為（EVOLVE 實體版進位不套用）。"""
import json, os, sys, types, unittest
for _n in ("cv2", "httpx", "imagehash", "keyboard"):
    sys.modules.setdefault(_n, types.ModuleType(_n))
_p = types.ModuleType("pydantic"); _p.BaseModel = object
_p.Field = lambda *a, **k: None
sys.modules.setdefault("pydantic", _p)
sys.path.insert(0, os.path.join(os.path.dirname(__file__),
                                "..", "sv_ai_v2"))
from module_2_simulator import SVHeadlessEnv  # noqa

CARD = {"card_id": 11074110, "name": "人滅三惡‧朗班契",
        "effects_v2": {"branches": [{
            "trigger": "fanfare", "condition_type": "none",
            "actions": [{"action_type": "halve_opp_max_hp",
                         "value": 0}]}]}}


def halve(max_hp, hp, times=1):
    env = SVHeadlessEnv([], [], seed=255)
    env.active = 0
    env.max_hp_leader[1] = max_hp
    env.hp[1] = hp
    for _ in range(times):
        env.execute_compiled_branches(dict(CARD), "fanfare")
    return env.max_hp_leader[1], env.hp[1]


class TestCD255(unittest.TestCase):
    def test_even_and_odd_floor_locked(self):
        # 現行 floor：偶數精確、奇數捨去（未查證，勿誤改進位）
        self.assertEqual(halve(20, 20), (10, 10))
        self.assertEqual(halve(15, 15), (7, 7))
        self.assertEqual(halve(5, 5), (2, 2))

    def test_repeat_and_min_one(self):
        self.assertEqual(halve(20, 20, times=3), (2, 2))
        self.assertEqual(halve(1, 1), (1, 1))
        self.assertEqual(halve(3, 3, times=3), (1, 1))

    def test_hp_below_new_max_unchanged(self):
        self.assertEqual(halve(20, 6), (10, 6))
        self.assertEqual(halve(15, 4), (7, 4))

    def test_only_one_override_uses_halve(self):
        path = os.path.join(os.path.dirname(__file__), "..",
                            "sv_ai_v2", "effect_overrides.json")
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        hits = [e for e in data.get("overrides", data)
                if "halve_opp_max_hp" in json.dumps(e)]
        self.assertEqual(len(hits), 1)
        self.assertIn(11074110, hits[0].get("card_ids", []))


if __name__ == "__main__":
    unittest.main()
