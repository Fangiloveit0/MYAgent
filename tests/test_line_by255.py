# -*- coding: utf-8 -*-
"""線BY255 value_divisor/除法型覆寫稽核。

base 0ed7843 無 value_divisor 欄位（BT255 引入中）；除法型
效果僅 halve_opp_max_hp 一筆覆寫（11074110 人滅三惡‧朗班契）。
稽核發現 compile「一半/二分之一/半數」未擋，靜默以全額
value_source 執行（2倍高估）；修為標 needs_llm 不臆測捨入。
"""
import json
import os
import sys
import types
import unittest

for _n in ("cv2", "httpx", "imagehash", "keyboard"):
    sys.modules.setdefault(_n, types.ModuleType(_n))
_p = types.ModuleType("pydantic")
_p.BaseModel = object
_p.Field = lambda *a, **k: None
sys.modules.setdefault("pydantic", _p)
sys.path.insert(0, os.path.join(os.path.dirname(__file__),
                                "..", "sv_ai_v2"))
import compile_effects_llm as C  # noqa
from module_2_simulator import SVHeadlessEnv  # noqa


def acts(text):
    r = C.compile_with_local_heuristic(text)
    return r, [a for b in r.get("branches", [])
               for a in b.get("actions", [])]


class TestHalfNotSilentFull(unittest.TestCase):
    def test_half_variants_needs_llm_no_full_act(self):
        for text in (
                "入場曲：對敵方主戰者造成等同於自己手牌張數"
                "一半的傷害。",
                "入場曲：對敵方主戰者造成等同於自己手牌張數"
                "二分之一的傷害。",
                "入場曲：對敵方主戰者造成等同於自己手牌張數"
                "半數的傷害。",
                "謝幕曲：對敵方主戰者造成等同於自己手牌張數"
                "一半的傷害。",
                "入場曲：抽等同於自己手牌張數一半的牌。",
                "入場曲：使自己的1個從者獲得+X/+X。"
                "X為自己手牌張數的一半。"):
            r, a = acts(text)
            self.assertTrue(r["needs_llm"], text)
            self.assertFalse(
                [x for x in a if x.get("value_source")], text)

    def test_divide_and_full_regression(self):
        # 除以原已標 needs_llm；全額等同不回退
        r, a = acts("入場曲：對敵方主戰者造成等同於自己手牌"
                    "張數除以2的傷害。")
        self.assertTrue(r["needs_llm"])
        r, a = acts("入場曲：對敵方主戰者造成等同於自己手牌"
                    "張數的傷害。")
        self.assertFalse(r["needs_llm"])
        self.assertEqual(a[0].get("value_source"), "my_hand_count")


class TestHalveOverride(unittest.TestCase):
    def _env(self):
        e = SVHeadlessEnv([], [], seed=10)
        e.hands = [[], []]
        e.boards = [[], []]
        e.decks = [[], []]
        e.hp = [20, 20]
        e.max_hp_leader = [20, 20]
        return e

    def _halve(self, e):
        e.execute_compiled_branches(
            {"name": "x", "effects_v2": {"branches": [{
                "trigger": "fanfare", "actions": [{
                    "action_type": "halve_opp_max_hp",
                    "value": 0}]}]}},
            trigger="fanfare", owner=0)

    def test_halve_floor_clamp_repeat(self):
        e = self._env()
        self._halve(e)
        self.assertEqual((e.hp[1], e.max_hp_leader[1]), (10, 10))
        e.hp[1] = e.max_hp_leader[1] = 15
        self._halve(e)
        # 現行 floor（15//2=7）；官方捨入未查證，僅鎖現行
        self.assertEqual((e.hp[1], e.max_hp_leader[1]), (7, 7))
        e.hp[1] = 3
        e.max_hp_leader[1] = 1
        self._halve(e)
        self.assertEqual((e.hp[1], e.max_hp_leader[1]), (1, 1))

    def test_only_halve_override_entry_valid(self):
        path = os.path.join(os.path.dirname(__file__), "..",
                            "sv_ai_v2", "effect_overrides.json")
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        hits = [e for e in data["overrides"]
                if "halve_opp_max_hp" in json.dumps(e)]
        self.assertEqual(len(hits), 1)
        self.assertEqual(hits[0]["card_ids"], [11074110])
        self.assertTrue(C.validate_override_effects(
            hits[0]["effects"], label="by255"))


if __name__ == "__main__":
    unittest.main()
