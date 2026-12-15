# -*- coding: utf-8 -*-
"""線D16：奪取/控制權稽核。"""
import os, sys, types, unittest
for _n in ("cv2", "httpx", "imagehash", "keyboard"):
    sys.modules.setdefault(_n, types.ModuleType(_n))
_p = types.ModuleType("pydantic"); _p.BaseModel = object
_p.Field = lambda *a, **k: None; sys.modules.setdefault("pydantic", _p)
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "sv_ai_v2"))
from module_2_simulator import SVHeadlessEnv, Follower  # noqa
from compile_effects_llm import compile_card_rule_based  # noqa

def _compile(t):
    return compile_card_rule_based(
        {"name": "x", "type": "follower", "cost": 3,
         "skill_text": "【入場曲】" + t})

class TestD16(unittest.TestCase):
    def test_random_and_multi_steal_compile(self):
        r = _compile("隨機奪取1個敵方從者的操控權。")
        a = r["branches"][0]["actions"][0]
        self.assertEqual(a["target"], "random_opp_follower")
        r = _compile("奪取2個敵方從者的操控權。")
        a = r["branches"][0]["actions"][0]
        self.assertEqual(a["target_count"], 2)
        self.assertFalse(r["needs_llm"])

    def test_temporary_steal_needs_llm_not_permanent(self):
        # 線AD254：sim 已有歸還機制，改編 duration 暫奪
        r = _compile("直到回合結束為止，奪取1個敵方從者的操控權。")
        self.assertFalse(r["needs_llm"])
        a = r["branches"][0]["actions"][0]
        self.assertEqual(a["action_type"], "steal_follower")
        self.assertEqual(a["duration"], "until_end_of_turn")

    def test_steal_clears_granted_branches(self):
        e = SVHeadlessEnv([], [], seed=16)
        e.hands = [[], []]; e.decks = [[], []]; e.active = 0
        e.cur_pp = [10, 10]; e.max_pp = [10, 10]; e.hp = [20, 20]
        f = Follower({"name": "敵", "type": "follower", "cost": 2,
                      "atk": 2, "hp": 2, "keywords": [],
                      "effects_v2": {"branches": []}},
                     summon_sick=False)
        f.granted_branches = [{"trigger": "last_words", "actions": [
            {"action_type": "draw", "value": 1}]}]
        e.boards = [[], [f]]
        e.execute_compiled_branches(
            {"name": "x", "effects_v2": {"branches": [{
                "trigger": "fanfare", "actions": [{
                    "action_type": "steal_follower",
                    "target": "chosen_opp_follower"}]}]}},
            trigger="fanfare", owner=0, chosen_opp=0)
        self.assertEqual(e.boards[0], [f])
        self.assertEqual(f.granted_branches, [])

if __name__ == "__main__":
    unittest.main()
