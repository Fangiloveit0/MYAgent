# -*- coding: utf-8 -*-
"""線C21：compile 複製句式二輪。"""
import os, sys, types, unittest
for _n in ("cv2", "httpx", "imagehash", "keyboard"):
    sys.modules.setdefault(_n, types.ModuleType(_n))
_p = types.ModuleType("pydantic"); _p.BaseModel = object
_p.Field = lambda *a, **k: None; sys.modules.setdefault("pydantic", _p)
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "sv_ai_v2"))
from compile_effects_llm import compile_with_local_heuristic as C  # noqa
from module_2_simulator import SVHeadlessEnv, Follower  # noqa


def _acts(text):
    r = C(text)
    return r, [a for b in r.get("branches", [])
               for a in b.get("actions", [])]


class TestC21(unittest.TestCase):
    def test_no_duplicate_copy_to_hand(self):
        r, acts = _acts("入場曲 將此卡的複製加入手牌。")
        self.assertFalse(r["needs_llm"])
        self.assertEqual([a["action_type"] for a in acts], ["copy_to_hand"])
        r, acts = _acts("入場曲 將1張自己的從者的複製加入手牌。")
        self.assertEqual([a["action_type"] for a in acts], ["copy_to_hand"])
        self.assertEqual(acts[0]["target"], "chosen_my_follower")

    def test_count_and_random(self):
        _, acts = _acts("入場曲 召喚2個與此從者相同能力的複製。")
        self.assertEqual((acts[0]["value"], acts[0]["target"]), (2, "self"))
        _, acts = _acts("入場曲 隨機複製1個敵方從者。")
        self.assertEqual(acts[0]["target"], "random_opp_follower")
        _, acts = _acts("入場曲 召喚1個與敵方從者相同能力的複製。")
        self.assertEqual([(a["action_type"], a["target"]) for a in acts],
                         [("copy_follower", "random_opp_follower")])
        _, acts = _acts("入場曲 複製自己的1個從者。")
        self.assertEqual(acts[0]["target"], "chosen_my_follower")

    def test_self_and_hand_variants(self):
        for text in ("入場曲 複製此從者。", "入場曲 將此卡複製1張召喚到戰場上。",
                     "入場曲 召喚此從者的複製。"):
            r, acts = _acts(text)
            self.assertFalse(r["needs_llm"], text)
            self.assertEqual([(a["action_type"], a["target"]) for a in acts],
                             [("copy_follower", "self")], text)
        _, acts = _acts("入場曲 將敵方從者的複製加入手牌。")
        self.assertEqual(acts[0]["target"], "chosen_opp_follower")
        _, acts = _acts("入場曲 隨機複製敵方牌堆6張各1張加入手牌。")
        self.assertEqual([(a["action_type"], a["value"]) for a in acts],
                         [("copy_opp_deck_to_hand", 6)])
        _, acts = _acts("入場曲 隨機複製1張敵方手牌中的卡片並加入自己手牌。")
        self.assertEqual(acts[0]["action_type"], "copy_opp_hand_to_hand")

    def test_keyword_to_copy_and_opp_side(self):
        _, acts = _acts("入場曲 複製1個自己的從者並使其獲得【疾馳】。")
        kw = [a for a in acts if a["action_type"] == "gain_keyword"]
        self.assertEqual(kw[0]["target"], "just_summoned")
        _, acts = _acts("入場曲 在敵方戰場上召喚1個與此從者相同能力的複製。")
        self.assertEqual(acts[0].get("side"), "opp")
        e = SVHeadlessEnv([], [], seed=21)
        e.hands = [[], []]; e.boards = [[], []]; e.decks = [[], []]
        e.hp = [20, 20]; e.cur_pp = [10, 10]
        card = {"name": "a", "type": "follower", "cost": 2, "atk": 2,
                "hp": 2, "keywords": [], "effects_v2": {"branches": []}}
        f = Follower(card, summon_sick=False); e.boards[0] = [f]
        e.execute_compiled_branches(
            {"name": "x", "effects_v2": {"branches": [
                {"trigger": "fanfare", "actions": [
                    {"action_type": "copy_follower", "target": "self",
                     "value": 1, "side": "opp"}]}]}},
            trigger="fanfare", owner=0, self_follower=f)
        self.assertEqual(len(e.boards[0]), 1)
        self.assertEqual(len(e.boards[1]), 1)
        self.assertEqual(e.rally_count[1], 1)


if __name__ == "__main__":
    unittest.main()
