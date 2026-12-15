# -*- coding: utf-8 -*-
"""線A253：天劍的深淵本體修正（Nai 截圖指正）。

0 費法術，指定敵方從者 1 傷；爆能強化1（總付 1 PP）
改為 3 傷。舊版生成為 1 費 1/1 從者進場。
"""
import json
import os
import sys
import types
import unittest

for _name in ("cv2", "httpx", "imagehash", "keyboard"):
    sys.modules.setdefault(_name, types.ModuleType(_name))
_p = types.ModuleType("pydantic")
_p.BaseModel = object
_p.Field = lambda *a, **k: None
sys.modules.setdefault("pydantic", _p)
sys.path.insert(
    0, os.path.join(os.path.dirname(__file__), "..", "sv_ai_v2"))

from module_2_simulator import Follower, SVHeadlessEnv  # noqa: E402


def _card(name="卡", cost=1, atk=2, hp=2, ctype="follower"):
    return {"id": name, "name": name, "type": ctype, "cost": cost,
            "atk": atk, "hp": hp, "keywords": [], "target": "none",
            "effects_v2": {"target_mode": "none", "keywords": [],
                           "is_earth_sigil": False, "branches": []}}


def _env(pp):
    env = SVHeadlessEnv([], [], seed=253)
    env.hands = [[], []]
    env.decks = [[_card(f"牌庫{i}") for i in range(20)],
                 [_card(f"敵牌庫{i}") for i in range(20)]]
    env.boards = [[], []]
    env.active = 0
    env.turn = 7
    env.max_pp = [10, 10]
    env.cur_pp = [pp, 10]
    return env


def _gen(env):
    return env._generated_card({
        "action_type": "add_to_hand", "source": "generated",
        "token_name": "天劍的深淵", "value": 1,
        "filter_type": "spell", "filter_cost": 0,
        "generated_cost": 0})


class TestDepthsOfEldSword(unittest.TestCase):
    def test_generated_identity_is_0cost_spell(self):
        gen = _gen(_env(0))
        self.assertEqual(gen["type"], "spell")
        self.assertEqual(gen["cost"], 0)
        self.assertEqual((gen["atk"], gen["hp"]), (0, 0))
        self.assertEqual(
            gen["effects_v2"]["target_mode"], "opp_follower")
        self.assertEqual(len(gen["effects_v2"]["branches"]), 2)

    def test_play_at_0pp_deals_1_not_on_board(self):
        env = _env(pp=0)
        foe = Follower(_card("敵從者", atk=2, hp=3))
        env.boards[1] = [foe]
        env.hands[0] = [_gen(env)]
        env.step(2)  # 手牌0、指定敵方0號位（t=2）
        self.assertEqual(foe.hp, 2)
        self.assertEqual(env.cur_pp[0], 0)
        self.assertEqual(env.boards[0], [])

    def test_enhance_total_1pp_deals_3(self):
        env = _env(pp=5)
        foe = Follower(_card("敵從者", atk=2, hp=5))
        env.boards[1] = [foe]
        env.hands[0] = [_gen(env)]
        env.step(2)
        self.assertEqual(foe.hp, 2)       # 1 + 額外2 = 3 傷
        self.assertEqual(env.cur_pp[0], 4)  # 總付 1，非 0+1+1
        self.assertEqual(env.boards[0], [])

    def test_override_entry_and_generator_filter(self):
        path = os.path.join(os.path.dirname(__file__), "..",
                            "sv_ai_v2", "effect_overrides.json")
        with open(path, encoding="utf-8") as fh:
            data = json.load(fh)
        by_name = {n: e for e in data["overrides"]
                   for n in e.get("names", [])}
        body = by_name["天劍的深淵"]
        self.assertEqual(
            body["effects"]["target_mode"], "opp_follower")
        enh = [b for b in body["effects"]["branches"]
               if b.get("condition_type") == "enhance"]
        self.assertEqual(len(enh), 1)
        self.assertEqual(enh[0]["condition_threshold"], 1)
        gen_act = None
        for b in by_name["古老天劍‧伊朵梅塔"]["effects"]["branches"]:
            for a in b["actions"]:
                if a.get("token_name") == "天劍的深淵":
                    gen_act = a
        self.assertIsNotNone(gen_act)
        self.assertEqual(gen_act.get("filter_type"), "spell")
        self.assertEqual(gen_act.get("generated_cost"), 0)


if __name__ == "__main__":
    unittest.main()
