# -*- coding: utf-8 -*-
"""線JQ255：指定10005 needs後半26張override+機制。"""
import json, os, sys, types, unittest
for _n in ("cv2", "httpx", "imagehash", "keyboard"):
    sys.modules.setdefault(_n, types.ModuleType(_n))
_p = types.ModuleType("pydantic"); _p.BaseModel = object
_p.Field = lambda *a, **k: None; sys.modules.setdefault("pydantic", _p)
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "sv_ai_v2"))
from module_2_simulator import Follower, SVHeadlessEnv  # noqa
from compile_effects_llm import validate_override_effects  # noqa

IDS = [10572110,10511120,10512120,10513110,10552120,10562120,10563110,
       10571120,10573110,10521110,10522110,10531120,10532120,10541120,
       10522120,10533310,10543110,10554110,10564120,10562110,10524110,
       10553110,10554120,10553310,10574110,10532110]
ROOT = os.path.join(os.path.dirname(__file__), "..", "sv_ai_v2")
OV = {i: e for e in json.load(open(os.path.join(
    ROOT, "effect_overrides.json"), encoding="utf-8"))["overrides"]
    for i in e.get("card_ids", [])}

def _env():
    env = SVHeadlessEnv([], [], seed=255)
    env.hands = [[], []]; env.boards = [[], []]; env.decks = [[], []]
    env.active = 0; env.cur_pp = [10, 10]; env.max_pp = [10, 10]
    env.hp = [20, 20]
    return env

def _card(cid, cost=5, atk=3, hp=3, typ="follower", tribes=None):
    e = OV[cid]
    return {"name": e["names"][0], "type": typ, "cost": cost,
            "atk": atk, "hp": hp, "tribes": tribes or [],
            "effects_v2": e["effects"]}

def _fol(name, atk=2, hp=2, cost=2, tribes=None):
    return Follower({"name": name, "type": "follower", "cost": cost,
                     "atk": atk, "hp": hp, "tribes": tribes or [],
                     "effects_v2": {"branches": [], "keywords": []}})

class TestJQ255(unittest.TestCase):
    def test_26_overrides_valid_and_count(self):
        self.assertEqual(len(OV), 475)  # 線JS1 基本卡稽核 +8、線JS3 +5
        for cid in IDS:
            self.assertIn(cid, OV)
            validate_override_effects(OV[cid]["effects"])

    def test_hand_drawn_cost3_expires(self):
        env = _env()
        c = _card(10522110, cost=6)
        env.decks[0] = [c]
        env._draw_cards(0, 1)
        self.assertEqual(env._effective_cost(env.hands[0][0]), 3)
        env._expire_cost_temp(0)
        self.assertEqual(env._effective_cost(env.hands[0][0]), 6)

    def test_hand_copy_keeps_hand_card(self):
        env = _env()
        env.hands[0] = [{"name": "創造物甲", "type": "follower",
                         "cost": 4, "atk": 3, "hp": 3, "tribes": [14],
                         "effects_v2": {"branches": [], "keywords": []}}]
        env.execute_compiled_branches(_card(10572110, cost=4),
                                      trigger="super_evolve", owner=0)
        self.assertEqual(len(env.hands[0]), 1)
        self.assertEqual(len(env.boards[0]), 1)

    def test_banish_odd_costs_distribute(self):
        env = _env()
        env.decks[0] = [{"name": f"c{i}", "type": "follower", "cost": i,
                         "atk": 1, "hp": 1} for i in (1, 2, 3, 4, 5)]
        env.boards[1] = [_fol("敵", 5, 5)]
        env.execute_compiled_branches(_card(10543110, cost=7),
                                      trigger="super_evolve", owner=0)
        self.assertEqual([c["cost"] for c in env.decks[0]], [2, 4])
        self.assertEqual(env.boards[1][0].hp, 2)  # X=3

    def test_same_cost_condition(self):
        env = _env(); env.hp = [20, 20]
        env.hands[0] = [{"name": f"h{i}", "type": "spell", "cost": 2}
                        for i in range(4)]
        env.boards[1] = [_fol("敵", 5, 5)]
        env.decks[0] = [{"name": f"d{i}", "type": "spell", "cost": 2}
                        for i in range(10)]
        env.execute_compiled_branches(_card(10554120, cost=9),
                                      trigger="fanfare", owner=0)
        self.assertLess(env.hp[1], 20)

    def test_emblem_suppress_fanfare(self):
        env = _env()
        env.execute_compiled_branches(_card(10554110, cost=7),
                                      trigger="super_evolve", owner=0)
        self.assertEqual(len(env.emblems[0]), 1)
        env.decks[0] = [{"name": "x", "type": "spell", "cost": 1}]
        drawer = {"name": "抽牌者", "type": "follower", "cost": 2,
                  "effects_v2": {"branches": [{"trigger": "fanfare",
                      "actions": [{"action_type": "draw", "value": 1}]}]}}
        env.execute_compiled_branches(drawer, trigger="fanfare", owner=0)
        self.assertEqual(env.hands[0], [])

    def test_drawn_cost_parity_summon_side(self):
        env = _env()
        env.decks[0] = [{"name": f"d{i}", "type": "spell", "cost": 7}
                        for i in range(5)]
        env.execute_compiled_branches(_card(10564120, cost=7),
                                      trigger="fanfare", owner=0)
        self.assertEqual(len(env.emblems[0]), 1)
        env.decks[0] = [{"name": "odd", "type": "spell", "cost": 3}]
        env._draw_cards(0, 1)
        self.assertEqual(len(env.boards[0]), 1)
        env.decks[0] = [{"name": "even", "type": "spell", "cost": 4}]
        env._draw_cards(0, 1)
        self.assertEqual(len(env.boards[1]), 1)

    def test_destroy_emblem_fires_last_words(self):
        env = _env()
        env.boards = [[_fol("a", 5, 5)], [_fol("b", 5, 5)]]
        env.execute_compiled_branches(_card(10532110, cost=4),
                                      trigger="fanfare", owner=0)
        self.assertEqual(len(env.emblems[0]), 1)
        env.execute_compiled_branches(_card(10532110, cost=4),
                                      trigger="evolve", owner=0)
        self.assertEqual(len(env.emblems[0]), 0)
        self.assertEqual(env.boards[0][0].hp, 2)
        self.assertEqual(env.boards[1][0].hp, 2)

    def test_random_unactivated_no_repeat(self):
        env = _env(); env.hp = [10, 20]
        c = _card(10574110, cost=3, atk=0, hp=2)
        for _ in range(3):
            env.execute_compiled_branches(c, trigger="start_of_turn",
                                          owner=0)
        used = list(env._random_unactivated_used.values())
        self.assertEqual(len(used[0]), 3)

    def test_war_chariot_random_pool(self):
        env = _env()
        f = _fol("奧輅昂", 7, 7, cost=9); f.evolved = True
        env.boards[0] = [f]
        env.execute_compiled_branches(
            _card(10524110, cost=9, atk=7, hp=7),
            trigger="end_of_turn", owner=0, self_follower=f)
        self.assertLess(env.hp[0] + env.hp[1], 40)

if __name__ == "__main__":
    unittest.main()
