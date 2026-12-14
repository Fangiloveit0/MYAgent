# -*- coding: utf-8 -*-
"""線C8：連携/協作計數與條件稽核。"""
import os, sys, types, unittest
for _n in ("cv2", "httpx", "imagehash", "keyboard"):
    sys.modules.setdefault(_n, types.ModuleType(_n))
_p = types.ModuleType("pydantic"); _p.BaseModel = object
_p.Field = lambda *a, **k: None; sys.modules.setdefault("pydantic", _p)
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "sv_ai_v2"))
from module_2_simulator import SVHeadlessEnv, Follower  # noqa


def _env():
    e = SVHeadlessEnv([], [], seed=8)
    e.hands = [[], []]; e.boards = [[], []]; e.decks = [[], []]
    e.active = 0; e.cur_pp = [10, 10]; e.max_pp = [10, 10]
    e.hp = [20, 20]; e.turn = 5
    return e


def _f(name, branches=()):
    return Follower({"name": name, "type": "follower", "cost": 2,
                     "atk": 2, "hp": 2, "keywords": [],
                     "effects_v2": {"branches": list(branches)}},
                    summon_sick=False)


def _act(e, atype, val=1, target=""):
    e.execute_compiled_branches(
        {"name": "x", "effects_v2": {"branches": [{
            "trigger": "fanfare", "actions": [{
                "action_type": atype, "value": val,
                "target": target}]}]}},
        trigger="fanfare", owner=0, chosen_opp=0)


class TestC8(unittest.TestCase):
    def test_gain_rally_not_negative(self):
        e = _env(); e.rally_count = [1, 0]; e.rally_this_turn = [1, 0]
        _act(e, "gain_rally", -5)
        self.assertEqual(e.rally_count, [0, 0])
        self.assertEqual(e.rally_this_turn, [1, 0])  # Step217 gain不計本回合
        _act(e, "gain_rally", 2)
        self.assertEqual(e.rally_count, [2, 0])

    def test_steal_full_entered_record(self):
        e = _env(); e.hp = [10, 20]
        lw = [{"trigger": "self_entered", "actions": [
            {"action_type": "heal", "value": 3}]}]
        e.boards[1] = [_f("敵", lw)]
        e.boards[1][0].entered_recorded = True
        _act(e, "steal_follower", 1, "chosen_opp_follower")
        self.assertEqual(e.hp[0], 13)  # 自身進場效果
        self.assertEqual(e.rally_count, [1, 0])
        self.assertEqual(e.rally_this_turn, [1, 0])
        self.assertEqual(e.entered_name_counts[0].get("敵"), 1)

    def test_fanfare_rally_includes_self(self):
        e = _env(); e.hp = [10, 20]; e.rally_count = [9, 0]
        e.hands[0] = [{"name": "協作", "type": "follower",
                       "cost": 1, "atk": 1, "hp": 1,
                       "effects_v2": {"branches": [{
                           "trigger": "fanfare",
                           "condition_type": "rally",
                           "condition_threshold": 10,
                           "actions": [{"action_type": "heal",
                                        "value": 5}]}]}}]
        e.step(0)
        self.assertEqual(e.hp[0], 15)
        self.assertEqual(e.rally_count, [10, 0])

    def test_amulet_and_transform_no_rally_opp_summon_counts_opp(self):
        e = _env()
        e.hands[0] = [{"name": "護", "type": "amulet", "cost": 1,
                       "effects_v2": {"branches": []}}]
        e.step(0)
        self.assertEqual(e.rally_count, [0, 0])
        e.execute_compiled_branches(
            {"name": "x", "effects_v2": {"branches": [{
                "trigger": "fanfare", "actions": [{
                    "action_type": "summon_follower", "value": 1,
                    "side": "opp", "token_name": "敵衍",
                    "summon_atk": 1, "summon_hp": 1}]}]}},
            trigger="fanfare", owner=0)
        self.assertEqual(e.rally_count, [0, 1])


if __name__ == "__main__":
    unittest.main()
