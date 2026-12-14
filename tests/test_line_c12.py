# -*- coding: utf-8 -*-
"""線C12：治療/領袖血量編譯句式稽核。

修：雙方主戰者回復、我方+敵方各回復、全體/敵全體從者回復、
隨機/任意指定從者回復、此從者回復（原誤判主戰者）漏/誤解析；
敵方主戰者生命上限±N 原漏解析、從者生命上限+N 原誤加主戰者
（改 needs_llm 不猜）。sim 端 both_leaders/all_followers/self
與 gain_max_hp side=opp 負值實跑確認。
"""
import os, sys, types, unittest
for _n in ("cv2", "httpx", "imagehash", "keyboard"):
    sys.modules.setdefault(_n, types.ModuleType(_n))
_p = types.ModuleType("pydantic"); _p.BaseModel = object
_p.Field = lambda *a, **k: None; sys.modules.setdefault("pydantic", _p)
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "sv_ai_v2"))
from compile_effects_llm import _extract_actions  # noqa: E402
from module_2_simulator import Follower, SVHeadlessEnv  # noqa: E402


def _heals(seg):
    acts, needs = _extract_actions(seg)
    return [(a.get("target"), a["value"]) for a in acts
            if a["action_type"] == "heal"], needs


class TestC12Compile(unittest.TestCase):
    def test_both_leaders(self):
        self.assertEqual(_heals("雙方主戰者回復2點生命")[0],
                         [("both_leaders", 2)])
        self.assertEqual(_heals("回復雙方主戰者2點生命")[0],
                         [("both_leaders", 2)])

    def test_my_and_opp_leader_same_segment(self):
        got, _ = _heals("回復自己的主戰者2點生命，敵方主戰者回復3點生命")
        self.assertEqual(sorted(got),
                         [("my_leader", 2), ("opp_leader", 3)])

    def test_follower_heal_targets(self):
        self.assertEqual(_heals("回復所有從者2點生命")[0],
                         [("all_followers", 2)])
        self.assertEqual(_heals("回復敵方全體從者2點生命")[0],
                         [("all_opp_followers", 2)])
        self.assertEqual(_heals("回復1個從者2點生命")[0],
                         [("chosen_any_follower", 2)])
        acts, _ = _extract_actions("回復隨機2個自己的從者2點生命")
        self.assertEqual(acts[0]["target"], "random_my_follower")
        self.assertEqual(acts[0]["target_count"], 2)

    def test_self_heal_not_leader(self):
        self.assertEqual(_heals("此從者回復2點生命")[0],
                         [("self", 2)])

    def test_gain_max_hp_side_and_follower_guard(self):
        acts, needs = _extract_actions("敵方主戰者生命上限-2")
        self.assertEqual(acts[0]["action_type"], "gain_max_hp")
        self.assertEqual((acts[0]["value"], acts[0]["side"]), (-2, "opp"))
        acts, needs = _extract_actions("此從者生命上限+2")
        self.assertEqual(acts, [])
        self.assertTrue(needs)


def _card(name="卡", hp=5, branches=None):
    return {"id": name, "name": name, "type": "follower", "cost": 2,
            "atk": 2, "hp": hp, "keywords": [],
            "effects_v2": {"target_mode": "none", "keywords": [],
                           "branches": branches or []}}


class TestC12Sim(unittest.TestCase):
    def test_compiled_heal_end_to_end(self):
        env = SVHeadlessEnv([], [], seed=12)
        env.hands = [[], []]; env.active = 0; env.hp = [15, 15]
        mine = Follower(_card("我"), summon_sick=False); mine.hp = 1
        opp = Follower(_card("敵"), summon_sick=False); opp.hp = 1
        env.boards = [[mine], [opp]]
        acts, _ = _extract_actions("雙方主戰者回復2點生命")
        acts += _extract_actions("回復所有從者2點生命")[0]
        env.execute_compiled_branches(
            _card("x", branches=[{"trigger": "fanfare",
                                  "actions": acts}]),
            "fanfare", owner=0)
        self.assertEqual(env.hp, [17, 17])
        self.assertEqual((mine.hp, opp.hp), (3, 3))

    def test_gain_max_hp_opp_negative(self):
        env = SVHeadlessEnv([], [], seed=12)
        env.hands = [[], []]; env.active = 0; env.hp = [15, 15]
        env.boards = [[], []]
        acts, _ = _extract_actions("敵方主戰者生命上限-2")
        env.execute_compiled_branches(
            _card("x", branches=[{"trigger": "fanfare",
                                  "actions": acts}]),
            "fanfare", owner=0)
        self.assertEqual(env.max_hp_leader, [20, 18])
        self.assertEqual(env.hp, [15, 15])


if __name__ == "__main__":
    unittest.main()
