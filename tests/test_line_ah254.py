# -*- coding: utf-8 -*-
"""線AH254：分配傷害雙方/障壁/上限/超進化稽核。

官方：超進化從者自己回合傷害歸零且不被能力破壞；障壁
使受到傷害轉0後失去。Nai 定版：敵方右到左、障壁/免傷/
無敵只分1點、上限照體質耗額、餘量最左/主戰者。
缺漏：all_my/all_followers 原忽略 target 誤打敵方，compile
自方/雙方句式原 needs_llm 丟失。雙方序[近似]先敵後己。
"""
import os, sys, types, unittest
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "sv_ai_v2"))
for _n in ("cv2", "httpx", "imagehash", "keyboard"):
    sys.modules.setdefault(_n, types.ModuleType(_n))
_p = types.ModuleType("pydantic"); _p.BaseModel = object
_p.Field = lambda *a, **k: None; sys.modules.setdefault("pydantic", _p)
from module_2_simulator import Follower, SVHeadlessEnv  # noqa
from compile_effects_llm import _extract_actions  # noqa


def _env(my=(), opp=(), active=0):
    e = SVHeadlessEnv([], [], seed=254)
    e.hands = [[], []]; e.boards = [[], []]; e.decks = [[], []]
    e.active = active; e.cur_pp = [10, 10]; e.max_pp = [10, 10]
    e.turn = 8
    for side, hps in ((0, my), (1, opp)):
        for i, hp in enumerate(hps):
            e.boards[side].append(Follower(
                {"name": f"s{side}_{i}", "type": "follower",
                 "cost": 2, "atk": 2, "hp": hp, "keywords": []},
                summon_sick=False))
    return e


def _dist(e, val, target="all_opp_followers", owner=0):
    src = {"name": "src", "type": "spell", "cost": 3,
           "effects_v2": {"branches": [{
               "trigger": "fanfare", "actions": [
                   {"action_type": "distribute_damage",
                    "value": val, "target": target}]}],
               "keywords": [], "target_mode": "none"}}
    e.execute_compiled_branches(src, trigger="fanfare", owner=owner)


class TestDistributeSides(unittest.TestCase):
    def test_all_my_right_to_left_not_opp(self):
        e = _env(my=[2, 2], opp=[2, 2])
        _dist(e, 3, "all_my_followers")
        # 己方右到左＝進場反序：s0_1 吃2死、s0_0 吃1
        self.assertEqual([(f.name, f.hp) for f in e.boards[0]],
                         [("s0_0", 1)])
        self.assertEqual([f.hp for f in e.boards[1]], [2, 2])

    def test_all_followers_enemy_first(self):
        e = _env(my=[2, 2], opp=[2, 2])
        _dist(e, 6, "all_followers")
        self.assertEqual(e.boards[1], [])
        self.assertEqual([(f.name, f.hp) for f in e.boards[0]],
                         [("s0_0", 2)])

    def test_both_leaders_remainder_opp_leader(self):
        e = _env(my=[1], opp=[1])
        _dist(e, 5, "all_followers_and_leaders")
        self.assertEqual(e.boards, [[], []])
        self.assertEqual(e.hp, [20, 17])

    def test_all_my_leader_remainder_own_leader(self):
        e = _env(my=[1], opp=[5])
        _dist(e, 4, "all_my_followers_and_leader")
        self.assertEqual(e.hp, [17, 20])
        self.assertEqual([f.hp for f in e.boards[1]], [5])


class TestDistributeSuperBarrierCap(unittest.TestCase):
    def test_super_opp_on_my_turn_takes_damage(self):
        # 超進化無敵僅自己回合：敵超進化者在我回合照常受傷
        e = _env(opp=[5, 5])
        e.boards[1][0].super_evolved = True
        _dist(e, 5)
        self.assertEqual([(f.name, f.hp) for f in e.boards[1]],
                         [("s1_1", 5)])

    def test_super_own_turn_capped_one_barrier_kept(self):
        # 我方超進化者（我回合）被敵分配：只分1點、實傷0、
        # 障壁不消耗，餘量往左
        e = _env(my=[5, 5], active=0)
        e.boards[0][0].super_evolved = True
        e.boards[0][0].barrier = True
        _dist(e, 5, owner=1)
        self.assertEqual([(f.name, f.hp) for f in e.boards[0]],
                         [("s0_0", 5), ("s0_1", 1)])
        self.assertTrue(e.boards[0][0].barrier)

    def test_barrier_plus_cap_allocates_one(self):
        e = _env(opp=[5, 5])
        e.boards[1][0].barrier = True
        e.boards[1][0].damage_cap = (4, 3)
        _dist(e, 5)
        self.assertEqual([f.hp for f in e.boards[1]], [5, 1])
        self.assertFalse(e.boards[1][0].barrier)


class TestCompileDistributeSides(unittest.TestCase):
    def _acts(self, t):
        acts, nl = _extract_actions(t)
        return [(a["action_type"], a.get("value"),
                 a.get("target")) for a in acts], nl

    def test_self_and_both(self):
        self.assertEqual(
            self._acts("分配3點傷害給自己的從者全體"),
            ([("distribute_damage", 3, "all_my_followers")], False))
        self.assertEqual(
            self._acts("分配3點傷害給雙方從者全體"),
            ([("distribute_damage", 3, "all_followers")], False))
        self.assertEqual(
            self._acts("對自己的全體從者分配2點傷害"),
            ([("distribute_damage", 2, "all_my_followers")], False))
        self.assertEqual(
            self._acts("對雙方全體從者與雙方主戰者分配4點傷害"),
            ([("distribute_damage", 4,
               "all_followers_and_leaders")], False))


if __name__ == "__main__":
    unittest.main()
