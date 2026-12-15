# -*- coding: utf-8 -*-
"""線S254：障壁/傷害上限/分配傷害與超進化無敵互動稽核。

官方（shadowverse-wb.com 戰鬥說明）：超進化無敵於控制者
回合使傷害歸零且不被能力破壞（每個自己回合皆然）。
GameWith 障壁說明：0 攻從者的戰鬥傷害仍算受到傷害，
障壁照樣消耗；障壁不能防能力破壞/放逐、不能疊加。
修：戰鬥 0 傷消耗障壁（能力 0 傷不消耗，免傷/無敵
先攔截保留障壁）。
"""
import os, sys, types, unittest
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "sv_ai_v2"))
for _n in ("cv2", "httpx", "imagehash", "keyboard"):
    sys.modules.setdefault(_n, types.ModuleType(_n))
_p = types.ModuleType("pydantic"); _p.BaseModel = object
_p.Field = lambda *a, **k: None; sys.modules.setdefault("pydantic", _p)
from module_2_simulator import Follower, SVHeadlessEnv  # noqa: E402


def _env():
    env = SVHeadlessEnv([], [], seed=254)
    env.hands = [[], []]; env.decks = [[], []]
    env.boards = [[], []]; env.active = 0; env.turn = 8
    env.cur_pp = [10, 10]; env.max_pp = [10, 10]
    env.hp = [20, 20]
    return env


def _f(name, atk, hp, kw=()):
    return Follower({"name": name, "type": "follower", "cost": 2,
                     "atk": atk, "hp": hp, "keywords": list(kw)},
                    summon_sick=False)


def _act(env, act, owner=0):
    card = {"name": "s", "type": "spell", "cost": 1, "atk": 0,
            "hp": 0, "effects_v2": {"branches": [{
                "trigger": "fanfare", "condition_type": "none",
                "actions": [act]}]}}
    env.execute_compiled_branches(card, trigger="fanfare",
                                  owner=owner)


class TestBarrierZeroCombat(unittest.TestCase):
    def test_zero_atk_attacker_consumes_defender_barrier(self):
        env = _env()
        a, d = _f("a", 0, 5), _f("d", 0, 5, ["barrier"])
        env.boards = [[a], [d]]
        env.step(128)  # 攻擊者0 -> 防禦者0
        self.assertEqual((d.hp, d.barrier), (5, False))
        self.assertEqual(a.hp, 5)

    def test_zero_atk_defender_consumes_attacker_barrier(self):
        env = _env()
        a, d = _f("a", 2, 5, ["barrier"]), _f("d", 0, 5)
        env.boards = [[a], [d]]
        env.step(128)
        self.assertEqual((a.hp, a.barrier), (5, False))
        self.assertEqual(d.hp, 3)

    def test_ability_zero_damage_keeps_barrier(self):
        env = _env()
        d = _f("d", 0, 5, ["barrier"])
        env.boards = [[], [d]]
        self.assertEqual(env._damage_follower(1, d, 0), 0)
        self.assertTrue(d.barrier)

    def test_super_evolved_barrier_kept_vs_bane(self):
        # 自己回合超進化：傷害歸零+不被能力破壞，障壁不耗；
        # 破壞敵從者追擊主戰者1傷照常
        env = _env()
        a = _f("a", 5, 5, ["barrier"]); a.super_evolved = True
        d = _f("d", 3, 3, ["bane"])
        env.boards = [[a], [d]]
        env.step(128)
        self.assertEqual((a.hp, a.barrier), (5, True))
        self.assertEqual(env.boards[1], [])
        self.assertEqual(env.hp[1], 19)

    def test_super_evolved_opp_turn_barrier_consumed(self):
        env = _env()
        z = _f("z", 2, 5, ["barrier"]); z.super_evolved = True
        env.boards = [[z], []]
        self.assertEqual(env._damage_follower(0, z, 3), 0)
        self.assertTrue(z.barrier)  # 自己回合無敵先攔截
        env.active = 1
        self.assertEqual(env._damage_follower(0, z, 3), 0)
        self.assertFalse(z.barrier)  # 敵方回合障壁消耗
        self.assertEqual(env._damage_follower(0, z, 3), 3)
        self.assertEqual(z.hp, 2)


class TestCapSplitDestroy(unittest.TestCase):
    def test_split_barrier_cap_leader(self):
        # Nai定版：障壁只分1、傷害上限分配額照體質計
        # （分配5實傷3）、餘量往左/打主戰者
        env = _env()
        b = _f("b", 1, 5, ["barrier"])
        c = _f("c", 1, 5); c.damage_cap = (4, 3)
        n = _f("n", 1, 5)
        env.boards = [[], [b, c, n]]
        _act(env, {"action_type": "distribute_damage",
                   "target": "all_opp_followers_and_leader",
                   "value": 10})
        self.assertEqual((b.hp, b.barrier), (5, False))
        self.assertEqual((c.hp, n.hp), (2, 1))
        self.assertEqual(env.hp[1], 20)

    def test_cap_after_barrier_and_threshold(self):
        env = _env()
        y = _f("y", 1, 6, ["barrier"]); y.damage_cap = (4, 3)
        env.boards = [[], [y]]
        self.assertEqual(env._damage_follower(1, y, 9), 0)
        self.assertEqual(env._damage_follower(1, y, 9), 3)
        self.assertEqual(env._damage_follower(1, y, 3), 3)
        self.assertEqual(y.hp, 0)

    def test_destroy_effect_super_evolved_turns(self):
        env = _env()
        z = _f("z", 2, 5); z.super_evolved = True
        env.boards = [[z], []]
        _act(env, {"action_type": "destroy_follower",
                   "target": "all_my_followers"}, owner=0)
        self.assertEqual(env.boards[0], [z])  # 自己回合不被破壞
        env.active = 1
        _act(env, {"action_type": "destroy_opp_follower",
                   "target": "all_opp_followers"}, owner=1)
        self.assertEqual(env.boards[0], [])  # 敵方回合可破壞


if __name__ == "__main__":
    unittest.main()
