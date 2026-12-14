# -*- coding: utf-8 -*-
"""Step179/180：分配傷害以自己視角看對手由右到左。

boards 清單為進場順序 [敵0 2血, 敵1 5血, 敵2 3血]，
自己視角最右＝最早進場的敵0。分配 6：敵0 吃滿 2 死亡、
敵1 吃 4 剩 1、敵2 不受傷（非貪婪挑低血）。
含主戰者時從者分完餘量打臉；障壁消耗分配額。
"""
import os, sys, types, unittest
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "sv_ai_v2"))
sys.path.insert(0, os.path.join(ROOT, "tests"))
for _n in ("cv2", "httpx", "imagehash", "keyboard"):
    sys.modules.setdefault(_n, types.ModuleType(_n))
_p = types.ModuleType("pydantic"); _p.BaseModel = object
_p.Field = lambda *a, **k: None; sys.modules.setdefault("pydantic", _p)
from module_2_simulator import Follower, SVHeadlessEnv  # noqa: E402


def _env(hps):
    env = SVHeadlessEnv([], [], seed=179)
    env.hands = [[], []]; env.boards = [[], []]
    env.decks = [[], []]; env.active = 0
    env.cur_pp = [10, 10]; env.max_pp = [10, 10]; env.turn = 5
    for i, hp in enumerate(hps):
        env.boards[1].append(Follower(
            {"name": f"敵{i}", "type": "follower", "cost": 2,
             "atk": 2, "hp": hp, "keywords": []},
            summon_sick=False))
    return env


def _dist(env, value, target="all_opp_followers"):
    src = {"name": "分配來源", "type": "spell", "cost": 3,
           "effects_v2": {"branches": [{
               "trigger": "fanfare", "actions": [
                   {"action_type": "distribute_damage",
                    "value": value, "target": target}]}],
               "keywords": [], "target_mode": "none"}}
    env.execute_compiled_branches(src, trigger="fanfare", owner=0)


class TestDistributeRightToLeft(unittest.TestCase):
    def test_right_to_left_max_hp(self):
        env = _env([2, 5, 3])   # 進場順序，自己視角右→左
        _dist(env, 6)
        self.assertEqual([(f.name, f.hp) for f in env.boards[1]],
                         [("敵1", 1), ("敵2", 3)])
        self.assertEqual(env.hp[1], 20)

    def test_leader_gets_remainder(self):
        env = _env([2, 3])
        _dist(env, 8, "all_opp_followers_and_leader")
        self.assertEqual(env.boards[1], [])
        self.assertEqual(env.hp[1], 17)  # 8-3-2=3 打臉

    def test_no_leader_excess_wasted(self):
        env = _env([2])
        _dist(env, 8)
        self.assertEqual(env.boards[1], [])
        self.assertEqual(env.hp[1], 20)

    def test_barrier_consumes_allocation(self):
        # Step181：障壁只分配 1 點，其餘往左分配
        env = _env([5, 5])
        env.boards[1][0].barrier = True   # 自己視角最右障壁
        _dist(env, 5)
        self.assertEqual([f.hp for f in env.boards[1]], [5, 1])
        self.assertFalse(env.boards[1][0].barrier)


    def test_damage_cap_allocation_by_hp(self):
        # Step198：巨化熊 5/5 分配 5、實傷轉 3，餘 1 給其他從者
        env = _env([5, 5])
        env.boards[1][0].damage_cap = (4, 3)
        _dist(env, 6)
        self.assertEqual([f.hp for f in env.boards[1]], [2, 4])

    def test_excess_to_leftmost(self):
        # Step198：總體質 4 分配 6，餘 2 全給最左邊（清單最後）
        env = _env([2, 2])
        seen = []
        orig = SVHeadlessEnv._damage_follower
        def spy(self, side, f, amount):
            seen.append((f.name, amount))
            return orig(self, side, f, amount)
        SVHeadlessEnv._damage_follower = spy
        self.addCleanup(
            setattr, SVHeadlessEnv, "_damage_follower", orig)
        _dist(env, 6)
        self.assertEqual(seen, [("敵0", 2), ("敵1", 4)])
        self.assertEqual(env.hp[1], 20)


if __name__ == "__main__":
    unittest.main()
