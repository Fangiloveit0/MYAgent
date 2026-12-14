# -*- coding: utf-8 -*-
"""Step179：分配傷害由敵方場上右到左、每隻最多其體質。

場上左→右 [2血, 5血, 3血] 分配 6：最右 3 血吃滿 3、
中間 5 血吃 3、左邊不受傷（非貪婪挑低血）。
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
        env = _env([2, 5, 3])   # 左→右
        _dist(env, 6)
        # 最右3血吃滿死亡、中間5→2、左邊2血無傷
        self.assertEqual([(f.name, f.hp) for f in env.boards[1]],
                         [("敵0", 2), ("敵1", 2)])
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
        env = _env([5, 5])
        env.boards[1][1].barrier = True   # 最右障壁
        _dist(env, 5)
        # 分配額全耗在最右障壁，左邊無傷
        self.assertEqual([f.hp for f in env.boards[1]], [5, 5])


if __name__ == "__main__":
    unittest.main()
