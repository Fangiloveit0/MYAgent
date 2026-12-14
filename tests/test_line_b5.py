# -*- coding: utf-8 -*-
"""線B5：障壁/免傷/無敵/傷害上限互動。"""
import os, sys, types, unittest
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "sv_ai_v2"))
for _n in ("cv2", "httpx", "imagehash", "keyboard"):
    sys.modules.setdefault(_n, types.ModuleType(_n))
_p = types.ModuleType("pydantic"); _p.BaseModel = object
_p.Field = lambda *a, **k: None; sys.modules.setdefault("pydantic", _p)
from module_2_simulator import Follower, SVHeadlessEnv  # noqa: E402


def _f(kw=(), **extra):
    card = {"name": "x", "type": "follower", "cost": 2,
            "atk": 2, "hp": 5, "keywords": list(kw),
            "effects_v2": {"branches": [], "keywords": list(kw)}}
    card.update(extra)
    return Follower(card, summon_sick=False)


def _env():
    env = SVHeadlessEnv([], [], seed=5)
    env.hands = [[], []]; env.decks = [[], []]
    env.boards = [[], []]; env.active = 0
    return env


class TestBarrierImmune(unittest.TestCase):
    def test_perm_grant_during_temp_silence_kept(self):
        x = _f(); x.silence(duration="until_end_of_turn")
        x.apply_keyword("barrier")
        x.apply_keyword("immune_damage")
        x.remove_temp_effects()
        self.assertTrue(x.barrier and x.immune_damage)
        self.assertIn("barrier", x.perm_keywords)
        x.temp_keywords = ["barrier"]
        x.remove_temp_effects()
        self.assertTrue(x.barrier)  # 常駐授予不被暫時到期誤清

    def test_barrier_consumed_once(self):
        env = _env(); y = _f(["barrier"]); env.boards[1] = [y]
        self.assertEqual(env._damage_follower(1, y, 3), 0)
        self.assertEqual((y.hp, y.barrier), (5, False))
        self.assertEqual(env._damage_follower(1, y, 3), 3)
        self.assertEqual(y.hp, 2)

    def test_immune_and_invincible_keep_barrier(self):
        env = _env()
        y = _f(["barrier", "immune_damage"]); env.boards[1] = [y]
        self.assertEqual(env._damage_follower(1, y, 3), 0)
        self.assertTrue(y.barrier)  # 免傷先攔截不消耗障壁
        z = _f(["barrier"]); z.super_evolved = True
        env.boards[0] = [z]  # 自己回合超進化無敵
        self.assertEqual(env._damage_follower(0, z, 3), 0)
        self.assertTrue(z.barrier)
        env.active = 1  # 敵方回合無敵失效，障壁消耗
        self.assertEqual(env._damage_follower(0, z, 3), 0)
        self.assertFalse(z.barrier)

    def test_damage_cap_after_barrier(self):
        env = _env()
        y = _f(["barrier"], damage_cap_threshold=4,
               damage_cap_value=3)
        env.boards[1] = [y]
        self.assertEqual(env._damage_follower(1, y, 5), 0)
        self.assertEqual(env._damage_follower(1, y, 5), 3)
        self.assertEqual(y.hp, 2)
        self.assertEqual(env._damage_follower(1, y, 3), 3)


if __name__ == "__main__":
    unittest.main()
