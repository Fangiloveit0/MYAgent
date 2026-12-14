# -*- coding: utf-8 -*-
"""線G8：倒數護符全流程稽核。"""
import os, sys, types, unittest
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "sv_ai_v2"))
for _n in ("cv2", "httpx", "imagehash", "keyboard"):
    sys.modules.setdefault(_n, types.ModuleType(_n))
_p = types.ModuleType("pydantic"); _p.BaseModel = object
_p.Field = lambda *a, **k: None; sys.modules.setdefault("pydantic", _p)
from module_2_simulator import SVHeadlessEnv  # noqa: E402


def _env():
    env = SVHeadlessEnv([], [], seed=8)
    env.hands = [[], []]
    env.decks = [[{"name": "x", "type": "spell", "cost": 1}],
                 [{"name": "y", "type": "spell", "cost": 1}]]
    env.boards = [[], []]; env.active = 0; env.turn = 7
    env.cur_pp = [10, 10]; env.max_pp = [10, 10]
    env.hp = [20, 20]
    return env


class TestG8(unittest.TestCase):
    def test_emblem_card_countdown_in_v2_expires(self):
        env = _env()
        card = {"name": "紋章卡", "type": "amulet", "cost": 1,
                "effects_v2": {"is_emblem": True, "countdown": 1,
                               "branches": [{
                                   "trigger": "last_words",
                                   "actions": [{
                                       "action_type": "dmg_face",
                                       "value": 3}]}]}}
        env.hands[0] = [card]
        env.step(0)
        self.assertEqual(env.emblems[0][0]["countdown"], 1)
        env.step(158); env.step(158)  # 回到自己回合開始到期
        self.assertEqual(env.emblems[0], [])
        self.assertEqual(env.hp[1], 17)

    def test_adjust_target_count_includes_emblem(self):
        env = _env()
        env.emblems[0] = [{"name": "紋章：A", "countdown": 1,
                           "effects_v2": {"branches": []}}]
        src = {"name": "s", "effects_v2": {"branches": [{
            "trigger": "fanfare", "actions": [{
                "action_type": "adjust_countdown", "value": 2,
                "filter_name": "紋章", "target_count": 1}]}]}}
        env.execute_compiled_branches(src, trigger="fanfare", owner=0)
        self.assertEqual(env.emblems[0][0]["countdown"], 3)

    def test_expire_emblem_identity(self):
        env = _env()
        e1 = {"name": "紋章：同", "countdown": 1,
              "effects_v2": {"branches": []}}
        e2 = dict(e1)
        env.emblems[0] = [e1, e2]
        env._expire_emblem(0, e2)
        self.assertEqual(len(env.emblems[0]), 1)
        self.assertIs(env.emblems[0][0], e1)


if __name__ == "__main__":
    unittest.main()
