# -*- coding: utf-8 -*-
"""Step191：怨靈撞 2/1，2/1 先被破壞、怨靈才消失。"""
import os, sys, types, unittest
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "sv_ai_v2"))
sys.path.insert(0, os.path.join(ROOT, "tests"))
for _n in ("cv2", "httpx", "imagehash", "keyboard"):
    sys.modules.setdefault(_n, types.ModuleType(_n))
_p = types.ModuleType("pydantic"); _p.BaseModel = object
_p.Field = lambda *a, **k: None; sys.modules.setdefault("pydantic", _p)
from module_2_simulator import Follower, SVHeadlessEnv  # noqa: E402
from token_stats import lookup_token  # noqa: E402


class TestVanishOrder(unittest.TestCase):
    def test_defender_destroyed_before_spirit_vanishes(self):
        env = SVHeadlessEnv([], [], seed=190)
        env.hands = [[], []]; env.decks = [[], []]
        env.active = 0; env.turn = 7
        env.cur_pp = [10, 10]; env.max_pp = [10, 10]
        # 消失監視者：ally_card_vanished 時記錄墓地數
        seen = []
        orig = SVHeadlessEnv._process_vanished
        def spy(self, side, f):
            seen.append((f.name, self.graveyard[1]))
            return orig(self, side, f)
        SVHeadlessEnv._process_vanished = spy
        self.addCleanup(
            setattr, SVHeadlessEnv, "_process_vanished", orig)
        hit = lookup_token("怨靈")
        spirit = Follower(
            {"name": "怨靈", "type": "follower", "cost": 1,
             "atk": 1, "hp": 1, "keywords": [],
             "effects_v2": hit["effects_v2"]}, summon_sick=False)
        defender = Follower(
            {"name": "二一從者", "type": "follower", "cost": 2,
             "atk": 2, "hp": 1, "keywords": [],
             "effects_v2": {"branches": [], "keywords": [],
                            "target_mode": "none"}},
            summon_sick=False)
        env.boards = [[spirit], [defender]]
        # 怨靈攻擊 2/1：action 127 + 0*6 + 1
        self.assertTrue(env.step(128))
        self.assertEqual(env.boards, [[], []])
        self.assertEqual(env.graveyard, [0, 1])
        # 消失結算時 2/1 已進墓地（先破壞、後消失）
        self.assertEqual(seen, [("怨靈", 1)])


if __name__ == "__main__":
    unittest.main()
