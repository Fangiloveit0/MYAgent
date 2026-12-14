# -*- coding: utf-8 -*-
"""Step188：變身即成為指定同名卡，效果照新卡（Nai 確認）。

怨靈（離場消失）被變身：舊身分消失特性不保留，變身
本身不算消失/破壞（不觸發謝幕曲、不進墓地）；之後被
破壞照新卡謝幕曲結算並進墓地/已破壞池。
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
from token_stats import lookup_token  # noqa: E402


class TestTransformIdentity(unittest.TestCase):
    def test_vanish_on_leave_not_kept_after_transform(self):
        env = SVHeadlessEnv([], [], seed=188)
        env.hands = [[], []]; env.boards = [[], []]
        env.decks = [[], []]; env.active = 0
        env.cur_pp = [10, 10]; env.max_pp = [10, 10]; env.turn = 7
        hit = lookup_token("怨靈")
        spirit = {"name": "怨靈", "type": "follower", "cost": 1,
                  "atk": 1, "hp": 1, "keywords": [],
                  "effects_v2": hit["effects_v2"]}
        f = Follower(spirit, summon_sick=False)
        self.assertTrue(f.vanish_on_leave)
        env.boards[1] = [f]
        grave_before = list(env.graveyard)
        src = {"name": "變身法術", "type": "spell", "cost": 1,
               "effects_v2": {"branches": [{
                   "trigger": "fanfare", "actions": [
                       {"action_type": "transform_follower",
                        "token_name": "骷髏士兵", "value": 1,
                        "hp_value": 1,
                        "target": "chosen_opp_follower"}]}],
                   "keywords": [], "target_mode": "opp_follower"}}
        env.execute_compiled_branches(
            src, trigger="fanfare", owner=0,
            chosen_opp=0)
        new_f = env.boards[1][0]
        self.assertEqual(new_f.name, "骷髏士兵")
        self.assertFalse(new_f.vanish_on_leave)
        self.assertEqual(env.graveyard, grave_before)
        # 破壞新卡：照新卡結算，進墓地（非消失）
        env._damage_follower(1, new_f, 99)
        env._cleanup_dead_followers(1)
        self.assertEqual(env.boards[1], [])
        self.assertGreater(env.graveyard[1], grave_before[1])


if __name__ == "__main__":
    unittest.main()
