# -*- coding: utf-8 -*-
"""Step199：瑟霏融合消耗 PP2 召喚；只剩 1PP 不召喚不扣。"""
import os, sys, types, unittest
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "sv_ai_v2"))
sys.path.insert(0, os.path.join(ROOT, "tests"))
for _n in ("cv2", "httpx", "imagehash", "keyboard"):
    sys.modules.setdefault(_n, types.ModuleType(_n))
_p = types.ModuleType("pydantic"); _p.BaseModel = object
_p.Field = lambda *a, **k: None; sys.modules.setdefault("pydantic", _p)
from module_2_simulator import Follower, SVHeadlessEnv  # noqa: E402


def _sephie():
    return {"name": "萬術的罪人‧瑟霏", "type": "follower",
            "cost": 5, "atk": 4, "hp": 4, "keywords": [],
            "effects_v2": {"branches": [{
                "trigger": "hand_fusion", "actions": [
                    {"action_type": "restore_pp", "value": -2},
                    {"action_type": "summon_follower", "value": 2,
                     "hp_value": 2, "secondary_value": 1,
                     "side": "my",
                     "token_name": "入神的實驗體"}]}],
                "keywords": [], "target_mode": "none",
                "fusion_target": "卡片"}}


class TestSephieFusionPP(unittest.TestCase):
    def _run(self, pp):
        env = SVHeadlessEnv([], [], seed=199)
        env.hands = [[], []]; env.decks = [[], []]
        env.boards = [[], []]; env.active = 0; env.turn = 7
        env.cur_pp = [pp, 10]; env.max_pp = [10, 10]
        env.execute_compiled_branches(
            _sephie(), trigger="hand_fusion", owner=0)
        return env

    def test_two_pp_summons(self):
        env = self._run(2)
        self.assertEqual(env.cur_pp[0], 0)
        self.assertEqual([f.name for f in env.boards[0]],
                         ["入神的實驗體"])

    def test_one_pp_no_summon_no_pay(self):
        env = self._run(1)
        self.assertEqual(env.cur_pp[0], 1)
        self.assertEqual(env.boards[0], [])


class TestChosenAndLightRune(unittest.TestCase):
    def _env(self):
        env = SVHeadlessEnv([], [], seed=199)
        env.hands = [[], []]; env.decks = [[], []]
        env.boards = [[], []]; env.active = 0; env.turn = 5
        env.cur_pp = [10, 10]; env.max_pp = [10, 10]
        return env

    def _src(self, act):
        return {"name": "來源", "type": "spell", "cost": 1,
                "effects_v2": {"branches": [{
                    "trigger": "fanfare", "actions": [act]}],
                    "keywords": [], "target_mode": "none"}}

    def _f(self, name, kw=()):
        return Follower({"name": name, "type": "follower",
                         "cost": 2, "atk": 2, "hp": 5,
                         "keywords": list(kw)},
                        summon_sick=False)

    def test_enemy_light_rune_untargetable_own_ok(self):
        env = self._env()
        env.boards[1] = [self._f("敵光紋", ["light_rune"]),
                         self._f("敵普通")]
        env.execute_compiled_branches(self._src({
            "action_type": "dmg_follower", "value": 3,
            "target": "chosen_opp_follower"}),
            trigger="fanfare", owner=0)
        self.assertEqual([(f.name, f.hp) for f in env.boards[1]],
                         [("敵光紋", 5), ("敵普通", 2)])
        env = self._env()
        env.boards[0] = [self._f("我光紋", ["light_rune"])]
        env.execute_compiled_branches(self._src({
            "action_type": "buff_follower", "value": 2,
            "secondary_value": 2,
            "target": "chosen_my_follower"}),
            trigger="fanfare", owner=0)
        self.assertEqual((env.boards[0][0].atk,
                          env.boards[0][0].hp), (4, 7))

    def test_chosen_discard_own_hand_only(self):
        env = self._env()
        env.hands = [[{"name": "我高費", "type": "follower",
                       "cost": 9, "atk": 9, "hp": 9},
                      {"name": "我低費", "type": "spell",
                       "cost": 1}],
                     [{"name": "敵牌", "type": "spell",
                       "cost": 1}]]
        env.execute_compiled_branches(self._src({
            "action_type": "discard_hand", "value": 1}),
            trigger="fanfare", owner=0)
        self.assertEqual([c["name"] for c in env.hands[0]],
                         ["我低費"])
        self.assertEqual([c["name"] for c in env.hands[1]],
                         ["敵牌"])


if __name__ == "__main__":
    unittest.main()
