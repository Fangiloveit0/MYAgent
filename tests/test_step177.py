# -*- coding: utf-8 -*-
"""Step177：牌庫拉從者效果正常發動確認。

拉出的從者走完整進場：self_entered、ally entered、連携、
常駐關鍵字（守護/突進可攻擊從者不可打臉）；入場曲
fanfare 不觸發（召喚非打出）。數字類型（type=1）牌堆卡
此前被拉怪池排除、會拉錯卡，修正類型正規化。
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

PULLED = {"name": "被拉者", "cost": 2, "atk": 3, "hp": 3,
          "keywords": ["rush", "ward"],
          "effects_v2": {"branches": [
              {"trigger": "fanfare", "actions": [
                  {"action_type": "dmg_face", "value": 5,
                   "target": "opp_leader"}]},
              {"trigger": "self_entered", "actions": [
                  {"action_type": "draw", "value": 1}]}],
              "keywords": ["rush", "ward"], "target_mode": "none"}}


def _env(card):
    env = SVHeadlessEnv([], [], seed=177)
    env.hands = [[], []]; env.boards = [[], []]
    env.decks = [[card, {"name": "牌庫卡", "type": "follower",
                         "cost": 1, "atk": 1, "hp": 1,
                         "keywords": []}], []]
    env.active = 0
    env.cur_pp = [10, 10]; env.max_pp = [10, 10]; env.turn = 5
    watcher = {"name": "監視者", "type": "follower", "cost": 2,
               "atk": 2, "hp": 2, "keywords": [],
               "effects_v2": {"branches": [{
                   "trigger": "ally_follower_entered",
                   "actions": [{"action_type": "buff_self",
                                "value": 1, "secondary_value": 1,
                                "target": "self"}]}],
                   "keywords": [], "target_mode": "none"}}
    wf = Follower(watcher, summon_sick=False)
    env.boards[0] = [wf]
    return env, wf


def _pull(env):
    src = {"name": "拉怪來源", "type": "spell", "cost": 3,
           "effects_v2": {"branches": [{
               "trigger": "fanfare", "actions": [
                   {"action_type": "summon_from_deck", "value": 1,
                    "source": "deck", "filter_type": "follower",
                    "filter_cost_max": 2}]}],
               "keywords": [], "target_mode": "none"}}
    env.execute_compiled_branches(src, trigger="fanfare", owner=0)


class TestPullFromDeckEffects(unittest.TestCase):
    def _check(self, ctype):
        env, wf = _env({**PULLED, "type": ctype})
        _pull(env)
        pulled = [f for f in env.boards[0] if f.name == "被拉者"]
        self.assertEqual(len(pulled), 1, ctype)
        f = pulled[0]
        self.assertEqual((f.atk, f.hp), (3, 3))
        self.assertTrue(f.ward)
        self.assertTrue(f.can_attack)    # 突進
        self.assertFalse(f.can_face)
        # self_entered 抽牌；fanfare 打臉不觸發
        self.assertEqual([c["name"] for c in env.hands[0]],
                         ["牌庫卡"])
        self.assertEqual(env.hp[1], 20)
        self.assertEqual((wf.atk, wf.hp), (3, 3))  # ally entered
        self.assertEqual(env.rally_count[0], 1)

    def test_str_type(self):
        self._check("follower")

    def test_int_type(self):
        self._check(1)


if __name__ == "__main__":
    unittest.main()


class TestPullReducesDeck(unittest.TestCase):
    def test_deck_count_decreases_per_pull(self):
        env, _wf = _env({**PULLED, "type": "follower"})
        # 牌堆：被拉者＋牌庫卡＝2 張
        self.assertEqual(len(env.decks[0]), 2)
        _pull(env)
        self.assertEqual(len(env.decks[0]), 0)  # 拉1＋進場抽1
        self.assertNotIn("被拉者",
                         [c["name"] for c in env.decks[0]])
