# -*- coding: utf-8 -*-
"""線C：倒數護符稽核。"""
import os, sys, types, unittest
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "sv_ai_v2"))
sys.path.insert(0, os.path.join(ROOT, "tests"))
for _n in ("cv2", "httpx", "imagehash", "keyboard"):
    sys.modules.setdefault(_n, types.ModuleType(_n))
_p = types.ModuleType("pydantic"); _p.BaseModel = object
_p.Field = lambda *a, **k: None; sys.modules.setdefault("pydantic", _p)
from module_2_simulator import SVHeadlessEnv  # noqa: E402


def _env():
    env = SVHeadlessEnv([], [], seed=7)
    env.hands = [[], []]; env.decks = [[], []]
    env.boards = [[], []]; env.active = 0; env.turn = 7
    env.cur_pp = [10, 10]; env.max_pp = [10, 10]
    return env


def _amulet(name, branches=None):
    return {"name": name, "type": "amulet", "cost": 2, "atk": 0,
            "hp": 0, "keywords": [],
            "effects_v2": {"branches": branches or [],
                           "keywords": [], "target_mode": "none"}}


class TestCountdownAudit(unittest.TestCase):
    def test_adjust_multi_expire_last_words_destroys_other(self):
        # 兩張同名倒數1護符，adjust -1：第一張歸零謝幕曲
        # 破壞第二張時，第二張不應再被調整/重複移除而崩潰
        env = _env()
        lw = [{"trigger": "last_words", "actions": [
            {"action_type": "destroy_amulet", "value": 1,
             "target": "all_my_followers"}]}]
        c1, c2 = _amulet("倒數護符", lw), _amulet("倒數護符", lw)
        env.amulet_entities[0] = [
            {"card": c1, "countdown": 1},
            {"card": c2, "countdown": 1}]
        env.amulet_count[0] = 2
        src = {"name": "加速", "type": "spell", "cost": 1,
               "effects_v2": {"branches": [{
                   "trigger": "fanfare", "actions": [
                       {"action_type": "adjust_countdown",
                        "value": -1, "filter_name": "倒數護符"}]}],
                   "keywords": [], "target_mode": "none"}}
        env.execute_compiled_branches(src, trigger="fanfare", owner=0)
        self.assertEqual(env.amulet_entities[0], [])

    def test_repeatable_act_stops_after_amulet_expires(self):
        # 可重複策動倒數-1：護符歸零消失後不應繼續策動扣PP
        env = _env()
        card = _amulet("策動倒數", [{
            "trigger": "act", "act_cost": 1, "act_repeatable": True,
            "actions": [{"action_type": "adjust_countdown",
                         "value": -1, "target": "self"}]},
            {"trigger": "last_words", "actions": [
                {"action_type": "dmg_face", "value": 3,
                 "target": "opp_leader"}]}])
        env.amulet_entities[0] = [{"card": card, "countdown": 1}]
        env.amulet_count[0] = 1
        done = env._try_act(card, owner=0)
        self.assertEqual(done, 1)
        self.assertEqual(env.cur_pp[0], 9)
        self.assertEqual(env.amulet_entities[0], [])


if __name__ == "__main__":
    unittest.main()


class TestCountdownBasics(unittest.TestCase):
    def test_tick_only_on_owner_turn_start(self):
        env = _env()
        card = _amulet("倒數二", [{"trigger": "last_words",
            "actions": [{"action_type": "dmg_face", "value": 2,
                         "target": "opp_leader"}]}])
        env.amulet_entities[0] = [{"card": card, "countdown": 2}]
        env.amulet_count[0] = 1
        env.decks = [[_amulet("牌")], [_amulet("牌")]]
        env.step(158)  # 結束自己回合 -> 敵方回合開始不遞減
        self.assertEqual(env.amulet_entities[0][0]["countdown"], 2)
        env.step(158)  # 敵方結束 -> 自己回合開始遞減
        self.assertEqual(env.amulet_entities[0][0]["countdown"], 1)

    def test_adjust_positive_and_permanent_emblem_untouched(self):
        env = _env()
        card = _amulet("倒數護符")
        env.amulet_entities[0] = [{"card": card, "countdown": 1}]
        env.amulet_count[0] = 1
        emb = {"name": "紋章：永續", "type": "amulet",
               "effects_v2": {"branches": [], "is_emblem": True}}
        env.emblems[0] = [emb]
        src = {"name": "延後", "type": "spell", "cost": 1,
               "effects_v2": {"branches": [{
                   "trigger": "fanfare", "actions": [
                       {"action_type": "adjust_countdown",
                        "value": 2, "filter_name": "倒數護符"},
                       {"action_type": "adjust_countdown",
                        "value": 1, "filter_name": "紋章"}]}],
                   "keywords": [], "target_mode": "none"}}
        env.execute_compiled_branches(src, trigger="fanfare", owner=0)
        self.assertEqual(env.amulet_entities[0][0]["countdown"], 3)
        self.assertEqual(env.emblems[0], [emb])
        self.assertNotIn("countdown", emb)
