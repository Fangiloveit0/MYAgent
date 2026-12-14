# -*- coding: utf-8 -*-
"""線E21：疾馳/突進二輪。

修：compile「給予自己【疾馳】」與移除/失去多關鍵字第二個起
誤作常駐；sim 本回合進化者失去疾馳/突進或暫時授予到期誤失
攻擊從者權；已在場者暫時疾馳/突進到期誤清攻擊/打臉權。
"""
import os, sys, types, unittest
for _n in ("cv2", "httpx", "imagehash", "keyboard"):
    sys.modules.setdefault(_n, types.ModuleType(_n))
_p = types.ModuleType("pydantic"); _p.BaseModel = object
_p.Field = lambda *a, **k: None; sys.modules.setdefault("pydantic", _p)
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "sv_ai_v2"))
from compile_effects_llm import compile_with_local_heuristic as C  # noqa
from module_2_simulator import SVHeadlessEnv, Follower  # noqa


def _acts(r):
    return [(a["action_type"], a.get("keyword"), a.get("target"))
            for b in r["branches"] for a in b["actions"]]


def _f(kw=(), sick=False):
    return Follower({"name": "x", "type": "follower", "cost": 2,
                     "atk": 2, "hp": 9, "keywords": list(kw),
                     "effects_v2": {"branches": [],
                                    "keywords": list(kw)}},
                    summon_sick=sick)


def _env(board):
    e = SVHeadlessEnv([], [], seed=21)
    e.hands = [[], []]
    e.decks = [[{"name": "d", "type": "spell", "cost": 1}],
               [{"name": "d", "type": "spell", "cost": 1}]]
    e.boards = board; e.active = 0; e.turn = 5
    e.cur_pp = [10, 10]; e.max_pp = [10, 10]
    e.hp = [20, 20]; e.ep = [2, 2]; e.sep = [2, 2]
    return e


class TestE21(unittest.TestCase):
    def test_compile_self_grant_not_innate(self):
        for t in ("入場曲 給予自己【疾馳】",
                  "進化時 給予自己【疾馳】",
                  "入場曲 給予自身【疾馳】與【守護】"):
            r = C(t)
            self.assertEqual(r["keywords"], [], t)
        r = C("【疾馳】\n入場曲 給予自己【守護】")
        self.assertEqual(r["keywords"], ["storm"])
        self.assertEqual(_acts(r),
                         [("gain_keyword", "ward", "self")])

    def test_compile_remove_multi_not_innate(self):
        r = C("入場曲 使1個敵方從者失去【疾馳】、【突進】與【守護】")
        self.assertEqual(r["keywords"], [])
        self.assertEqual(
            _acts(r),
            [("remove_keyword", k, "chosen_opp_follower")
             for k in ("storm", "rush", "ward")])
        r = C("入場曲 移除1個敵方從者的【疾馳】與【突進】")
        self.assertEqual(r["keywords"], [])

    def test_evolved_lose_storm_still_attacks_follower(self):
        a = _f(["storm"], sick=True); a.entered_this_turn = True
        e = _env([[a], [_f()]])
        e.step(117)  # 進化
        a.remove_keyword("storm")
        self.assertTrue(a.can_attack)
        self.assertFalse(a.can_face)
        self.assertEqual(e.get_legal_mask()[128], 1.0)
        self.assertEqual(e.get_legal_mask()[127], 0.0)

    def test_temp_expiry_old_follower_keeps_rights(self):
        for kw in ("storm", "rush"):
            a = _f()
            a.apply_keyword(kw, duration="until_end_of_turn")
            a.remove_temp_effects(own_turn_end=True)
            self.assertTrue(a.can_attack, kw)
            self.assertTrue(a.can_face, kw)

    def test_temp_expiry_entered_and_evolved(self):
        # 本回合進場未進化：到期失去攻擊權（不回歸）
        a = _f(sick=True); a.entered_this_turn = True
        a.apply_keyword("storm", duration="until_end_of_turn")
        a.remove_temp_effects(own_turn_end=True)
        self.assertFalse(a.can_attack)
        self.assertFalse(a.can_face)
        # 本回合進化：到期仍可攻擊從者、不可打臉
        b = _f(sick=True); b.entered_this_turn = True
        e = _env([[b], [_f()]])
        e.step(117)
        b.apply_keyword("storm", duration="until_end_of_turn")
        b.remove_temp_effects(own_turn_end=True)
        self.assertTrue(b.can_attack)
        self.assertFalse(b.can_face)


if __name__ == "__main__":
    unittest.main()
