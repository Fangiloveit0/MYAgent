# -*- coding: utf-8 -*-
"""線A4：必殺/吸血/疾馳/突進戰鬥結算稽核。

修：疾馳移除/暫時到期時未計入「到敵方回合結束」突進授予
（及反之），攻擊權誤清。鎖住：必殺0傷/障壁破壞、吸血
障壁不回/上限依實傷、疾馳突進進場合法性。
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


def _env():
    env = SVHeadlessEnv([], [], seed=4)
    env.hands = [[], []]; env.decks = [[], []]
    env.boards = [[], []]; env.active = 0; env.turn = 5
    env.cur_pp = [10, 10]; env.max_pp = [10, 10]
    env.hp = [15, 20]
    return env


def _f(name, atk, hp, kw=(), sick=False):
    return Follower({"name": name, "type": "follower", "cost": 2,
                     "atk": atk, "hp": hp, "keywords": list(kw)},
                    summon_sick=sick)


class TestBaneDrain(unittest.TestCase):
    def test_bane_zero_atk_barrier_both_die(self):
        env = _env()
        env.boards[0] = [_f("a", 0, 5, ["bane"])]
        env.boards[1] = [_f("d", 0, 5, ["barrier", "bane"])]
        env.step(128)
        self.assertEqual(env.boards, [[], []])

    def test_drain_barrier_no_heal_cap_actual(self):
        env = _env()
        env.boards[0] = [_f("a", 5, 5, ["drain"])]
        env.boards[1] = [_f("d", 1, 5, ["barrier"])]
        env.step(128)
        self.assertEqual(env.hp[0], 15)
        env = _env()
        d = _f("d", 1, 5); d.damage_cap = (4, 3)
        env.boards[0] = [_f("a", 5, 5, ["drain"])]
        env.boards[1] = [d]
        env.step(128)
        self.assertEqual((env.hp[0], d.hp), (20, 2))  # Step212 回復=攻擊力5

    def test_storm_rush_sick_legality(self):
        for kw, face, foll in ((["storm"], 1, 1),
                               (["rush"], 0, 1), ([], 0, 0)):
            env = _env()
            env.boards[0] = [_f("a", 2, 2, kw, sick=True)]
            env.boards[1] = [_f("d", 1, 1)]
            mask = env.get_legal_mask()
            self.assertEqual((mask[127], mask[128]),
                             (float(face), float(foll)))


class TestStormRushRemaining(unittest.TestCase):
    def test_remove_storm_rush_opp_end_remains(self):
        a = _f("a", 2, 2, sick=True)
        a.apply_keyword(
            "rush", duration="until_end_of_opponent_turn")
        a.apply_keyword("storm")
        a.remove_keyword("storm")
        self.assertEqual((a.can_attack, a.can_face),
                         (True, False))

    def test_temp_storm_expire_rush_opp_end_remains(self):
        a = _f("a", 2, 2, sick=True)
        a.apply_keyword(
            "rush", duration="until_end_of_opponent_turn")
        a.apply_keyword("storm", duration="until_end_of_turn")
        a.remove_temp_effects()
        self.assertEqual((a.can_attack, a.can_face),
                         (True, False))

    def test_temp_rush_expire_storm_opp_end_remains(self):
        a = _f("a", 2, 2, sick=True)
        a.apply_keyword(
            "storm", duration="until_end_of_opponent_turn")
        a.apply_keyword("rush", duration="until_end_of_turn")
        a.remove_temp_effects()
        self.assertEqual((a.can_attack, a.can_face),
                         (True, True))

    def test_both_temp_expire_no_attack(self):
        a = _f("a", 2, 2, sick=True)
        a.apply_keyword("storm", duration="until_end_of_turn")
        a.apply_keyword("rush", duration="until_end_of_turn")
        a.remove_temp_effects()
        self.assertEqual((a.can_attack, a.can_face),
                         (False, False))


if __name__ == "__main__":
    unittest.main()
