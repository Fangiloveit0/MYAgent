# -*- coding: utf-8 -*-
"""Step198：數字類型證據/土之印、手牌增益回手還原、疾馳+雙重授予順序。"""
import os, sys, types, unittest
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "sv_ai_v2"))
sys.path.insert(0, os.path.join(ROOT, "tests"))
for _n in ("cv2", "httpx", "imagehash", "keyboard"):
    sys.modules.setdefault(_n, types.ModuleType(_n))
_p = types.ModuleType("pydantic"); _p.BaseModel = object
_p.Field = lambda *a, **k: None; sys.modules.setdefault("pydantic", _p)
from module_2_simulator import Follower, SVHeadlessEnv  # noqa: E402


def _card(name, ctype="follower"):
    return {"name": name, "type": ctype, "cost": 2, "atk": 2,
            "hp": 2, "keywords": [],
            "effects_v2": {"branches": [], "keywords": [],
                           "target_mode": "none"}}


def _env():
    env = SVHeadlessEnv([], [], seed=194)
    env.hands = [[], []]; env.decks = [[], []]
    env.boards = [[], []]; env.active = 0; env.turn = 7
    env.cur_pp = [10, 10]; env.max_pp = [10, 10]
    return env


class TestNumericEvidenceSigil(unittest.TestCase):
    def test_numeric_type_evidence_and_sigil(self):
        for t in (2, 3, "amulet"):
            ev = _card("神域的物證", t)
            self.assertTrue(SVHeadlessEnv._is_evidence_card(ev), t)
            sg = _card("大地之魔片", t)
            self.assertTrue(
                SVHeadlessEnv._is_earth_sigil_card(sg), t)
        self.assertFalse(SVHeadlessEnv._is_evidence_card(
            _card("神域的物證", 1)))
        self.assertFalse(SVHeadlessEnv._is_evidence_card(
            _card("神域的物證", 4)))


class TestHandBuffBounceReset(unittest.TestCase):
    def _act(self, atype, val=0, sec=0, kw=""):
        return {"action_type": atype, "value": val, "secondary_value": sec,
                "target": "none", "keyword": kw}

    def _branch_card(self, acts):
        c = _card("增益法術", "spell")
        c["effects_v2"]["branches"] = [
            {"trigger": "fanfare", "actions": acts}]
        return c

    def test_bounce_restores_hand_buff_and_keyword(self):
        env = _env()
        target = _card("手牌從者")
        env.hands[0] = [target]
        env.execute_compiled_branches(
            self._branch_card([self._act("buff_hand_follower", 2, 2),
                               self._act("gain_keyword_hand",
                                         kw="ward")]),
            trigger="fanfare", owner=0)
        self.assertEqual((target["atk"], target["hp"]), (4, 4))
        f = Follower(target, summon_sick=False)
        self.assertTrue(f.ward)
        env.boards[0] = [f]
        bounce = self._branch_card(
            [dict(self._act("bounce_follower", 1),
                  target="chosen_opp_follower")])
        # bounce 目標為敵方從者：改放敵方場上驗證回手還原
        env.boards[0] = []
        env.boards[1] = [f]
        env.hands[0] = []
        env.execute_compiled_branches(
            bounce, trigger="fanfare", owner=0, chosen_opp=0)
        self.assertEqual(len(env.hands[1]), 1)
        back = env.hands[1][0]
        self.assertEqual((back["atk"], back["hp"]), (2, 2))
        self.assertNotIn("ward", back.get("keywords") or [])


class TestStormDoubleOrder(unittest.TestCase):
    def test_storm_then_double_restores_face(self):
        c = _card("突進者")
        c["keywords"] = ["rush"]
        f = Follower(c, summon_sick=True)
        f.attacked_this_turn = True
        f.attacks_used = 1
        f.can_attack = False
        f.can_face = False
        f.apply_keyword("storm")
        self.assertFalse(f.can_face)
        f.apply_keyword("double_attack")
        self.assertTrue(f.can_attack)
        self.assertTrue(f.can_face)


if __name__ == "__main__":
    unittest.main()
