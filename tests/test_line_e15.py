# -*- coding: utf-8 -*-
"""線E15 疾馳/突進/守護關鍵字稽核。"""
import os, sys, types, unittest
for _n in ("cv2", "httpx", "imagehash", "keyboard"):
    sys.modules.setdefault(_n, types.ModuleType(_n))
_p = types.ModuleType("pydantic"); _p.BaseModel = object
_p.Field = lambda *a, **k: None; sys.modules.setdefault("pydantic", _p)
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "sv_ai_v2"))
from module_2_simulator import Follower  # noqa

def mk(kw):
    return Follower({"name": "x", "atk": 2, "hp": 2,
                     "keywords": kw}, summon_sick=True)

class TestE15(unittest.TestCase):
    def test_remove_both_innate_storm_rush(self):
        f = mk(["storm", "rush"])
        f.remove_keyword("rush")
        self.assertTrue(f.can_attack); self.assertTrue(f.can_face)
        f.remove_keyword("storm")
        self.assertFalse(f.can_attack); self.assertFalse(f.can_face)

    def test_next_end_rush_survives_storm_removal(self):
        f = mk(["storm"])
        f.apply_keyword("rush", "until_next_turn_end")
        f.remove_keyword("storm")
        self.assertTrue(f.can_attack); self.assertFalse(f.can_face)

    def test_silenced_then_storm_double_restores_face(self):
        f = mk([]); f.silence(); f.apply_keyword("storm")
        self.assertTrue(f.can_face)
        f.attacks_used = 1; f.can_attack = False
        f.can_face = False; f.attacked_this_turn = True
        f.apply_keyword("double_attack")
        self.assertTrue(f.can_attack); self.assertTrue(f.can_face)

    def test_silenced_perm_ward_survives_temp_expiry(self):
        f = mk([]); f.silence(); f.apply_keyword("ward")
        f.apply_keyword("ward", "until_end_of_turn")
        f.remove_temp_effects(own_turn_end=True)
        self.assertTrue(f.ward)

    def test_rush_only_entered_cannot_face(self):
        f = mk(["rush"])
        self.assertTrue(f.can_attack); self.assertFalse(f.can_face)

if __name__ == "__main__":
    unittest.main()
