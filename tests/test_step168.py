# -*- coding: utf-8 -*-
"""Step168：暫時沉默到期還原漏欄位稽核。

silence(until_end_of_turn) 會清除 ignore_ward/light_rune 並把
attack_count 歸 1，但 temp_silence_state 快照未存此三欄，
remove_temp_effects 到期還原後：ignore_ward/light_rune 永久
遺失；double/triple_attack 旗標還原但 attack_count 仍 1，
次回合實際只能攻擊 1 次（狀態不一致）。

修：快照補 ignore_ward/light_rune/attack_count；還原
attack_count 取快照與現值較大者，沉默期間新授予
double/triple 者不被覆寫。另 __init__ 沉默路徑補清
vanish_on_leave，與 silence() 一致。
"""
import os, sys, types, unittest
for _n in ("cv2", "httpx", "imagehash", "pyautogui", "mss",
           "pytesseract", "keyboard", "win32gui", "win32ui",
           "win32con"):
    sys.modules.setdefault(_n, types.ModuleType(_n))
_p = types.ModuleType("pydantic"); _p.BaseModel = object
_p.Field = lambda *a, **k: None; sys.modules.setdefault("pydantic", _p)
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..",
                                "sv_ai_v2"))
from module_2_simulator import Follower  # noqa: E402


def _card(v2=None, **kw):
    card = {"name": "測試者", "type": "follower", "cost": 3,
            "atk": 2, "hp": 2, "keywords": [],
            "effects_v2": {"branches": [], "keywords": []}}
    card["effects_v2"].update(v2 or {})
    card.update(kw)
    return card


class Step168Test(unittest.TestCase):
    def test_temp_silence_restores_ignore_ward_light_rune(self):
        f = Follower(_card({"ignore_ward": True,
                            "light_rune": True}))
        f.silence("until_end_of_turn")
        self.assertFalse(f.ignore_ward)
        self.assertFalse(f.light_rune)
        f.remove_temp_effects(own_turn_end=True)
        self.assertFalse(f.silenced)
        self.assertTrue(f.ignore_ward)
        self.assertTrue(f.light_rune)

    def test_temp_silence_restores_attack_count(self):
        f = Follower(_card({"double_attack": True}))
        self.assertEqual(f.attack_count, 2)
        f.silence("until_end_of_turn")
        self.assertEqual(f.attack_count, 1)
        f.remove_temp_effects(own_turn_end=True)
        self.assertTrue(f.double_attack)
        self.assertEqual(f.attack_count, 2)

    def test_temp_silence_restores_triple_attack_count(self):
        f = Follower(_card({"triple_attack": True}))
        self.assertEqual(f.attack_count, 3)
        f.silence("until_end_of_turn")
        f.remove_temp_effects(own_turn_end=True)
        self.assertTrue(f.triple_attack)
        self.assertEqual(f.attack_count, 3)

    def test_granted_during_temp_silence_survives_restore(self):
        f = Follower(_card())
        f.silence("until_end_of_turn")
        f.apply_keyword("ignore_ward")
        f.apply_keyword("double_attack")
        f.remove_temp_effects(own_turn_end=True)
        self.assertTrue(f.ignore_ward)
        self.assertTrue(f.double_attack)
        self.assertEqual(f.attack_count, 2)

    def test_permanent_silence_still_clears(self):
        f = Follower(_card({"ignore_ward": True,
                            "light_rune": True,
                            "double_attack": True}))
        f.silence()
        f.remove_temp_effects(own_turn_end=True)
        self.assertTrue(f.silenced)
        self.assertFalse(f.ignore_ward)
        self.assertFalse(f.light_rune)
        self.assertEqual(f.attack_count, 1)

    def test_clone_temp_silence_restores(self):
        f = Follower(_card({"ignore_ward": True,
                            "double_attack": True}))
        f.silence("until_end_of_turn")
        c = f.clone()
        c.remove_temp_effects(own_turn_end=True)
        self.assertTrue(c.ignore_ward)
        self.assertEqual(c.attack_count, 2)
        # 原體不受 clone 還原影響
        self.assertTrue(f.silenced)
        self.assertFalse(f.ignore_ward)

    def test_init_silenced_clears_vanish_on_leave(self):
        f = Follower(_card({"vanish_on_leave": True},
                           silenced=True))
        self.assertTrue(f.silenced)
        self.assertFalse(f.vanish_on_leave)


if __name__ == "__main__":
    unittest.main()
