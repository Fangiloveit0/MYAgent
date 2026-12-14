# -*- coding: utf-8 -*-
"""Step166：暫時授予關鍵字到期誤清常駐授予稽核。

remove_temp_effects 的 innate 判定原只看卡面 keywords：
常駐授予（效果授予/進化形態 evo_keywords）後再獲同關鍵字
「本回合」授予，回合結束到期會把常駐的一併清掉（守護/
雙重攻擊/不能攻擊等皆然，授予順序互換亦然）。另「本回合」
與「到敵方回合結束」同關鍵字並存時，先本回合授予者到期
誤清敵方回合授予。

修：Follower.perm_keywords 登記常駐授予（apply_keyword 無
duration，含 _apply_evo_form），到期 innate 含此清單；本回合
到期時同關鍵字另有 opp_end 授予不清。明確移除/沉默/障壁
消耗/潛行解除同步清登記，暫時沉默快照還原，clone 跟隨。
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
from module_2_simulator import SVHeadlessEnv, Follower  # noqa: E402


def _card(kw=None, evo=None):
    return {"name": "測試者", "type": "follower", "cost": 3,
            "atk": 2, "hp": 2, "keywords": kw or [],
            "effects_v2": {"branches": [], "keywords": kw or [],
                           "evo_keywords": evo or []}}


class Step166Test(unittest.TestCase):
    def test_perm_then_temp_ward_survives_expiry(self):
        f = Follower(_card())
        f.apply_keyword("ward")
        f.apply_keyword("ward", "until_end_of_turn")
        f.remove_temp_effects(own_turn_end=True)
        self.assertTrue(f.ward)

    def test_temp_then_perm_ward_survives_expiry(self):
        f = Follower(_card())
        f.apply_keyword("ward", "until_end_of_turn")
        f.apply_keyword("ward")
        f.remove_temp_effects(own_turn_end=True)
        self.assertTrue(f.ward)

    def test_evo_keyword_survives_temp_expiry(self):
        env = SVHeadlessEnv([], [], seed=166)
        f = Follower(_card(evo=["ward"]))
        f.evolved = True
        env._apply_evo_form(f)
        self.assertTrue(f.ward)
        f.apply_keyword("ward", "until_end_of_turn")
        f.remove_temp_effects(own_turn_end=True)
        self.assertTrue(f.ward)

    def test_temp_plus_opp_end_same_keyword(self):
        f = Follower(_card())
        f.apply_keyword("cannot_attack", "until_end_of_turn")
        f.apply_keyword("cannot_attack",
                        "until_end_of_opponent_turn")
        # 授予者回合結束（非持有者）：opp_end 授予仍生效
        f.remove_temp_effects(own_turn_end=False)
        self.assertTrue(f.cannot_attack)
        # 持有者回合結束：到期清除
        f.remove_temp_effects(own_turn_end=True)
        self.assertFalse(f.cannot_attack)

    def test_perm_double_attack_survives_temp_expiry(self):
        f = Follower(_card())
        f.apply_keyword("double_attack")
        f.apply_keyword("double_attack", "until_end_of_turn")
        f.remove_temp_effects(own_turn_end=True)
        self.assertTrue(f.double_attack)
        self.assertEqual(f.attack_count, 2)

    def test_temp_only_still_expires(self):
        f = Follower(_card())
        f.apply_keyword("ward", "until_end_of_turn")
        f.remove_temp_effects(own_turn_end=True)
        self.assertFalse(f.ward)

    def test_remove_keyword_clears_perm_registration(self):
        f = Follower(_card())
        f.apply_keyword("ward")
        f.remove_keyword("ward")
        self.assertFalse(f.ward)
        f.apply_keyword("ward", "until_end_of_turn")
        f.remove_temp_effects(own_turn_end=True)
        self.assertFalse(f.ward)

    def test_barrier_consumed_then_temp_expires(self):
        env = SVHeadlessEnv([], [], seed=166)
        env.boards = [[], []]
        f = Follower(_card())
        f.apply_keyword("barrier")
        env.boards[0].append(f)
        dealt = env._damage_follower(0, f, 3)
        self.assertEqual(dealt, 0)
        self.assertFalse(f.barrier)
        f.apply_keyword("barrier", "until_end_of_turn")
        f.remove_temp_effects(own_turn_end=True)
        self.assertFalse(f.barrier)

    def test_ambush_lost_then_temp_expires(self):
        f = Follower(_card())
        f.apply_keyword("ambush")
        f.lose_ambush()
        f.apply_keyword("ambush", "until_end_of_turn")
        f.remove_temp_effects(own_turn_end=True)
        self.assertFalse(f.ambush)

    def test_temp_silence_restores_perm(self):
        f = Follower(_card())
        f.apply_keyword("ward")
        f.silence(duration="until_end_of_turn")
        self.assertFalse(f.ward)
        f.remove_temp_effects(own_turn_end=True)
        self.assertFalse(f.silenced)
        self.assertTrue(f.ward)
        # 還原後常駐登記仍在：再獲本回合守護到期不誤清
        f.apply_keyword("ward", "until_end_of_turn")
        f.remove_temp_effects(own_turn_end=True)
        self.assertTrue(f.ward)

    def test_clone_carries_perm(self):
        f = Follower(_card())
        f.apply_keyword("ward")
        g = f.clone()
        g.apply_keyword("ward", "until_end_of_turn")
        g.remove_temp_effects(own_turn_end=True)
        self.assertTrue(g.ward)
        self.assertEqual(f.perm_keywords, ["ward"])


if __name__ == "__main__":
    unittest.main()
