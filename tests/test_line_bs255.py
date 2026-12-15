"""線BS255：Assailant（獵境者）等特徵編號稽核。

官方 CardList API 實測（2026-12-15）：
- 獵境者 tribes [19]：10614120 古老天槍‧賽瑟妮特、
  90014330 天槍的深淵、10624120 古老天劍‧伊朵梅塔。
  卡名不含「獵境」，原 _trait_ok 名稱子字串判定漏判，
  暗黑次元（10603210）「非獵境者從者2傷」會誤傷獵境者。
- 雷維翁 tribes [4]：10124110 阿爾貝爾、10123110 傑諾。
- Luminous tribes [3]：10122110 等光輝騎士系（cht 標籤未查證）。
"""
import os
import sys
import types
import unittest

for _name in ("cv2", "httpx", "imagehash", "pyautogui", "mss",
              "pytesseract", "keyboard", "win32gui", "win32ui",
              "win32con"):
    sys.modules.setdefault(_name, types.ModuleType(_name))
_pydantic = types.ModuleType("pydantic")
_pydantic.BaseModel = object
_pydantic.Field = lambda *args, **kwargs: None
sys.modules.setdefault("pydantic", _pydantic)
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "sv_ai_v2"))

from module_2_simulator import SVHeadlessEnv as ShadowverseEnv  # noqa: E402


def _card(name, tribes):
    return {"name": name, "tribes": tribes, "type": "follower"}


class TestTraitTribesBS255(unittest.TestCase):
    def test_encroacher_by_tribe_19(self):
        # 名稱不含獵境，靠 tribes [19] 判定
        self.assertTrue(ShadowverseEnv._trait_ok(
            _card("古老天槍‧賽瑟妮特", [19]), "獵境者"))
        self.assertTrue(ShadowverseEnv._trait_ok(
            _card("古老天劍‧伊朵梅塔", [19]), "獵境者"))
        self.assertTrue(ShadowverseEnv._trait_ok(
            _card("天槍的深淵", [19]), "Encroacher"))
        self.assertTrue(ShadowverseEnv._trait_ok(
            _card("天槍的深淵", [19]), "Assailant"))

    def test_non_encroacher_not_matched(self):
        self.assertFalse(ShadowverseEnv._trait_ok(
            _card("普通從者", [0]), "獵境者"))
        self.assertFalse(ShadowverseEnv._trait_ok(
            _card("神域的物證", [21]), "獵境者"))
        # 無 tribes 資料時維持名稱回退，不臆測
        self.assertFalse(ShadowverseEnv._trait_ok(
            _card("古老天槍‧賽瑟妮特", []), "獵境者"))
        self.assertTrue(ShadowverseEnv._trait_ok(
            _card("獵境的使者", [0]), "獵境者"))

    def test_levin_and_luminous(self):
        self.assertTrue(ShadowverseEnv._trait_ok(
            _card("雷維翁迅雷‧阿爾貝爾", [4]), "雷維翁"))
        self.assertTrue(ShadowverseEnv._trait_ok(
            _card("某騎士", [4]), "Levin"))
        self.assertTrue(ShadowverseEnv._trait_ok(
            _card("某騎士", [3]), "Luminous"))
        self.assertFalse(ShadowverseEnv._trait_ok(
            _card("某騎士", [2]), "Luminous"))

    def test_existing_traits_unchanged(self):
        self.assertTrue(ShadowverseEnv._trait_ok(
            _card("神域的物證", [21]), "證據"))
        self.assertTrue(ShadowverseEnv._trait_ok(
            _card("式神‧貴人", [13]), "式神"))
        self.assertFalse(ShadowverseEnv._trait_ok(
            _card("普通從者", [19]), "證據"))


if __name__ == "__main__":
    unittest.main()
