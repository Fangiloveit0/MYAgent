"""線BH255：特徵 token tribes 補齊與名稱誤判修正。

查證（GameWith Type 欄）：骷髏士兵 Skeleton=Departed 死者、
怨靈 Ghost／腐臭的殭屍 Rotting Zombie=Departed、泥塵/守護者
巨像=Golem 巨像、懸絲人偶 Puppet=Puppetry 人偶、新綠的妖精
Springbloom Fairy=Pixie 妖精、鐵甲騎士 Steelclad Knight=
Officer 士兵、卓絕的創造物Ω=Artifact 創造物；蝙蝠 Bat Type="-" 無特徵。線JU255B更正:妖精官方CardList API cht 90011110 tribes[5]=妖精(GameWith Type="-"與官方不符,以官方為準)。勇烈的士兵特徵未查證，不補。
"""
import os
import sys
import types
import unittest

for _name in ("cv2", "httpx", "imagehash", "pyautogui", "mss",
              "pytesseract", "keyboard", "win32gui", "win32ui",
              "win32con"):
    sys.modules.setdefault(_name, types.ModuleType(_name))

sys.path.insert(0, os.path.join(os.path.dirname(__file__),
                                "..", "sv_ai_v2"))
from module_2_simulator import SVHeadlessEnv  # noqa: E402
from token_stats import build_token_stat_map, lookup_token  # noqa: E402


class TestTraitTokenTribes(unittest.TestCase):
    def test_map_tribes(self):
        expect = {"骷髏士兵": [6], "怨靈": [6], "腐臭的殭屍": [6],
                  "泥塵巨像": [12], "守護者巨像": [12],
                  "懸絲人偶": [15], "新綠的妖精": [5],
                  "鐵甲騎士": [2], "古老的創造物": [14],
                  "卓絕的創造物Ω": [14], "妖精": [5], "蝙蝠": []}  # JT255B官方API妖精tribes[5]
        for name, tribes in expect.items():
            self.assertEqual(lookup_token(name)["tribes"], tribes,
                             name)
        # BN255 查證 Type=空，明示 []
        self.assertEqual(lookup_token("勇烈的士兵")["tribes"], [])

    def test_trait_ok_no_name_false_positive(self):
        ok = SVHeadlessEnv._trait_ok
        skel = {"name": "骷髏士兵", "tribes": [6]}
        self.assertTrue(ok(skel, "死者"))
        self.assertFalse(ok(skel, "士兵"))
        fairy = {"name": "妖精", "tribes": [5]}
        self.assertTrue(ok(fairy, "妖精"))  # 線JV255 官方[5]
        self.assertTrue(ok({"name": "新綠的妖精", "tribes": [5]},
                           "妖精"))
        # 無 tribes 欄位舊資料維持名稱墊底
        self.assertTrue(ok({"name": "式神‧小紙人"}, "式神"))

    def test_summon_and_generated_carry_tribes(self):
        env = SVHeadlessEnv.__new__(SVHeadlessEnv)
        tpl = env._token_template(
            {"token_name": "骷髏士兵"}, 0, "", "衍生物")
        self.assertEqual((tpl["cost"], tpl["tribes"]), (0, [6]))
        tpl = env._token_template(
            {"token_name": "鐵甲騎士", "value": 2, "hp_value": 2},
            2, "", "衍生物")
        self.assertEqual(tpl["tribes"], [2])
        gen = env._generated_card({"token_name": "新綠的妖精"})
        self.assertEqual((gen["cost"], gen["tribes"],
                          gen["keywords"]), (2, [5], ["ward"]))
        gen = env._generated_card({"token_name": "妖精"})
        self.assertEqual(gen["tribes"], [5])  # JT255B官方API

    def test_card_pool_tribes_carried(self):
        cards = [{"name": "測試巨像", "type": "follower",
                  "atk": 2, "hp": 2, "cost": 1, "tribes": [12]}]
        stat_map, amb = build_token_stat_map(cards)
        self.assertEqual(amb, [])
        self.assertEqual(stat_map["測試巨像"]["tribes"], [12])


if __name__ == "__main__":
    unittest.main()
