# -*- coding: utf-8 -*-
"""線O254：隨機生成池身分（filter_type 法術/護符/從者）。

隨機池生成卡原帶 1/1 體值（法術/護符亦然），compile 嵌入
hp_value 時明示法術甚至被翻成從者；compile 隨機分支不吃
費用限定詞（隨機3費法術落具名 token_name 佔位）。
"""
import os, sys, types, unittest
for _n in ("cv2", "httpx", "imagehash", "keyboard"):
    sys.modules.setdefault(_n, types.ModuleType(_n))
_p = types.ModuleType("pydantic"); _p.BaseModel = object
_p.Field = lambda *a, **k: None; sys.modules.setdefault("pydantic", _p)
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "sv_ai_v2"))
from compile_effects_llm import compile_with_local_heuristic as C  # noqa
from module_2_simulator import SVHeadlessEnv  # noqa


def _gen(act):
    return SVHeadlessEnv.__new__(SVHeadlessEnv)._generated_card(act)


def _acts(text):
    r = C(text)
    return r, [a for b in r["branches"] for a in b["actions"]]


class TestRandomPoolIdentity(unittest.TestCase):
    def test_spell_amulet_zero_stats(self):
        for act, typ, cost in (
                ({"filter_type": "spell"}, "spell", 1),
                ({"filter_type": "spell", "filter_cost": 3}, "spell", 3),
                ({"filter_type": "amulet", "filter_cost": 2}, "amulet", 2),
                ({"filter_type": "countdown_amulet", "filter_cost": 2},
                 "amulet", 2),
                ({"filter_type": "spell", "filter_cost_max": 3},
                 "spell", 3)):
            g = _gen(act)
            self.assertEqual((g["type"], g["cost"], g["atk"], g["hp"]),
                             (typ, cost, 0, 0), act)

    def test_embedded_hp_does_not_flip_spell(self):
        g = _gen({"filter_type": "spell", "hp_value": 2,
                  "secondary_value": 1})
        self.assertEqual((g["type"], g["atk"], g["hp"]),
                         ("spell", 0, 0))

    def test_compile_random_pool_cost_qualifiers(self):
        cases = [
            ("入場曲 將1張隨機法術加入手牌。", "spell", {}),
            ("入場曲 將1張隨機3費法術加入手牌。", "spell",
             {"filter_cost": 3}),
            ("入場曲 將1張3費法術加入手牌。", "spell",
             {"filter_cost": 3}),
            ("入場曲 將1張隨機2費護符加入手牌。", "amulet",
             {"filter_cost": 2}),
            ("入場曲 生成隨機1張5費從者加入手牌。", "follower",
             {"filter_cost": 5}),
            ("入場曲 將1張費用為2至4的隨機從者加入手牌。",
             "follower", {"filter_cost_min": 2, "filter_cost_max": 4}),
            ("入場曲 將2張隨機費用為3以下的護符加入手牌。",
             "amulet", {"filter_cost_max": 3}),
        ]
        for text, typ, costs in cases:
            r, a = _acts(text)
            self.assertFalse(r.get("needs_llm"), text)
            self.assertEqual(len(a), 1, text)
            self.assertEqual(a[0]["action_type"], "add_to_hand")
            self.assertEqual(a[0].get("filter_type"), typ, text)
            self.assertNotIn("token_name", a[0], text)
            for k, v in costs.items():
                self.assertEqual(a[0].get(k), v, text)
            g = _gen(a[0])
            self.assertEqual(g["type"], typ, text)
            if typ != "follower":
                self.assertEqual((g["atk"], g["hp"]), (0, 0), text)


if __name__ == "__main__":
    unittest.main()
