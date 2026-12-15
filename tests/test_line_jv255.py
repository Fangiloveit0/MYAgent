# -*- coding: utf-8 -*-
"""線JV255：主動稽核 10010+暴風噴射+生成 token（官方 API
cht 2026-12-15 實抓逐張對照）發現並修復：
1. 爆能段換行起段原切段失敗，基礎效果被 enhance 門檻吞掉
   （搬遷工房未爆能召喚0張、冰錐蜥蜴未爆能0傷）；
   「由原本的N次/張轉變為M」原無承載。
2. 孤高的鍛鍊指定目標遺失（target_mode=none、障壁誤授自身）。
3. token 身分：亡命者的槍擊官方1費 identity 缺 cost；
   天劍/黃金loot/閃耀金幣/滄海虎鯨 card_id 未填；閃耀金幣
   override 重複2筆；妖精 tribes 誤標 []（官方[5]）；
   懸絲人偶/費心的雜役召喚複本缺 effects；壯麗大神隼等
   7 種生成 token 缺表（召喚缺關鍵字/費用）。
"""
import json, os, sys, types, unittest
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "sv_ai_v2"))
for _n in ("cv2", "httpx", "imagehash", "keyboard"):
    sys.modules.setdefault(_n, types.ModuleType(_n))
_p = types.ModuleType("pydantic"); _p.BaseModel = object
_p.Field = lambda *a, **k: None; sys.modules.setdefault("pydantic", _p)
from compile_effects_llm import compile_card_rule_based  # noqa: E402
from effect_overrides import find_override_by_name  # noqa: E402
from token_stats import lookup_token  # noqa: E402


def _compile(text, name="測試", typ=4):
    return compile_card_rule_based(
        {"name": name, "type": typ, "skill_text": text})


class TestEnhanceNewlineSegment(unittest.TestCase):
    def test_workshop_base_summon_not_swallowed(self):
        out = _compile("召喚3張『泥塵巨像』到自己的戰場上。\n"
                       "【爆能強化_8】使其獲得【疾馳】。")
        self.assertFalse(out["needs_llm"], out["unparsed_segments"])
        base, enh = out["branches"]
        self.assertEqual(base["condition_type"], "none")
        self.assertEqual(base["actions"][0]["secondary_value"], 3)
        self.assertEqual((enh["condition_type"],
                          enh["condition_threshold"]), ("enhance", 8))
        self.assertEqual(enh["actions"][0]["target"],
                         "just_summoned_all")

    def test_lizard_repeat_transform(self):
        out = _compile(
            "【入場曲】發動1次「隨機給予1張敵方戰場上的從者卡"
            "3點傷害」。\n【爆能強化_7】由原本的1次轉變為3次。"
            "使這張卡片+5/+5。", typ=1)
        self.assertFalse(out["needs_llm"], out["unparsed_segments"])
        base, enh = out["branches"]
        self.assertEqual((base["condition_type"],
                          base["condition_threshold"]),
                         ("enhance_below", 7))
        self.assertEqual(len(base["actions"]), 1)
        dmg = [a for a in enh["actions"]
               if a["action_type"] == "dmg_follower"]
        self.assertEqual(len(dmg), 3)
        self.assertTrue(any(a["action_type"] == "buff_self"
                            for a in enh["actions"]))

    def test_summon_count_transform(self):
        out = _compile("召喚1張『鐵甲騎士』到自己的戰場上。"
                       "使其獲得【守護】。\n"
                       "【爆能強化_6】由原本的1張轉變為5張。")
        self.assertFalse(out["needs_llm"], out["unparsed_segments"])
        base, enh = out["branches"]
        self.assertEqual(base["condition_type"], "enhance_below")
        self.assertEqual(enh["actions"][0]["secondary_value"], 5)


class TestChosenMyTarget(unittest.TestCase):
    def test_lone_training(self):
        out = _compile("指定1張自己戰場上的從者卡。"
                       "使其+2/+2並獲得【障壁】。")
        self.assertEqual(out["target_mode"], "my_follower")
        acts = out["branches"][0]["actions"]
        self.assertEqual([a["target"] for a in acts],
                         ["chosen_my_follower"] * 2)


class TestTokenIdentity(unittest.TestCase):
    def test_desperado_cost_official(self):
        e = find_override_by_name("亡命者的槍擊")
        self.assertEqual(e["identity"], {"type": "spell", "cost": 1})
        self.assertEqual(e["card_ids"], [90024330])

    def test_token_card_ids_and_no_duplicate(self):
        path = os.path.join(ROOT, "sv_ai_v2", "effect_overrides.json")
        entries = json.load(open(path, encoding="utf-8"))["overrides"]
        self.assertEqual(len(entries), 474)
        coins = [e for e in entries if "閃耀的金幣" in e["names"]]
        self.assertEqual(len(coins), 1)
        for name, cid in (("天劍的深淵", 90024320),
                          ("閃耀的金幣", 90021350),
                          ("黃金短劍", 90021310),
                          ("黃金之杯", 90021320),
                          ("黃金之靴", 90021330),
                          ("滄海虎鯨", 90041130)):
            self.assertEqual(
                find_override_by_name(name)["card_ids"], [cid], name)

    def test_token_stats_official(self):
        self.assertEqual(lookup_token("妖精")["tribes"], [5])
        self.assertEqual(lookup_token("天晶的魔手")["tribes"], [19])
        self.assertEqual(
            lookup_token("改良型‧懸絲人偶")["tribes"], [15])
        for name, cost, atk, hp, kw in (
                ("壯麗大神隼", 6, 4, 4, "storm"),
                ("娜哈特的私兵", 3, 4, 4, None),
                ("熾炎幼龍", 1, 1, 1, "intimidate"),
                ("異形", 2, 4, 1, "rush"),
                ("神祕的創造物", 3, 4, 5, "ward"),
                ("聖炎猛虎", 4, 4, 4, "rush"),
                ("群狼的侍奉者", 7, 4, 3, "rush")):
            hit = lookup_token(name)
            self.assertIsNotNone(hit, name)
            self.assertEqual((hit["cost"], hit["atk"], hit["hp"]),
                             (cost, atk, hp), name)
            if kw:
                self.assertIn(kw, hit["keywords"], name)

    def test_summoned_copy_effects(self):
        puppet = lookup_token("懸絲人偶")["effects_v2"]["branches"]
        self.assertEqual(puppet[0]["trigger"], "opp_end_of_turn")
        servant = lookup_token("費心的雜役")["effects_v2"]["branches"]
        self.assertEqual({b["trigger"] for b in servant},
                         {"fanfare", "amulet_act"})


if __name__ == "__main__":
    unittest.main()
