# -*- coding: utf-8 -*-
"""線H33 compile 端 add_to_hand 身分遺失三路徑。

- 官方『X』引號原 token_name 含引號查表必 miss；
  「增加N張『X』到自己的手牌中」原整段無動作。
- 「將1張1費法術加入手牌」無「的」原誤作具名生成，
  token_name=「1費法術」，sim 預設 1費1/1 從者。
- fill_token_stats 原在套人工覆寫前執行，覆寫的具名
  add_to_hand 永遠補不到身材/費用；補套路徑亦不 fill。
未知具名（天劍的深淵）仍只標 needs_llm 不臆測身分：
compile 端無卡池法術身分表，此為已知邊界。
"""
import os, sys, types, unittest
for _n in ("cv2", "httpx", "imagehash", "keyboard"):
    sys.modules.setdefault(_n, types.ModuleType(_n))
_p = types.ModuleType("pydantic"); _p.BaseModel = object
_p.Field = lambda *a, **k: None; sys.modules.setdefault("pydantic", _p)
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "sv_ai_v2"))
from compile_effects_llm import (  # noqa
    compile_with_local_heuristic as C, fill_token_stats,
    process_single_card, _apply_overrides_to_db)


def acts(text):
    r = C(text, "測試", "follower")
    return [a for b in r.get("branches", []) for a in b["actions"]], \
        r.get("needs_llm")


class TestH33(unittest.TestCase):
    def test_official_quote_and_increase_phrasing(self):
        for t in ("入場曲 增加1張『妖精』到自己的手牌中。",
                  "入場曲 將1張『妖精』加入自己的手牌。",
                  "入場曲 增加2張「妖精」加入自己的手牌。",
                  "入場曲 將《妖精》1張加入自己的手牌。"):
            a, needs = acts(t)
            self.assertFalse(needs, t)
            self.assertEqual(len(a), 1, t)
            self.assertEqual(a[0]["token_name"], "妖精", t)
            self.assertEqual(
                (a[0]["secondary_value"], a[0]["hp_value"],
                 a[0]["filter_cost"]), (1, 1, 1), t)
        a, _ = acts("入場曲 增加2張「妖精」加入自己的手牌。")
        self.assertEqual(a[0]["value"], 2)

    def test_unknown_named_still_needs_llm_no_guess(self):
        a, needs = acts("入場曲 增加1張『天劍的深淵』到自己的手牌中。")
        self.assertTrue(needs)
        self.assertEqual(a[0]["token_name"], "天劍的深淵")
        self.assertNotIn("filter_type", a[0])  # 不臆測法術身分

    def test_bare_cost_type_generic_not_named(self):
        cases = [
            ("入場曲 將1張1費法術加入自己的手牌。", "spell", 1),
            ("入場曲 將1張0費法術加入自己的手牌。", "spell", 0),
            ("入場曲 將1張2費護符加入自己的手牌。", "amulet", 2),
            ("入場曲 將1張3費倒數護符加入自己的手牌。",
             "countdown_amulet", 3),
            ("入場曲 增加1張二費從者到自己的手牌中。", "follower", 2),
        ]
        for t, ftype, cost in cases:
            a, needs = acts(t)
            if "倒數" not in t:  # 倒數詞殘渣標記為既有行為
                self.assertFalse(needs, t)
            self.assertEqual(a[0]["filter_type"], ftype, t)
            self.assertEqual(a[0]["filter_cost"], cost, t)
            self.assertNotIn("token_name", a[0], t)
        a, _ = acts("入場曲 將1張1費法術加入自己的手牌。")
        self.assertEqual(a[0]["generated_cost"], 1)

    def test_fill_after_override(self):
        entry = {"names": ["測試卡"], "source": "test",
                 "effects": {"branches": [
                     {"trigger": "fanfare", "actions": [
                         {"action_type": "add_to_hand", "value": 1,
                          "source": "generated",
                          "token_name": "妖精"}]}]}}
        card = {"card_id": "x1", "name": "測試卡", "type": "follower",
                "cost": 2, "skill_text": "【入場曲】抽1張牌。",
                "keywords": []}
        _cid, out, err = process_single_card(
            "x1", dict(card), "local", "", None, [entry])
        self.assertIsNone(err)
        a = out["effects_v2"]["branches"][0]["actions"][0]
        self.assertEqual(
            (a["secondary_value"], a["hp_value"], a["filter_cost"]),
            (1, 1, 1))
        # 空卡文覆寫路徑同步
        card2 = dict(card, skill_text="")
        _cid, out2, err2 = process_single_card(
            "x1", card2, "local", "", None, [entry])
        self.assertIsNone(err2)
        a2 = out2["effects_v2"]["branches"][0]["actions"][0]
        self.assertEqual((a2["secondary_value"], a2["hp_value"]), (1, 1))
        # 補套路徑 + 冪等
        db = {"x1": {"card_id": "x1", "name": "測試卡",
                     "effects_v2": {"branches": []},
                     "needs_llm": True}}
        self.assertEqual(_apply_overrides_to_db(db, [entry]), 1)
        a3 = db["x1"]["effects_v2"]["branches"][0]["actions"][0]
        self.assertEqual((a3["secondary_value"], a3["hp_value"]), (1, 1))
        self.assertEqual(_apply_overrides_to_db(db, [entry]), 0)

    def test_fill_keeps_explicit_atk(self):
        comp = {"branches": [{"actions": [
            {"action_type": "add_to_hand", "value": 1,
             "secondary_value": 3, "token_name": "妖精"}]}]}
        fill_token_stats(comp)
        a = comp["branches"][0]["actions"][0]
        self.assertEqual(a["secondary_value"], 3)
        self.assertNotIn("hp_value", a)


if __name__ == "__main__":
    unittest.main()
