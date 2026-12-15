# -*- coding: utf-8 -*-
"""線D254 add_to_deck compile：具名/通用句式解析。

原 compile 從不產 add_to_deck，「增加『X』到牌堆」整段
無動作 needs_llm；sim 執行端早已支援（生成入自己牌堆
並洗牌）。本線補 compile 端，與 sim 欄位對齊。
"""
import os, sys, types, unittest
for _n in ("cv2", "httpx", "imagehash", "keyboard"):
    sys.modules.setdefault(_n, types.ModuleType(_n))
_p = types.ModuleType("pydantic"); _p.BaseModel = object
_p.Field = lambda *a, **k: None; sys.modules.setdefault("pydantic", _p)
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "sv_ai_v2"))
from compile_effects_llm import compile_with_local_heuristic as C  # noqa
from module_2_simulator import SVHeadlessEnv  # noqa


def acts(text):
    r = C(text, "測試", "follower")
    return ([a for b in r.get("branches", [])
             for a in b.get("actions", [])], r.get("needs_llm"))


class TestD254(unittest.TestCase):
    def test_named_quote_variants(self):
        for text, num in (
                ("入場曲：將1張「妖精」洗入牌堆。", 1),
                ("入場曲：增加『妖精』2張到牌堆。", 2),
                ("入場曲：將《妖精》加入自己的牌組。", 1),
                ("入場曲：增加兩張妖精到牌堆。", 2)):
            a, nl = acts(text)
            self.assertEqual(len(a), 1, text)
            self.assertEqual(a[0]["action_type"], "add_to_deck", text)
            self.assertEqual(a[0]["value"], num, text)
            self.assertEqual(a[0]["token_name"], "妖精", text)
            self.assertEqual(a[0]["hp_value"], 1, text)
            self.assertFalse(nl, text)

    def test_named_unknown_marks_needs_llm(self):
        a, nl = acts("入場曲：增加1張『天劍的深淵』到自己的牌堆中。")
        self.assertEqual(a[0]["action_type"], "add_to_deck")
        self.assertEqual(a[0]["token_name"], "天劍的深淵")
        self.assertTrue(nl)  # 身分不明明示，不靜默佔位

    def test_generic_type_cost(self):
        a, nl = acts("入場曲：將2張3費法術加入牌組。")
        self.assertEqual((a[0]["filter_type"], a[0]["filter_cost"],
                          a[0]["value"]), ("spell", 3, 2))
        self.assertFalse(nl)
        a, nl = acts("入場曲：增加1張0費法術到牌堆。")
        self.assertEqual(a[0]["filter_cost"], 0)  # 0費不被丟棄
        a, _ = acts("入場曲：增加3張費用為2以下的從者到牌堆。")
        self.assertEqual((a[0]["filter_type"],
                          a[0]["filter_cost_max"]), ("follower", 2))
        a, _ = acts("入場曲：增加1張倒數護符到牌堆。")
        self.assertEqual(a[0]["filter_type"], "countdown_amulet")

    def test_same_name_and_enemy_deck_marked(self):
        a, nl = acts("入場曲：增加10張同名到牌堆。")
        self.assertEqual((a[0]["action_type"], a[0]["value"],
                          a[0]["source"]),
                         ("add_to_deck", 10, "copy_self"))
        self.assertTrue(nl)  # compile 無執行卡名可填
        a, nl = acts("入場曲：增加1張『妖精』到敵方牌堆中。")
        self.assertEqual(a[0]["action_type"], "add_to_deck")
        self.assertTrue(nl)  # sim 無 side 承載，不靜默歸自己

    def test_no_false_positive(self):
        a, _ = acts("入場曲：從牌組中將1張從者卡加入手牌。")
        self.assertEqual([x["action_type"] for x in a], ["tutor"])
        a, _ = acts("入場曲：將牌組最上方的2張卡片加入手牌。")
        self.assertEqual([x["action_type"] for x in a], ["draw"])

    def test_sim_execution_alignment(self):
        a, _ = acts("入場曲：將2張3費法術加入牌組。")
        env = SVHeadlessEnv([], [], seed=11)
        env.decks = [[{"name": "d", "type": "follower", "cost": 1,
                       "atk": 1, "hp": 1}], []]
        env.hands = [[], []]
        env.active = 0
        src = {"name": "src", "type": "spell", "cost": 1,
               "effects_v2": {"branches": [{
                   "trigger": "fanfare", "condition_type": "none",
                   "actions": a}]}}
        env.execute_compiled_branches(src, trigger="fanfare", owner=0)
        gen = [c for c in env.decks[0] if c.get("name") != "d"]
        self.assertEqual(len(env.decks[0]), 3)
        self.assertTrue(all(c["type"] == "spell" and c["cost"] == 3
                            for c in gen), gen)


if __name__ == "__main__":
    unittest.main()
