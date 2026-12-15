# -*- coding: utf-8 -*-
"""線G37 compile費用八輪：中文數字/介於之間/最多最少/
為N點以下誤判、手牌職業關鍵字特徵限定、無承載標記。"""
import os, sys, types, unittest
for _n in ("cv2", "httpx", "imagehash", "keyboard"):
    sys.modules.setdefault(_n, types.ModuleType(_n))
_p = types.ModuleType("pydantic"); _p.BaseModel = object
_p.Field = lambda *a, **k: None
sys.modules.setdefault("pydantic", _p)
sys.path.insert(0, os.path.join(os.path.dirname(__file__),
                                "..", "sv_ai_v2"))
import compile_effects_llm as C  # noqa
from module_2_simulator import SVHeadlessEnv  # noqa


def acts(text):
    r = C.compile_with_local_heuristic(text)
    return r, [a for b in r.get("branches", [])
               for a in b.get("actions", [])]

class TestG37(unittest.TestCase):
    def test_chinese_numeral_cost_filter(self):
        for text in (
                "入場曲：從牌組中檢索1張費用三以下的從者卡，加入手牌。",
                "入場曲：從牌組中檢索1張三費以下的從者卡，加入手牌。"):
            r, a = acts(text)
            self.assertFalse(r["needs_llm"], text)
            self.assertEqual(a[0].get("filter_cost_max"), 3, text)
            self.assertEqual(a[0].get("filter_type"), "follower", text)
        r, a = acts("入場曲：從牌組中檢索1張費用二至四的從者卡，加入手牌。")
        self.assertEqual((a[0].get("filter_cost_min"),
                          a[0].get("filter_cost_max")), (2, 4))
        _, a = acts("入場曲：破壞1個費用三以下的敵方從者。")
        self.assertEqual(a[0].get("filter_cost_max"), 3)
        _, a = acts("入場曲：從牌組中召喚1個費用三以下的從者。")
        self.assertEqual(a[0].get("filter_cost_max"), 3)

    def test_range_between_and_bounds(self):
        for text in (
                "入場曲：從牌組中檢索1張費用介於2與4之間的從者卡，加入手牌。",
                "入場曲：從牌組中檢索1張費用介於2和4之間的從者卡，加入手牌。",
                "入場曲：從牌組中檢索1張費用在2至4之間的從者卡，加入手牌。",
                "入場曲：從牌組中檢索1張費用2到4點之間的從者卡，加入手牌。"):
            r, a = acts(text)
            self.assertFalse(r["needs_llm"], text)
            self.assertEqual((a[0].get("filter_cost_min"),
                              a[0].get("filter_cost_max"),
                              a[0].get("filter_type")),
                             (2, 4, "follower"), text)
        for text, key in (
                ("入場曲：從牌組中檢索1張費用最多3的從者卡，加入手牌。",
                 "filter_cost_max"),
                ("入場曲：從牌組中檢索1張費用最高為3的從者卡，加入手牌。",
                 "filter_cost_max"),
                ("入場曲：從牌組中檢索1張費用最少3的從者卡，加入手牌。",
                 "filter_cost_min"),
                ("入場曲：從牌組中檢索1張費用最低為3的從者卡，加入手牌。",
                 "filter_cost_min")):
            r, a = acts(text)
            self.assertFalse(r["needs_llm"], text)
            self.assertEqual(a[0].get(key), 3, text)
            self.assertEqual(a[0].get("filter_type"), "follower", text)

    def test_point_below_not_equality(self):
        for text, key in (
                ("入場曲：從牌組中檢索1張費用為3點以下的從者卡，加入手牌。",
                 "filter_cost_max"),
                ("入場曲：從牌組中檢索1張費用為3點或以下的從者卡，加入手牌。",
                 "filter_cost_max"),
                ("入場曲：從牌組中檢索1張費用為3點或以上的從者卡，加入手牌。",
                 "filter_cost_min")):
            r, a = acts(text)
            self.assertFalse(r["needs_llm"], text)
            self.assertEqual(a[0].get(key), 3, text)
            self.assertNotIn("filter_cost", a[0], text)

    def test_hand_class_keyword_trait_cost(self):
        cases = (
            ("入場曲：抽1張牌，手牌中精靈卡的費用-1。",
             "filter_class_id", 1),
            ("入場曲：抽1張牌，手牌中所有精靈卡費用-1。",
             "filter_class_id", 1),
            ("入場曲：抽1張牌，手牌中皇家護衛卡的費用-1。",
             "filter_class_id", 2),
            ("入場曲：抽1張牌，手牌中中立卡費用-1。",
             "filter_class_id", 0),
            ("入場曲：抽1張牌，手牌中具有【守護】的從者卡費用-1。",
             "filter_keyword", "ward"),
            ("入場曲：抽1張牌，手牌中具有「機械」特徵的從者卡費用-1。",
             "filter_trait", "機械"),
            ("入場曲：抽1張牌，手牌中倒數護符卡費用-1。",
             "filter_type", "countdown_amulet"))
        for text, key, val in cases:
            r, a = acts(text)
            self.assertFalse(r["needs_llm"], text)
            self.assertEqual(len(a), 2, text)
            self.assertEqual(a[1]["action_type"], "cost_reduce_hand",
                             text)
            self.assertEqual(a[1].get(key), val, text)
        _, a = acts("入場曲：抽1張牌，敵方手牌中精靈卡費用+1。")
        self.assertEqual((a[1]["action_type"], a[1].get("target"),
                          a[1].get("filter_class_id")),
                         ("cost_increase_hand", "opp_leader", 1))
        _, a = acts("入場曲：抽1張牌，手牌中具有【守護】的從者卡費用變為1。")
        self.assertEqual((a[1]["action_type"],
                          a[1].get("filter_keyword")),
                         ("set_cost_hand", "ward"))

    def test_hand_n_qualified_cost(self):
        for text in ("入場曲：抽1張牌，隨機1張手牌中精靈卡費用-1。",
                     "入場曲：抽1張牌，手牌中隨機1張精靈卡費用-1。"):
            r, a = acts(text)
            self.assertFalse(r["needs_llm"], text)
            self.assertEqual((a[1]["action_type"],
                              a[1]["secondary_value"],
                              a[1].get("filter_class_id")),
                             ("cost_reduce_hand", 1, 1), text)

    def test_unmodeled_cost_marked(self):
        for text in ("入場曲：抽1張牌，自己的下一張卡片費用-1。",
                     "入場曲：抽1張牌，牌組中所有卡片費用-1。",
                     "入場曲：抽1張牌，手牌費用減半。"):
            r, a = acts(text)
            self.assertTrue(r["needs_llm"], text)
            self.assertEqual([x["action_type"] for x in a],
                             ["draw"], text)

    def test_sim_class_hand_cost(self):
        env = SVHeadlessEnv([], [], seed=37)
        env.hands = [[{"name": "精靈卡", "type": "follower",
                       "cost": 5, "atk": 5, "hp": 5,
                       "class_id": 1, "keywords": []},
                      {"name": "巫師卡", "type": "follower",
                       "cost": 5, "atk": 5, "hp": 5,
                       "class_id": 3, "keywords": []}], []]
        env.boards = [[], []]; env.active = 0
        env.cur_pp = [10, 10]; env.max_pp = [10, 10]; env.turn = 5
        _, a = acts("入場曲：手牌中精靈卡的費用-2。")
        src = {"name": "施放者", "type": "spell", "cost": 3,
               "effects_v2": {"branches": [{
                   "trigger": "fanfare", "actions": a}],
                   "keywords": [], "target_mode": "none"}}
        env.execute_compiled_branches(src, trigger="fanfare",
                                      owner=0)
        costs = {c["name"]: env._effective_cost(c)
                 for c in env.hands[0]}
        self.assertEqual(costs, {"精靈卡": 3, "巫師卡": 5})


if __name__ == "__main__":
    unittest.main()
