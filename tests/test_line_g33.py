# -*- coding: utf-8 -*-
"""線G33 compile費用六輪：消費同義詞、N張手牌語序、
費用最高/最低、全部手牌陣營、費用N點過濾。"""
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


class TestG33(unittest.TestCase):
    def test_xiaofei_synonym_not_dropped(self):
        # 原消費同義詞無解析，同段抽牌時靜默丟棄
        for text, atype in (
                ("入場曲：抽1張牌，手牌中所有從者卡的消費-1。",
                 "cost_reduce_hand"),
                ("入場曲：抽1張牌，此卡的消費-1。",
                 "cost_reduce_self"),
                ("入場曲：抽1張牌，手牌中所有卡片消費變為2。",
                 "set_cost_hand"),
                ("入場曲：抽1張牌，此卡消費變為0。",
                 "set_cost_self")):
            r, a = acts(text)
            self.assertFalse(r["needs_llm"], text)
            self.assertEqual(a[1]["action_type"], atype, text)
        _, a = acts("入場曲：抽1張牌，手牌中所有從者卡的消費-1。")
        self.assertEqual(a[1].get("filter_type"), "follower")

    def test_n_hand_word_order_limit_and_side(self):
        # 原被裸手牌句式吃掉變全手牌、陣營遺失
        r, a = acts("入場曲：抽1張牌，隨機2張手牌費用-1。")
        self.assertFalse(r["needs_llm"])
        self.assertEqual((a[1]["action_type"],
                          a[1]["secondary_value"]),
                         ("cost_reduce_hand", 2))
        for text in ("入場曲：抽1張牌，敵方隨機1張手牌費用+1。",
                     "入場曲：抽1張牌，隨機1張敵方手牌費用+1。"):
            _, a = acts(text)
            self.assertEqual((a[1]["action_type"], a[1].get("target"),
                              a[1]["secondary_value"]),
                             ("cost_increase_hand", "opp_leader", 1),
                             text)
        r, a = acts("入場曲：指定1張手牌，使其費用-1。")
        self.assertFalse(r["needs_llm"])
        self.assertEqual(a[0]["secondary_value"], 1)
        _, a = acts("入場曲：抽1張牌，隨機1張手牌的費用變為0。")
        self.assertEqual((a[1]["action_type"],
                          a[1]["secondary_value"]),
                         ("set_cost_hand", 1))
        self.assertEqual(len(a), 2)  # 不與全手牌 set 重複計

    def test_highest_lowest_hand_cost(self):
        # 最高原靜默丟棄；limit=1 sim 取印刷費用最高者
        r, a = acts("入場曲：抽1張牌，手牌中費用最高的從者卡費用-2。")
        self.assertFalse(r["needs_llm"])
        self.assertEqual((a[1]["action_type"], a[1].get("filter_type"),
                          a[1]["secondary_value"]),
                         ("cost_reduce_hand", "follower", 1))
        _, a = acts("入場曲：抽1張牌，敵方手牌中費用最高的卡片費用+2。")
        self.assertEqual(a[1].get("target"), "opp_leader")
        _, a = acts("入場曲：抽1張牌，自己的手牌中費用最高的卡片費用變為0。")
        self.assertEqual((a[1]["action_type"],
                          a[1]["secondary_value"]),
                         ("set_cost_hand", 1))
        # 線A36：最低以 pick_lowest_cost 承載（原明示 needs_llm）
        r, a = acts("入場曲：抽1張牌，手牌中費用最低的卡片費用-1。")
        self.assertFalse(r["needs_llm"])
        self.assertEqual([x["action_type"] for x in a],
                         ["draw", "cost_reduce_hand"])
        self.assertTrue(a[1].get("pick_lowest_cost"))

    def test_all_hand_side(self):
        # 原敵方的全部手牌誤作用自己、手牌全部無解析
        _, a = acts("入場曲：抽1張牌，敵方的全部手牌費用+1。")
        self.assertEqual((a[1]["action_type"], a[1].get("target")),
                         ("cost_increase_hand", "opp_leader"))
        r, a = acts("入場曲：抽1張牌，手牌全部費用-1。")
        self.assertFalse(r["needs_llm"])
        self.assertEqual(a[1]["action_type"], "cost_reduce_hand")

    def test_cost_point_filter(self):
        # 原費用N點檢索丟過濾+類型、複合範圍只取一邊
        for text, key, val in (
                ("入場曲：檢索1張費用3點以下的從者。",
                 "filter_cost_max", 3),
                ("入場曲：檢索1張費用為3點的從者。",
                 "filter_cost", 3),
                ("入場曲：檢索1張費用不超過3的從者。",
                 "filter_cost_max", 3)):
            r, a = acts(text)
            self.assertFalse(r["needs_llm"], text)
            self.assertEqual(a[0].get(key), val, text)
            self.assertEqual(a[0].get("filter_type"), "follower", text)
        _, a = acts("入場曲：檢索1張費用3點以上5點以下的從者。")
        self.assertEqual((a[0].get("filter_cost_min"),
                          a[0].get("filter_cost_max")), (3, 5))
        _, a = acts("入場曲：檢索1張費用介於2點至4點的從者。")
        self.assertEqual((a[0].get("filter_cost_min"),
                          a[0].get("filter_cost_max")), (2, 4))
        _, a = acts("入場曲：破壞1個費用不超過3點的敵方從者。")
        self.assertEqual(a[0].get("filter_cost_max"), 3)

    def test_sim_highest_hand_cost(self):
        env = SVHeadlessEnv([], [], seed=33)
        env.hands = [[{"name": "便宜", "type": "follower", "cost": 2,
                       "atk": 2, "hp": 2, "keywords": []},
                      {"name": "貴卡", "type": "follower", "cost": 8,
                       "atk": 8, "hp": 8, "keywords": []}],
                     []]
        env.boards = [[], []]; env.active = 0
        env.cur_pp = [10, 10]; env.max_pp = [10, 10]; env.turn = 5
        src = {"name": "施放者", "type": "spell", "cost": 3,
               "effects_v2": {"branches": [{
                   "trigger": "fanfare", "actions": [{
                       "action_type": "cost_reduce_hand", "value": 2,
                       "secondary_value": 1,
                       "filter_type": "follower"}]}],
                   "keywords": [], "target_mode": "none"}}
        env.execute_compiled_branches(src, trigger="fanfare", owner=0)
        costs = {c["name"]: env._effective_cost(c)
                 for c in env.hands[0]}
        self.assertEqual(costs, {"便宜": 2, "貴卡": 6})


if __name__ == "__main__":
    unittest.main()
