# -*- coding: utf-8 -*-
"""線G28 compile費用四輪：過濾界詞變體、裸手牌費用、
手牌/自身費用變為。"""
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


class TestG28(unittest.TestCase):
    def test_filter_bound_variants_not_dropped(self):
        # 原靜默丟棄過濾、檢索誤抽全費用且不標 needs_llm
        for text, key, val in (
                ("入場曲：檢索1張費用等於3的從者。", "filter_cost", 3),
                ("入場曲：檢索1張費用恰好為3的從者。", "filter_cost", 3),
                ("入場曲：檢索1張費用不高於3的從者。", "filter_cost_max", 3),
                ("入場曲：檢索1張費用不低於3的從者。", "filter_cost_min", 3),
                ("入場曲：檢索1張費用至多3的從者。", "filter_cost_max", 3),
                ("入場曲：檢索1張費用至少3的從者。", "filter_cost_min", 3),
                ("入場曲：檢索1張消費3以下的從者。", "filter_cost_max", 3),
                ("入場曲：檢索1張費用在3以下的從者。", "filter_cost_max", 3)):
            r, a = acts(text)
            self.assertFalse(r["needs_llm"], text)
            self.assertEqual(a[0].get(key), val, text)
            self.assertEqual(a[0].get("filter_type"), "follower", text)
        _, a = acts("入場曲：檢索1張費用介於2至4的從者。")
        self.assertEqual((a[0].get("filter_cost_min"),
                          a[0].get("filter_cost_max")), (2, 4))
        # 指定破壞同界詞原整段無解析
        r, a = acts("入場曲：破壞1個費用不高於3的敵方從者。")
        self.assertFalse(r["needs_llm"])
        self.assertEqual(a[0]["action_type"], "destroy_opp_follower")
        self.assertEqual(a[0].get("filter_cost_max"), 3)
        # 費用為3以下不可誤判等於3
        _, a = acts("入場曲：檢索1張費用為3以下的從者。")
        self.assertEqual(a[0].get("filter_cost_max"), 3)
        self.assertNotIn("filter_cost", a[0])

    def test_bare_hand_cost(self):
        # 原無解析（needs_llm；同段有其他動作時靜默丟棄）
        r, a = acts("入場曲：自己的手牌費用-1。")
        self.assertFalse(r["needs_llm"])
        self.assertEqual(a[0]["action_type"], "cost_reduce_hand")
        _, a = acts("入場曲：敵方的手牌費用+1。")
        self.assertEqual((a[0]["action_type"], a[0].get("target")),
                         ("cost_increase_hand", "opp_leader"))
        _, a = acts("入場曲：雙方手牌費用-1。")
        self.assertEqual(len(a), 2)
        self.assertEqual(a[1].get("target"), "opp_leader")

    def test_set_cost_hand_compile(self):
        # 原無動作，同段抽牌時靜默丟棄且不標 needs_llm
        r, a = acts("入場曲：抽1張牌，手牌中所有卡片的費用變為2。")
        self.assertFalse(r["needs_llm"])
        self.assertEqual([x["action_type"] for x in a],
                         ["draw", "set_cost_hand"])
        self.assertEqual(a[1]["value"], 2)
        _, a = acts("入場曲：手牌中所有法術卡的費用變為1。")
        self.assertEqual(a[0].get("filter_type"), "spell")
        _, a = acts("入場曲：敵方手牌中所有卡片的費用變為5。")
        self.assertEqual(a[0].get("target"), "opp_leader")
        _, a = acts("入場曲：手牌中1張卡片的費用變為0。")
        self.assertEqual(a[0].get("secondary_value"), 1)
        _, a = acts("入場曲：指定手牌中1張卡片，使其費用變為0。")
        self.assertEqual(a[0]["action_type"], "set_cost_hand")
        self.assertEqual(a[0].get("secondary_value"), 1)

    def test_set_cost_self_variants(self):
        for text, val in (("入場曲：此卡的費用變成0。", 0),
                          ("入場曲：此卡的費用改為2。", 2),
                          ("入場曲：自身的費用變為1。", 1),
                          ("入場曲：此從者的費用變為3。", 3)):
            r, a = acts(text)
            self.assertFalse(r["needs_llm"], text)
            self.assertEqual((a[0]["action_type"], a[0]["value"]),
                             ("set_cost_self", val), text)

    def test_sim_set_cost_hand(self):
        env = SVHeadlessEnv([], [], seed=28)
        env.hands = [[{"name": "貴卡", "type": "follower", "cost": 8,
                       "atk": 8, "hp": 8, "keywords": []},
                      {"name": "法術", "type": "spell", "cost": 5,
                       "keywords": []}],
                     [{"name": "敵卡", "type": "follower", "cost": 7,
                       "atk": 7, "hp": 7, "keywords": []}]]
        env.boards = [[], []]; env.active = 0
        env.cur_pp = [10, 10]; env.max_pp = [10, 10]; env.turn = 5
        src = {"name": "施放者", "type": "spell", "cost": 3,
               "effects_v2": {"branches": [{
                   "trigger": "fanfare", "actions": [{
                       "action_type": "set_cost_hand", "value": 2,
                       "filter_type": "follower"}]}],
                   "keywords": [], "target_mode": "none"}}
        env.execute_compiled_branches(src, trigger="fanfare", owner=0)
        # 從者卡費用變為2、法術不受 filter 影響、敵手牌不動
        self.assertEqual(env._effective_cost(env.hands[0][0]), 2)
        self.assertEqual(env._effective_cost(env.hands[0][1]), 5)
        self.assertEqual(env._effective_cost(env.hands[1][0]), 7)
        # 印刷費用不改寫
        self.assertEqual(env.hands[0][0]["cost"], 8)


if __name__ == "__main__":
    unittest.main()
